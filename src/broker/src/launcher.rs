//! Explicit Windows development launch of a compiled, pinned CPU backend.
//!
//! This owns lifetime, credentials, artifact handles and resource monitoring.
//! The native sandbox is required unless the direct development caller explicitly
//! selects the unisolated backend. Same-user interference remains unqualified.

mod identity;
mod startup;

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
use bonsai_cpu_policy::chat_startup::validate_prefill_options;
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
    "  [--kv-cache f16|rsq4|rsq4kvf|rsq4k3v] (native-chat only; rsq4 default, f16 explicit recovery)\n",
    "  [--cpu-prefill-tokens 8|16|32|64] (native-chat only; enables layer-major CPU FFN tile prefill)\n",
    "  [--cpu-prefill-gdn sequential|wy-f32] (native-chat only; requires --cpu-prefill-tokens; wy-f32 excludes suffix speculation)\n",
    "  [--spec-type none|suffix] [--draft-max 1..=8] (native-chat only; suffix requires --cpu-prefill-tokens and suppresses mmproj)\n",
    "  [--cpu-family x1|x2] (native-chat only; overrides detected Snapdragon X1/X2 family)\n",
    "  [--placement auto|cpu|vulkan|composite] (native-chat only; vulkan uses f16 KV and text-only graph execution)\n",
    "  [--hexagon-arena-cache <abs-dir>] (native-chat only; requires --allow-unisolated-backend and auto or composite placement)\n",
    "  [--hexagon-poll-ms <0..=500>] (native-chat only; requires auto or composite placement; >= 0.1.49)\n",
    "  [--reset-on-cancel] (native-chat only; reset live state in place on client cancel)\n",
    "  [--no-mmproj] (disable multimodal vision projector; native-chat only)\n",
    "  [--daisyrose-lora <absolute-gguf>] (stackable multi-rank NpuFriendly LoRA; native-chat only; request scale 0..2, default 0.0 unless promoted lock)\n",
    "  [--no-daisyrose-lora] (disable any default-enabled DaisyRose adapter; native-chat only)\n",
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
    spec_type: Option<crate::inference::SpeculationType>,
    draft_max: Option<u8>,
    cpu_family: Option<crate::inference::CpuFamily>,
    placement: crate::inference::Placement,
    hexagon_arena_cache: Option<PathBuf>,
    hexagon_poll_ms: Option<u32>,
    reset_on_cancel: bool,
    no_mmproj: bool,
    daisyrose_lora: Option<PathBuf>,
    no_daisyrose_lora: bool,
    residual_direction: Option<PathBuf>,
    no_residual_direction: bool,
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
    Explicit(PathBuf),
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
    residual_projection: Option<VerifiedResidualProjection>,
    mmproj: Option<(
        bonsai_cpu_policy::SwiftMmprojArtifact,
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
        Self::parse_for_host_with_capabilities(
            args,
            family,
            memory,
            crate::inference::supports_residual_projection_cli(),
            crate::inference::supports_hexagon_poll_ms_cli(),
        )
    }

    #[cfg(test)]
    fn parse_with_capabilities(
        args: impl IntoIterator<Item = OsString>,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_capabilities(
            args,
            None,
            None,
            residual_cli_supported,
            hexagon_poll_cli_supported,
        )
    }

    fn parse_for_host_with_capabilities(
        args: impl IntoIterator<Item = OsString>,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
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
        let (mut reset_on_cancel, mut no_mmproj, mut no_daisyrose_lora, mut no_residual_direction) =
            (false, false, false, false);
        let (
            mut daisyrose_lora,
            mut residual_direction,
            mut nariq_variant,
            mut bonsai25_variant,
            mut profile,
        ) = (None, None, None, None, None);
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
                        crate::inference::SpeculationType::from_cli,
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
                Some("--daisyrose-lora") => take_once(&mut daisyrose_lora, &mut args, take_path)?,
                Some("--no-daisyrose-lora") => set_flag(&mut no_daisyrose_lora)?,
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
            hexagon_arena_cache,
            hexagon_poll_ms,
            reset_on_cancel,
            no_mmproj,
            daisyrose_lora,
            no_daisyrose_lora,
            residual_direction,
            no_residual_direction,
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
        if nariq_variant.is_none() && bonsai25_variant.is_none() && native_chat {
            let resolved = configuration.resolve_default_bonsai25_variant(memory);
            configuration.weight_representation = WeightRepresentation::Bonsai25(resolved);
        }
        if let Some(cache_dir) = &configuration.hexagon_arena_cache {
            validate_hexagon_arena_cache_dir(cache_dir)?;
        }
        Ok(configuration)
    }

    const fn effective_speculation_tokens(&self) -> Option<u8> {
        match self.spec_type {
            Some(crate::inference::SpeculationType::Suffix) => Some(match self.draft_max {
                Some(tokens) => tokens,
                None => 4,
            }),
            Some(crate::inference::SpeculationType::None) | None => None,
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
            || validate_prefill_options(
                self.cpu_prefill_tokens,
                self.cpu_prefill_gdn,
                self.spec_type,
                self.draft_max,
            )
            .is_err()
            || (self.placement == crate::inference::Placement::Vulkan
                && (self.cpu_prefill_tokens.is_some()
                    || self.spec_type == Some(crate::inference::SpeculationType::Suffix)))
            || (self.reset_on_cancel && !native_chat)
            || (self.no_mmproj && !native_chat)
            || (self.daisyrose_lora.is_some() && !native_chat)
            || (self.no_daisyrose_lora && (!native_chat || self.daisyrose_lora.is_some()))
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
            && self.effective_speculation_tokens().is_none()
    }

    const fn native_context_profile(&self) -> bonsai_cpu_policy::context::SwiftContextProfile {
        use bonsai_cpu_policy::context::SwiftContextProfile;
        match self.kv_cache {
            Some(crate::inference::KvCache::Rsq4 | crate::inference::KvCache::Rsq4Kvf) => {
                SwiftContextProfile::NativeRsq4Full
            }
            Some(crate::inference::KvCache::Rsq4K3v) => SwiftContextProfile::NativeRsq4K3v,
            Some(crate::inference::KvCache::F16) | None => SwiftContextProfile::NativeF16,
        }
    }

    #[cfg(test)]
    fn calibrated_context_plan(
        &self,
        available_bytes: u64,
        request_vision: bool,
    ) -> Result<bonsai_cpu_policy::context::SwiftCalibratedPlan, LaunchError> {
        self.calibrated_context_plan_with_daisyrose(available_bytes, request_vision, 0)
    }

    fn calibrated_context_options(
        &self,
        weight_packing: bonsai_cpu_policy::context::SwiftWeightPacking,
        request_vision: bool,
    ) -> bonsai_cpu_policy::context::SwiftCalibratedOptions {
        use bonsai_cpu_policy::context::{SwiftCalibratedOptions, SwiftCalibratedReuse};

        let checkpoints = self.prompt_reuse_checkpoints.unwrap_or(1);
        let checkpoint_bytes = self.prompt_reuse_checkpoint_bytes;
        let prompt_reuse = match self.prompt_reuse {
            crate::inference::PromptReuseMode::Disabled => SwiftCalibratedReuse::Disabled,
            crate::inference::PromptReuseMode::Latest => SwiftCalibratedReuse::Latest {
                checkpoints,
                checkpoint_bytes,
            },
            crate::inference::PromptReuseMode::PromptEndAndLatest => {
                SwiftCalibratedReuse::PromptEndAndLatest {
                    checkpoints,
                    checkpoint_bytes,
                }
            }
        };
        SwiftCalibratedOptions {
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
            bonsai_cpu_policy::context::SwiftWeightPacking::Bonsai25Pq2,
            !self.no_mmproj && self.placement != crate::inference::Placement::Vulkan,
        );
        bonsai_cpu_policy::select_default_bonsai25_variant(memory, cached, profile, options)
    }

    fn calibrated_context_plan_with_daisyrose(
        &self,
        available_bytes: u64,
        request_vision: bool,
        daisyrose_reserve_bytes: u64,
    ) -> Result<bonsai_cpu_policy::context::SwiftCalibratedPlan, LaunchError> {
        use bonsai_cpu_policy::context::{SwiftContextPlan, SwiftWeightPacking};
        let weight_packing = match self.weight_representation {
            WeightRepresentation::Source => return Err(LaunchError::Policy),
            WeightRepresentation::NariQ(variant) => SwiftWeightPacking::from_nariq(variant),
            WeightRepresentation::Bonsai25(variant) => SwiftWeightPacking::from_bonsai25(variant),
        };
        SwiftContextPlan::for_calibrated_execution_with_adapter_reserve(
            available_bytes,
            self.native_context_profile(),
            self.calibrated_context_options(weight_packing, request_vision),
            daisyrose_reserve_bytes,
        )
        .map_err(|_| LaunchError::Memory)
    }

    fn with_sheddable_reserve<T>(
        reserve: u64,
        sheddable: bool,
        mut try_reserve: impl FnMut(u64) -> Result<T, LaunchError>,
    ) -> Result<(T, bool), LaunchError> {
        match try_reserve(reserve) {
            Ok(value) => Ok((value, reserve > 0)),
            Err(LaunchError::Memory) if sheddable && reserve > 0 => {
                try_reserve(0).map(|value| (value, false))
            }
            Err(error) => Err(error),
        }
    }

    fn resolve_calibrated_daisyrose_admission(
        &self,
        available_bytes: u64,
        request_vision: bool,
        daisyrose_reserve_bytes: u64,
        daisyrose_sheddable: bool,
    ) -> Result<(bonsai_cpu_policy::context::SwiftCalibratedPlan, bool), LaunchError> {
        Self::with_sheddable_reserve(daisyrose_reserve_bytes, daisyrose_sheddable, |reserve| {
            self.calibrated_context_plan_with_daisyrose(available_bytes, request_vision, reserve)
        })
    }

    // Call only after the exact released runtime's context and cache-accounting
    // contract is admitted. Cache selection remains immutable through retry.
    #[cfg(test)]
    fn native_context_plan(
        &self,
        available_bytes: u64,
    ) -> Result<bonsai_cpu_policy::context::SwiftContextPlan, LaunchError> {
        self.native_context_plan_with_daisyrose(available_bytes, 0)
    }

    fn native_context_plan_with_daisyrose(
        &self,
        available_bytes: u64,
        daisyrose_reserve_bytes: u64,
    ) -> Result<bonsai_cpu_policy::context::SwiftContextPlan, LaunchError> {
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
        let daisyrose_reserve = guards
            .daisyrose
            .as_ref()
            .map_or(0, VerifiedDaisyRose::reserve_bytes);
        let daisyrose_sheddable = guards.daisyrose.as_ref().is_some_and(|d| d.sheddable);
        let available = available_memory_bytes().map_err(|_| LaunchError::Memory)?;
        let memory_admitted = if self.memory_context_supported() {
            Self::with_sheddable_reserve(daisyrose_reserve, daisyrose_sheddable, |reserve| {
                self.native_context_plan_with_daisyrose(available, reserve)
            })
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
        Ok(self.resolve_daisyrose_selection_with(pinned))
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
            return Some(DaisyRoseSelection::Explicit(explicit.clone()));
        }
        pinned
            .filter(|artifact| artifact.default_enabled)
            .map(|artifact| DaisyRoseSelection::Pinned {
                artifact: Box::new(artifact),
                explicitly_passed: false,
            })
    }

    fn verify_daisyrose_selection(
        selection: &DaisyRoseSelection,
    ) -> Result<Option<VerifiedDaisyRose>, LaunchError> {
        const MAX_DAISYROSE_RANK: u16 = 32;
        const MAX_DAISYROSE_BYTES: u64 = 512 * 1024 * 1024;
        match selection {
            DaisyRoseSelection::Explicit(path) => {
                validate_external_path(path).map_err(|_| LaunchError::Path)?;
                if !path.is_file() {
                    return Err(LaunchError::Adapter);
                }
                let guard = bonsai_artifacts::verify_multi_rank_lora_gguf(
                    path,
                    MAX_DAISYROSE_RANK,
                    MAX_DAISYROSE_BYTES,
                    bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
                )
                .map_err(|_| LaunchError::Adapter)?;
                Ok(Some(VerifiedDaisyRose {
                    guard,
                    default_scale_tenths: 0,
                    sheddable: false,
                }))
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

    fn verify_residual_projection_selection_with(
        selection: &ResidualProjectionSelection,
        placement: crate::inference::Placement,
        supports_v2: bool,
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
                        if placement == crate::inference::Placement::Vulkan {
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
                            default_enabled: *default_enabled,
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
            bonsai_cpu_policy::SwiftMmprojArtifact,
            bonsai_artifacts::VerifiedFile,
        )>,
        LaunchError,
    > {
        if !self.runtime_supports_vision() {
            return Ok(None);
        }
        let artifact = bonsai_cpu_policy::bonsai25_mmproj_artifact(&self.data)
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
                Self::verify_residual_projection_selection_with(
                    selection,
                    self.placement,
                    crate::inference::supports_residual_steering_v2(),
                )
            })
            .transpose()?
            .flatten();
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
            Ok(VerifiedLaunchGuards {
                native_executable,
                artifacts: artifacts_result?,
                daisyrose: daisyrose?,
                residual_projection,
                mmproj: mmproj?,
            })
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
            push_arg(&mut arguments, "--spec-type", "suffix");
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

    fn sandbox_readonly_paths(
        &self,
        executable: &std::path::Path,
        artifacts: &VerifiedArtifacts,
        daisyrose: Option<&bonsai_artifacts::VerifiedMultiRankAdapter>,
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
        readonly_paths.extend(residual_projection.map(|file| file.path().to_owned()));
        readonly_paths.extend(mmproj.map(|file| file.path().to_owned()));
        readonly_paths.sort();
        readonly_paths.dedup();
        readonly_paths
    }

    fn start_process(
        &self,
        specification: &ProcessSpec,
        artifacts: &VerifiedArtifacts,
        daisyrose: Option<&bonsai_artifacts::VerifiedMultiRankAdapter>,
        residual_projection: Option<&bonsai_artifacts::VerifiedFile>,
        mmproj: Option<&bonsai_artifacts::VerifiedFile>,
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
            residual_projection,
            mmproj,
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
            let mut section_files: Vec<&std::fs::File> = Vec::with_capacity(3);
            let mut section_digests: Vec<[u8; 32]> = Vec::with_capacity(3);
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
            if let Some(mmproj_file) = mmproj {
                section_files.push(mmproj_file.file().ok_or(LaunchError::Artifacts)?);
                section_digests.push(decode_sha256_hex(crate::inference::MMPROJ_SHA256)?);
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
            residual_projection,
            mmproj,
        } = self.verify_launch_artifacts(&preliminary)?;
        startup_timing.finish();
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
                        self.resolve_calibrated_daisyrose_admission(
                            budget,
                            active_mmproj.is_some(),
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
            let active_mmproj_guard = vision_enabled.then(|| mmproj_file.as_ref()).flatten();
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
            let (process, pipe_handles) = self.start_process(
                &specification,
                &artifacts,
                active_daisyrose.map(|d| &d.guard),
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
                self.confirm_native_identity(
                    &process,
                    &models,
                    context_tokens,
                    vision_enabled,
                    active_daisyrose.map(|d| (d.guard.sha256(), d.guard.max_rank())),
                    residual_projection.as_ref().map(|rp| rp.sha256.as_str()),
                    residual_projection.as_ref().is_some_and(|rp| rp.is_v2),
                    cpu_prefill,
                    cpu_speculation,
                )?;
            }
            let cognitive_controls =
                !self.uses_native_engine() || identity::native_supports_cognitive_controls(&models);
            startup_timing.phase(StartupPhase::FrontendBinding);
            let daisyrose_default_scale_tenths = active_daisyrose.map(|d| d.default_scale_tenths);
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
                    residual_defaults,
                    context_tokens,
                    vision_enabled,
                    cognitive_controls,
                )
                .await?;
            if self.uses_native_engine() && cpu_speculation.is_some() {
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
                _residual_projection: residual_guard,
                residual_projection_sha256: residual_sha256,
                _mmproj: vision_enabled.then_some(mmproj_file).flatten(),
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
        residual_defaults: Option<(bool, u8, bool, bool)>,
        context_tokens: usize,
        vision_enabled: bool,
        cognitive_controls: bool,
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
            if cognitive_controls {
                service.enable_cognitive_controls();
            }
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
        vision_enabled: bool,
        daisyrose: Option<(&str, u16)>,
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
                vision: vision_enabled,
                daisyrose,
                residual_projection,
                residual_projection_is_v2,
                kv_cache: self.kv_cache,
                cpu_prefill,
                cpu_prefill_gdn_wy_f32: self
                    .cpu_prefill_gdn
                    .is_some_and(crate::inference::CpuPrefillGdn::is_wy_f32),
                cpu_speculation,
                placement: self.placement,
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
    for raw_line in stderr.split(|&byte| byte == b'\n') {
        let raw_line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let Ok(line) = std::str::from_utf8(raw_line) else {
            continue;
        };
        let Some(rest) = line.strip_prefix("private-inference-startup-failed stage=") else {
            continue;
        };
        let Some((stage, rest)) = rest.split_once(" errorKind=") else {
            continue;
        };
        let Some((kind, os_code)) = rest.split_once(" osCode=") else {
            continue;
        };
        if kind.is_empty()
            || !kind.bytes().all(|byte| byte.is_ascii_alphanumeric())
            || os_code.is_empty()
            || !(os_code == "none"
                || os_code
                    .strip_prefix('-')
                    .unwrap_or(os_code)
                    .bytes()
                    .all(|byte| byte.is_ascii_digit()))
        {
            continue;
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
            _ => continue,
        };
        return Some(parsed);
    }
    None
}

fn classify_child_startup_stderr(stderr_path: &std::path::Path) -> Option<ChildStartupStage> {
    use std::io::Read as _;
    let file = std::fs::File::open(stderr_path).ok()?;
    let mut bytes = Vec::with_capacity(256);
    file.take(MAX_CHILD_STDERR_CLASSIFY_BYTES)
        .read_to_end(&mut bytes)
        .ok()?;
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

/// One ready development backend with retained artifact and credential handles.
pub struct LaunchedService {
    // Keep `process` before `service` so dropping without `run()` stops the backend
    // before `PipeBackend` and frontend listener teardown runs.
    process: OwnedProcess,
    service: LocalChatService,
    credentials: PrivateCredentials,
    _artifacts: VerifiedArtifacts,
    _daisyrose: Option<bonsai_artifacts::VerifiedMultiRankAdapter>,
    _residual_projection: Option<bonsai_artifacts::VerifiedFile>,
    residual_projection_sha256: Option<String>,
    _mmproj: Option<bonsai_artifacts::VerifiedFile>,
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
    // The native Swift worker requires the bearer credential on every route,
    // including /health; the publisher engine ignores it on public /health.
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
mod tests {
    use super::{LaunchConfig, LaunchError, LaunchProfile, validate_health, validate_models_pair};
    use std::ffi::OsString;

    #[test]
    fn startup_failure_evidence_contains_only_fixed_stage_error_and_exit_fields()
    -> std::io::Result<()> {
        for (stage, status, expected) in [
            (
                super::StartupStage::AuthenticatedReadiness,
                Ok(Some(0xC000_0142)),
                "Native backend startup failure: stage=authenticated-readiness, error=Backend, process=exited-0xC0000142\n",
            ),
            (
                super::StartupStage::NativeIdentity,
                Ok(None),
                "Native backend startup failure: stage=native-identity, error=Backend, process=running\n",
            ),
            (
                super::StartupStage::AuthenticatedReadiness,
                Err(std::io::Error::other(
                    "private credential and path must never be formatted",
                )),
                "Native backend startup failure: stage=authenticated-readiness, error=Backend, process=status-unavailable\n",
            ),
        ] {
            let mut evidence = Vec::new();
            super::write_startup_failure(&mut evidence, stage, LaunchError::Backend, &status)?;
            assert_eq!(evidence, expected.as_bytes());
        }
        Ok(())
    }

    #[test]
    fn sandbox_failure_evidence_preserves_validation_and_windows_causes() -> std::io::Result<()> {
        for error in [
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "native sandbox requires 1..128 explicit read-only grants",
            ),
            std::io::Error::from_raw_os_error(5),
        ] {
            let mut evidence = Vec::new();
            super::write_sandbox_failure(&mut evidence, &error)?;
            let evidence = String::from_utf8(evidence).map_err(std::io::Error::other)?;
            assert!(evidence.contains(&error.to_string()));
            assert!(evidence.contains(&format!("kind={:?}", error.kind())));
            assert!(evidence.contains(&format!("os={:?}", error.raw_os_error())));
        }
        Ok(())
    }
    #[test]
    fn sandbox_preflight_distinguishes_parent_credentials_from_native_support() {
        assert_eq!(
            LaunchConfig::sandbox_support_error(std::io::ErrorKind::InvalidInput),
            LaunchError::SandboxEnvironment
        );
        for kind in [std::io::ErrorKind::Unsupported, std::io::ErrorKind::Other] {
            assert_eq!(
                LaunchConfig::sandbox_support_error(kind),
                LaunchError::SandboxUnavailable
            );
        }
    }

    #[test]
    fn sandbox_start_classification_separates_unavailable_credentials_and_policy() {
        assert_eq!(
            LaunchConfig::classify_sandbox_start_error(&std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "native PSEC containment: API set is not implemented",
            )),
            LaunchError::SandboxUnavailable
        );
        assert_eq!(
            LaunchConfig::classify_sandbox_start_error(&std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "sandbox launch rejects inherited credential environment variables",
            )),
            LaunchError::SandboxEnvironment
        );
        assert_eq!(
            LaunchConfig::classify_sandbox_start_error(&std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "native sandbox requires 1..128 explicit read-only grants",
            )),
            LaunchError::Sandbox
        );
        assert_eq!(
            LaunchConfig::classify_sandbox_start_error(&std::io::Error::from_raw_os_error(5)),
            LaunchError::Sandbox
        );
    }

    fn args_with(extra: &[&str]) -> Vec<OsString> {
        let mut args = arguments();
        args.extend(extra.iter().map(OsString::from));
        args
    }

    fn has_flag_pair(args: &[OsString], flag: &str, value: &std::ffi::OsStr) -> bool {
        args.array_windows().any(|[f, v]| f == flag && v == value)
    }

    fn bonsai25_pq2_plan_for(
        data: &std::path::Path,
        key: &std::path::Path,
    ) -> Result<super::LaunchPlan, LaunchError> {
        super::LaunchPlan::for_bonsai25(data, 8081, key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)
    }

    fn arguments() -> Vec<OsString> {
        [
            "--launch-development",
            "--allow-unisolated-backend",
            "--data-directory",
            "C:\\ExternalData",
            "--evidence-parent",
            "C:\\ExternalEvidence",
            "--frontend-port",
            "0",
            "--backend-port",
            "8081",
        ]
        .into_iter()
        .map(OsString::from)
        .collect()
    }

    #[test]
    fn native_sandbox_requires_an_exclusive_explicit_launch_selection() {
        let mut sandboxed = arguments();
        sandboxed[1] = "--require-native-sandbox".into();
        assert!(
            LaunchConfig::parse(sandboxed.clone())
                .is_ok_and(|config| config.requires_native_sandbox())
        );
        assert!(
            LaunchConfig::parse(arguments()).is_ok_and(|config| !config.requires_native_sandbox())
        );
        for extra in ["--allow-unisolated-backend", "--require-native-sandbox"] {
            let mut conflicting = sandboxed.clone();
            conflicting.push(extra.into());
            assert_eq!(
                LaunchConfig::parse(conflicting).err(),
                Some(LaunchError::Arguments)
            );
        }
        sandboxed.remove(0);
        assert_eq!(
            LaunchConfig::parse(sandboxed).err(),
            Some(LaunchError::Arguments)
        );
    }

    #[test]
    fn reset_on_cancel_is_explicit_native_chat_only() -> Result<(), LaunchError> {
        let default = LaunchConfig::parse(arguments())?;
        assert!(!default.reset_on_cancel);

        let mut native = arguments();
        native.extend(["--profile", "native-chat", "--native-engine"].map(OsString::from));
        assert!(!LaunchConfig::parse(native.clone())?.reset_on_cancel);

        let mut enabled = native;
        enabled.push("--reset-on-cancel".into());
        assert!(LaunchConfig::parse(enabled.clone())?.reset_on_cancel);

        let mut duplicate = enabled;
        duplicate.push("--reset-on-cancel".into());
        assert_eq!(
            LaunchConfig::parse(duplicate).err(),
            Some(LaunchError::Arguments)
        );

        let mut reference = arguments();
        reference.push("--reset-on-cancel".into());
        assert_eq!(
            LaunchConfig::parse(reference).err(),
            Some(LaunchError::Arguments)
        );

        Ok(())
    }

    #[test]
    fn launch_requires_explicit_opt_ins_and_rejects_overrides() {
        assert!(LaunchConfig::parse(arguments()).is_ok());
        let mut missing = arguments();
        missing.remove(1);
        assert_eq!(
            LaunchConfig::parse(missing).err(),
            Some(LaunchError::Arguments)
        );
        for extra in [
            vec!["--model", "C:\\OtherModel"],
            vec!["--frontend-port", "5173"],
            vec!["--max-waiting", "9"],
            vec!["--allow-unverified-key-files"],
        ] {
            let mut args = arguments();
            args.extend(extra.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(args).err(),
                Some(LaunchError::Arguments)
            );
        }
        let mut collision = arguments();
        collision[7] = OsString::from("8081");
        assert_eq!(
            LaunchConfig::parse(collision).err(),
            Some(LaunchError::Arguments)
        );
    }

    #[test]
    fn native_row_workers_are_explicit_bounded_and_reach_only_the_native_child()
    -> Result<(), LaunchError> {
        let mut native = arguments();
        native.extend(["--profile", "native-chat", "--native-engine"].map(OsString::from));
        assert_eq!(LaunchConfig::parse(native.clone())?.native_row_workers, 4);
        for invalid in ["0", "2", "3", "5", "16", "01", "+4", "4.0", " 4"] {
            let mut rejected = native.clone();
            rejected.extend(["--native-row-workers", invalid].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }
        let mut missing = native.clone();
        missing.push("--native-row-workers".into());
        assert_eq!(
            LaunchConfig::parse(missing).err(),
            Some(LaunchError::Arguments)
        );
        let mut repeated = native.clone();
        repeated
            .extend(["--native-row-workers", "1", "--native-row-workers", "4"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(repeated).err(),
            Some(LaunchError::Arguments)
        );
        for workers in ["4", "8", "12"] {
            let mut reference = arguments();
            reference.extend(["--native-row-workers", workers].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(reference).err(),
                Some(LaunchError::Arguments)
            );
        }
        let data = std::env::temp_dir().join("Bonsai-row-routing");
        let key = data.join("backend.key");
        let plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        for workers in ["1", "4", "8", "12"] {
            let mut args = native.clone();
            args.extend(["--native-row-workers", workers].map(OsString::from));
            let config = LaunchConfig::parse(args)?;
            let child = config.native_arguments(&plan, Some(&key));
            let expected_flag = workers != "1";
            assert_eq!(
                child.iter().filter(|arg| *arg == "--row-workers").count(),
                usize::from(expected_flag)
            );
            if expected_flag {
                assert!(
                    child
                        .array_windows()
                        .any(|[flag, value]| flag == "--row-workers" && value == workers)
                );
            }
            assert!(!child.iter().any(|arg| arg == "--abliterate-lora"));
            assert!(!child.iter().any(|arg| arg == "--use-repacked-ptq1"));
        }
        for family in ["x1", "x2"] {
            let mut args = native.clone();
            args.extend(["--native-row-workers", "1", "--cpu-family", family].map(OsString::from));
            let child = LaunchConfig::parse(args)?.native_arguments(&plan, None);
            for [name, value] in [["--row-workers", "1"], ["--cpu-family", family]] {
                assert!(
                    child
                        .array_windows()
                        .any(|[flag, argument]| flag == name && argument == value)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn daisyrose_lora_cli_gate_and_native_arguments_wire_sections_and_flags()
    -> Result<(), LaunchError> {
        let data = std::env::temp_dir().join("Bonsai-daisyrose-args");
        let key = data.join("backend.key");
        let daisy_path = std::env::temp_dir().join("daisyrose-vet.gguf");
        let daisy_sha = "e".repeat(64);
        let daisy_flag = daisy_path.to_string_lossy().into_owned();

        // Promoted v0.1.34 release pin admits --daisyrose-lora for native Swift launches.
        let admitted_daisy = LaunchConfig::parse(args_with(&[
            "--profile",
            "native-chat",
            "--native-engine",
            "--daisyrose-lora",
            &daisy_flag,
        ]))?;
        assert_eq!(
            admitted_daisy.daisyrose_lora.as_deref(),
            Some(daisy_path.as_path())
        );

        let mut config =
            LaunchConfig::parse(args_with(&["--profile", "native-chat", "--native-engine"]))?;
        config.daisyrose_lora = Some(daisy_path.clone());
        let mut plan = bonsai25_pq2_plan_for(&data, &key)?;
        let initial_limit = plan.working_set_limit_bytes;
        let daisy_reserve =
            usize::try_from(8_000_000 + bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES)
                .map_err(|_| LaunchError::Policy)?;
        plan.working_set_limit_bytes = initial_limit + daisy_reserve;
        plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
            path: daisy_path.clone(),
            bytes: 8_000_000,
            sha256: daisy_sha.clone(),
            max_rank: 16,
        })
        .map_err(|_| LaunchError::Policy)?;
        assert_eq!(plan.native_child_memory_limit_bytes(), initial_limit);

        let pipe_args = config.native_arguments(&plan, None);
        assert!(has_flag_pair(
            &pipe_args,
            "--verified-sections",
            std::ffi::OsStr::new("2")
        ));
        assert!(has_flag_pair(
            &pipe_args,
            "--daisyrose-lora",
            daisy_path.as_os_str()
        ));
        assert!(has_flag_pair(
            &pipe_args,
            "--daisyrose-lora-bytes",
            std::ffi::OsStr::new("8000000")
        ));
        assert!(has_flag_pair(
            &pipe_args,
            "--daisyrose-lora-sha256",
            std::ffi::OsStr::new(daisy_sha.as_str())
        ));
        Ok(())
    }

    fn build_test_daisyrose_gguf(path: &std::path::Path, rank: u16) -> std::io::Result<String> {
        let mut kv = Vec::new();
        let push_str = |out: &mut Vec<u8>, s: &str| {
            let len = u64::try_from(s.len()).unwrap_or(0);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |out: &mut Vec<u8>, key: &str, val: &str| {
            push_str(out, key);
            out.extend_from_slice(&8_u32.to_le_bytes());
            push_str(out, val);
        };
        let push_kv_f32 = |out: &mut Vec<u8>, key: &str, val: f32| {
            push_str(out, key);
            out.extend_from_slice(&6_u32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        };
        let push_kv_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
            push_str(out, key);
            out.extend_from_slice(&4_u32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        };
        push_kv_str(&mut kv, "general.type", "adapter");
        push_kv_str(&mut kv, "adapter.type", "lora");
        push_kv_f32(&mut kv, "adapter.lora.alpha", 16.0);
        push_kv_f32(&mut kv, "adapter.lora_alpha", 16.0);
        push_kv_u32(&mut kv, "general.alignment", 32);

        let r_u64 = u64::from(rank);
        let a_data = [0x00_u8, 0x3c].repeat(4 * usize::from(rank));
        let b_data = [0x00_u8, 0x3c].repeat(usize::from(rank) * 3);
        let tensors = [
            ("blk.0.ffn_down.weight.lora_a", [4_u64, r_u64], a_data),
            ("blk.0.ffn_down.weight.lora_b", [r_u64, 3_u64], b_data),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&5_u64.to_le_bytes());
        out.extend_from_slice(&kv);

        let mut offset = 0_usize;
        for (name, dims, data) in &tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&2_u32.to_le_bytes());
            out.extend_from_slice(&dims[0].to_le_bytes());
            out.extend_from_slice(&dims[1].to_le_bytes());
            out.extend_from_slice(&1_u32.to_le_bytes());
            out.extend_from_slice(&(u64::try_from(offset).unwrap_or(0)).to_le_bytes());
            offset += data.len().next_multiple_of(32);
        }
        let header_padded = out.len().next_multiple_of(32);
        out.resize(header_padded, 0);
        for (_, _, data) in &tensors {
            out.extend_from_slice(data);
            let padded = data.len().next_multiple_of(32);
            out.resize(out.len() + (padded - data.len()), 0);
        }
        std::fs::write(path, &out)?;
        let expected = bonsai_artifacts::verify_multi_rank_lora_gguf(
            path,
            64,
            u64::try_from(out.len()).map_err(std::io::Error::other)?,
            bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
        )
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        Ok(expected.sha256().to_owned())
    }

    #[test]
    fn daisyrose_no_flag_and_promoted_selection_rules() -> Result<(), LaunchError> {
        let mut no_daisy = arguments();
        no_daisy.extend(
            [
                "--profile",
                "native-chat",
                "--native-engine",
                "--no-daisyrose-lora",
            ]
            .map(OsString::from),
        );
        let no_daisy_cfg = LaunchConfig::parse(no_daisy.clone())?;
        assert!(no_daisy_cfg.no_daisyrose_lora);

        let mut duplicate_no_daisy = no_daisy.clone();
        duplicate_no_daisy.push("--no-daisyrose-lora".into());
        assert_eq!(
            LaunchConfig::parse(duplicate_no_daisy).err(),
            Some(LaunchError::Arguments)
        );

        let mut conflict = no_daisy;
        conflict.extend([
            OsString::from("--daisyrose-lora"),
            OsString::from(r"C:\ExternalData\daisy.gguf"),
        ]);
        assert_eq!(
            LaunchConfig::parse(conflict).err(),
            Some(LaunchError::Arguments)
        );

        let mut ref_no_daisy = arguments();
        ref_no_daisy.push("--no-daisyrose-lora".into());
        assert_eq!(
            LaunchConfig::parse(ref_no_daisy).err(),
            Some(LaunchError::Arguments)
        );

        let promoted_path = std::path::PathBuf::from(r"C:\ExternalData\adapters\rev\daisy.gguf");
        let promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
            path: promoted_path.clone(),
            bytes: 1024,
            sha256: "a".repeat(64),
            base_model_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256().into(),
            envelope: "npu-friendly".into(),
            dtype: "f16".into(),
            max_rank: 16,
            target_count: 1,
            repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            release: None,
            filename: "daisy.gguf".into(),
            url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/daisy.gguf".into(),
            default_enabled: true,
            default_scale_tenths: Some(10),
        };
        let mut unpromoted = promoted.clone();
        unpromoted.default_enabled = false;
        let mut wrong_base = promoted.clone();
        wrong_base.base_model_sha256 = "0".repeat(64);

        let mut base_args = arguments();
        base_args.extend(["--profile", "native-chat"].map(OsString::from));
        let base_cfg = LaunchConfig::parse(base_args)?;

        assert_eq!(
            base_cfg.resolve_daisyrose_selection_with(Some(unpromoted.clone())),
            None
        );
        assert_eq!(
            base_cfg.resolve_daisyrose_selection_with(Some(wrong_base)),
            None
        );
        assert_eq!(
            base_cfg.resolve_daisyrose_selection_with(Some(promoted.clone())),
            Some(super::DaisyRoseSelection::Pinned {
                artifact: Box::new(promoted.clone()),
                explicitly_passed: false,
            })
        );
        assert_eq!(
            no_daisy_cfg.resolve_daisyrose_selection_with(Some(promoted.clone())),
            None
        );

        let mut explicit_matching = LaunchConfig::parse({
            let mut args = arguments();
            args.extend(["--profile", "native-chat"].map(OsString::from));
            args
        })?;
        explicit_matching.daisyrose_lora = Some(std::path::PathBuf::from(
            r"c:/externaldata/adapters/rev/daisy.gguf",
        ));
        assert_eq!(
            explicit_matching.resolve_daisyrose_selection_with(Some(promoted.clone())),
            Some(super::DaisyRoseSelection::Pinned {
                artifact: Box::new(promoted.clone()),
                explicitly_passed: true,
            })
        );
        assert_eq!(
            explicit_matching.resolve_daisyrose_selection_with(Some(unpromoted.clone())),
            Some(super::DaisyRoseSelection::Pinned {
                artifact: Box::new(unpromoted),
                explicitly_passed: true,
            })
        );

        let other_path = std::path::PathBuf::from(r"C:\ExternalData\other.gguf");
        explicit_matching.daisyrose_lora = Some(other_path.clone());
        assert_eq!(
            explicit_matching.resolve_daisyrose_selection_with(Some(promoted)),
            Some(super::DaisyRoseSelection::Explicit(other_path))
        );
        Ok(())
    }

    #[test]
    fn daisyrose_active_cache_aliases_preserve_explicit_pin() -> std::io::Result<()> {
        let launch_error = |error| std::io::Error::other(format!("{error:?}"));
        let dir = crate::test_util::TempDir::new("Bonsai-daisyrose-cache-aliases")?;
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        let mut config = LaunchConfig::parse(args).map_err(launch_error)?;
        config.data = dir.path().to_path_buf();

        let revision = "1".repeat(40);
        let hosted = config
            .data
            .join("adapters")
            .join(&revision)
            .join("hosted.gguf");
        std::fs::create_dir_all(
            hosted
                .parent()
                .ok_or_else(|| std::io::Error::other("Missing hosted adapter parent"))?,
        )?;
        let sha256 = build_test_daisyrose_gguf(&hosted, 4)?;
        let bytes = std::fs::metadata(&hosted)?.len();
        let local = config
            .data
            .join("adapters")
            .join(&sha256)
            .join("daisyrose-npu-r16-drw1.gguf");
        std::fs::create_dir_all(
            local
                .parent()
                .ok_or_else(|| std::io::Error::other("Missing SHA-keyed adapter parent"))?,
        )?;
        std::fs::copy(&hosted, &local)?;

        let mut promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
            path: hosted.clone(),
            bytes,
            sha256: sha256.clone(),
            base_model_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256().into(),
            envelope: "npu-friendly".into(),
            dtype: "f16".into(),
            max_rank: 4,
            target_count: 1,
            repository: "example/DaisyRose".into(),
            revision: revision.clone(),
            release: None,
            filename: "hosted.gguf".into(),
            url: format!(
                "https://raw.githubusercontent.com/example/DaisyRose/{revision}/hosted.gguf"
            ),
            default_enabled: true,
            default_scale_tenths: Some(10),
        };

        // The hosted destination exists, but naming the older SHA-keyed copy still uses the lock.
        config.daisyrose_lora = Some(local.clone());
        let pinned_local = config
            .resolve_daisyrose_selection_with(Some(promoted.clone()))
            .ok_or_else(|| std::io::Error::other("Missing explicit local adapter selection"))?;
        let verified = LaunchConfig::verify_daisyrose_selection(&pinned_local)
            .map_err(launch_error)?
            .ok_or_else(|| std::io::Error::other("Missing verified local adapter"))?;
        assert_eq!(verified.guard.path(), local);
        assert_eq!(verified.guard.sha256(), sha256);
        assert_eq!(verified.default_scale_tenths, 10);
        assert!(!verified.sheddable);
        drop(verified);

        let mut modified = std::fs::read(&local)?;
        modified
            .last_chunk_mut::<32>()
            .ok_or_else(|| std::io::Error::other("Missing final fixture tensor"))?[0] = 1;
        std::fs::write(&local, &modified)?;
        assert_eq!(
            LaunchConfig::verify_daisyrose_selection(&pinned_local).err(),
            Some(LaunchError::Adapter)
        );

        let custom = dir.path().join("custom.gguf");
        std::fs::write(&custom, modified)?;
        config.daisyrose_lora = Some(custom.clone());
        let custom_selection = config
            .resolve_daisyrose_selection_with(Some(promoted.clone()))
            .ok_or_else(|| std::io::Error::other("Missing custom adapter selection"))?;
        assert_eq!(
            custom_selection,
            super::DaisyRoseSelection::Explicit(custom)
        );
        assert_eq!(
            LaunchConfig::verify_daisyrose_selection(&custom_selection)
                .map_err(launch_error)?
                .ok_or_else(|| std::io::Error::other("Missing verified custom adapter"))?
                .default_scale_tenths,
            0
        );

        // A hosted file can appear after selection resolved to the local cache path.
        config.daisyrose_lora = Some(hosted.clone());
        promoted.path = local;
        let pinned_hosted = config
            .resolve_daisyrose_selection_with(Some(promoted))
            .ok_or_else(|| std::io::Error::other("Missing explicit hosted adapter selection"))?;
        let verified = LaunchConfig::verify_daisyrose_selection(&pinned_hosted)
            .map_err(launch_error)?
            .ok_or_else(|| std::io::Error::other("Missing verified hosted adapter"))?;
        assert_eq!(verified.guard.path(), hosted);
        assert_eq!(verified.default_scale_tenths, 10);
        Ok(())
    }

    #[test]
    fn daisyrose_pinned_verification_recovers_optional_local_copy() -> std::io::Result<()> {
        let dir = crate::test_util::TempDir::new("Bonsai-daisyrose-verify")?;
        let gguf_path = dir.path().join("daisy-test.gguf");
        let sha256 = build_test_daisyrose_gguf(&gguf_path, 4)?;
        let bytes = std::fs::metadata(&gguf_path)?.len();

        let promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
            path: gguf_path.clone(),
            bytes,
            sha256: sha256.clone(),
            base_model_sha256: "b".repeat(64),
            envelope: "npu-friendly".into(),
            dtype: "f16".into(),
            max_rank: 4,
            target_count: 1,
            repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            release: None,
            filename: "daisy-test.gguf".into(),
            url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/daisy-test.gguf".into(),
            default_enabled: true,
            default_scale_tenths: Some(10),
        };

        let verify = |artifact: bonsai_cpu_policy::DaisyRoseLoraArtifact, explicit: bool| {
            LaunchConfig::verify_daisyrose_selection(&super::DaisyRoseSelection::Pinned {
                artifact: Box::new(artifact),
                explicitly_passed: explicit,
            })
        };

        let verified = verify(promoted.clone(), false)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?
            .ok_or_else(|| std::io::Error::other("Expected verified DaisyRose"))?;
        assert_eq!(verified.default_scale_tenths, 10);
        assert!(verified.sheddable);
        assert_eq!(verified.guard.sha256(), sha256);
        assert_eq!(verified.guard.bytes(), bytes);
        drop(verified);

        let mutations: [fn(&mut bonsai_cpu_policy::DaisyRoseLoraArtifact); 6] = [
            |a| a.sha256 = "0".repeat(64),
            |a| a.bytes = a.bytes.saturating_sub(1),
            |a| a.target_count = 2,
            |a| a.max_rank = 3,
            |a| a.max_rank = 5,
            |a| a.dtype = "f32".to_owned(),
        ];
        for mutate in mutations {
            let mut candidate = promoted.clone();
            mutate(&mut candidate);
            assert_eq!(verify(candidate, false).err(), Some(LaunchError::Adapter));
        }

        let mut local = promoted.clone();
        local.url.clear();
        for explicit in [false, true] {
            let verified = verify(local.clone(), explicit)
                .map_err(|error| std::io::Error::other(format!("{error:?}")))?
                .ok_or_else(|| std::io::Error::other("Expected verified local DaisyRose"))?;
            assert_eq!(verified.default_scale_tenths, 10);
            assert_eq!(verified.guard.sha256(), sha256);
            assert_eq!(verified.sheddable, !explicit);
        }

        // Change a finite factor value in the final aligned tensor, retaining the file length.
        let mut corrupted = std::fs::read(&gguf_path)?;
        corrupted
            .last_chunk_mut::<32>()
            .ok_or_else(|| std::io::Error::other("Missing final fixture tensor"))?[0] = 1;
        std::fs::write(&gguf_path, &corrupted)?;
        assert!(matches!(verify(local.clone(), false), Ok(None)));
        assert_eq!(
            verify(local.clone(), true).err(),
            Some(LaunchError::Adapter)
        );
        assert_eq!(
            verify(promoted.clone(), false).err(),
            Some(LaunchError::Adapter)
        );
        assert_eq!(std::fs::read(&gguf_path)?, corrupted);

        // Restoring the same locked bytes makes the adapter available on the next attempt.
        assert_eq!(build_test_daisyrose_gguf(&gguf_path, 4)?, sha256);
        assert!(matches!(verify(local.clone(), false), Ok(Some(_))));

        std::fs::remove_file(&gguf_path)?;
        assert!(matches!(verify(local.clone(), false), Ok(None)));
        assert_eq!(verify(local, true).err(), Some(LaunchError::Adapter));
        assert_eq!(verify(promoted, false).err(), Some(LaunchError::Adapter));
        Ok(())
    }

    #[test]
    fn daisyrose_tight_ram_sheds_promoted_but_rejects_explicit() -> Result<(), LaunchError> {
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        let config = LaunchConfig::parse(args)?;
        let daisy_reserve = 80 * 1024 * 1024_u64;
        let max_probe = 64 * 1024 * 1024 * 1024_u64;

        fn find_min_budget(max_probe: u64, probe: impl Fn(u64) -> bool) -> u64 {
            let mut lo = 1_u64;
            let mut hi = max_probe;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if probe(mid) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            lo
        }

        let min_calibrated = find_min_budget(max_probe, |bytes| {
            config
                .calibrated_context_plan_with_daisyrose(bytes, false, 0)
                .is_ok()
        });
        assert_eq!(
            config
                .resolve_calibrated_daisyrose_admission(
                    min_calibrated - 1,
                    false,
                    daisy_reserve,
                    true,
                )
                .err(),
            Some(LaunchError::Memory)
        );
        for boundary in [min_calibrated, min_calibrated + daisy_reserve - 1] {
            let (_plan, admitted) = config.resolve_calibrated_daisyrose_admission(
                boundary,
                false,
                daisy_reserve,
                true,
            )?;
            assert!(!admitted);
            assert_eq!(
                config
                    .resolve_calibrated_daisyrose_admission(boundary, false, daisy_reserve, false)
                    .err(),
                Some(LaunchError::Memory)
            );
        }
        let (_plan, admitted) = config.resolve_calibrated_daisyrose_admission(
            min_calibrated + daisy_reserve,
            false,
            daisy_reserve,
            true,
        )?;
        assert!(admitted);

        Ok(())
    }

    #[test]
    fn snapdragon_x1_host_defaults_native_row_workers_to_eight() -> Result<(), LaunchError> {
        use bonsai_cpu_policy::hardware::SnapdragonFamily;

        let mut swift = arguments();
        swift.extend(["--profile", "native-chat"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_for_family(swift.clone(), Some(SnapdragonFamily::XElite))?
                .native_row_workers,
            8
        );
        assert_eq!(
            LaunchConfig::parse_for_family(swift.clone(), Some(SnapdragonFamily::X2EliteExtreme))?
                .native_row_workers,
            8
        );
        assert_eq!(
            LaunchConfig::parse_for_family(swift.clone(), None)?.native_row_workers,
            4
        );
        let mut explicit = swift.clone();
        explicit.extend(["--native-row-workers", "12"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_for_family(explicit, Some(SnapdragonFamily::XElite))?
                .native_row_workers,
            12
        );
        assert_eq!(
            LaunchConfig::parse_for_family(arguments(), Some(SnapdragonFamily::XElite))?
                .native_row_workers,
            1
        );
        Ok(())
    }

    #[test]
    fn host_memory_constraint_selects_ptq1_dynamically_while_respecting_cache_and_overrides()
    -> Result<(), LaunchError> {
        use bonsai_cpu_policy::{Bonsai25MemorySnapshot, Bonsai25Variant, bonsai25_model_artifact};

        const GIB: u64 = 1024 * 1024 * 1024;
        let healthy = Some(Bonsai25MemorySnapshot {
            total_physical_bytes: 32 * GIB,
            available_physical_bytes: 20 * GIB,
        });
        let constrained_16g = Some(Bonsai25MemorySnapshot {
            total_physical_bytes: 16 * GIB,
            available_physical_bytes: 15 * GIB,
        });
        let constrained_32g = Some(Bonsai25MemorySnapshot {
            total_physical_bytes: 32 * GIB,
            available_physical_bytes: 11 * GIB,
        });

        let root =
            std::env::temp_dir().join(format!("Bonsai-broker-dyn-ptq1-{}", std::process::id()));
        if root.exists() {
            std::fs::remove_dir_all(&root).map_err(|_| LaunchError::Path)?;
        }
        std::fs::create_dir_all(&root).map_err(|_| LaunchError::Path)?;
        let data = root.join("data");
        std::fs::create_dir_all(&data).map_err(|_| LaunchError::Path)?;

        let make_args = |extra: &[&str]| -> Vec<OsString> {
            let mut out = vec![
                "--launch-development".into(),
                "--require-native-sandbox".into(),
                "--profile".into(),
                "native-chat".into(),
                "--data-directory".into(),
                data.clone().into_os_string(),
                "--evidence-parent".into(),
                root.clone().into_os_string(),
                "--frontend-port".into(),
                "0".into(),
                "--backend-port".into(),
                "8081".into(),
            ];
            out.extend(extra.iter().map(OsString::from));
            out
        };

        // No files cached yet: constrained hosts select PTQ1, healthy hosts keep PQ2.
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&[]), None, constrained_16g)?.bonsai25_variant(),
            Some(Bonsai25Variant::Ptq1)
        );
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&[]), None, constrained_32g)?.bonsai25_variant(),
            Some(Bonsai25Variant::Ptq1)
        );
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&[]), None, healthy)?.bonsai25_variant(),
            Some(Bonsai25Variant::Pq2)
        );

        // Explicit flags override host memory.
        assert_eq!(
            LaunchConfig::parse_for_host(
                make_args(&["--bonsai-2-5", "pq2"]),
                None,
                constrained_16g
            )?
            .bonsai25_variant(),
            Some(Bonsai25Variant::Pq2)
        );
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&["--bonsai-2-5", "ptq1"]), None, healthy)?
                .bonsai25_variant(),
            Some(Bonsai25Variant::Ptq1)
        );

        // Single cached PTQ1 file stays selected even with healthy RAM.
        let ptq1_path = bonsai25_model_artifact(&data, Bonsai25Variant::Ptq1)
            .map_err(|_| LaunchError::Policy)?
            .path;
        std::fs::create_dir_all(ptq1_path.parent().ok_or(LaunchError::Path)?)
            .map_err(|_| LaunchError::Path)?;
        std::fs::write(&ptq1_path, b"placeholder").map_err(|_| LaunchError::Path)?;
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&[]), None, healthy)?.bonsai25_variant(),
            Some(Bonsai25Variant::Ptq1)
        );

        // Both cached: switches back to dynamic memory constraint selection.
        let pq2_path = bonsai25_model_artifact(&data, Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?
            .path;
        std::fs::write(&pq2_path, b"placeholder").map_err(|_| LaunchError::Path)?;
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&[]), None, healthy)?.bonsai25_variant(),
            Some(Bonsai25Variant::Pq2)
        );
        assert_eq!(
            LaunchConfig::parse_for_host(make_args(&[]), None, constrained_32g)?.bonsai25_variant(),
            Some(Bonsai25Variant::Ptq1)
        );

        std::fs::remove_dir_all(&root).map_err(|_| LaunchError::Path)?;
        Ok(())
    }

    #[test]
    fn prompt_reuse_is_explicit_native_only_and_reaches_the_owned_child() -> Result<(), LaunchError>
    {
        use crate::inference::PromptReuseMode;
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(native.clone())?.prompt_reuse,
            PromptReuseMode::Disabled
        );
        let data = std::env::temp_dir().join("Bonsai-prefix-routing");
        let key = data.join("backend.key");
        let plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        for (name, mode) in [
            ("disabled", PromptReuseMode::Disabled),
            ("latest", PromptReuseMode::Latest),
            ("prompt-end-and-latest", PromptReuseMode::PromptEndAndLatest),
        ] {
            let mut selected = native.clone();
            selected.extend(["--prompt-reuse", name].map(OsString::from));
            let config = LaunchConfig::parse(selected.clone())?;
            assert_eq!(config.prompt_reuse, mode);
            let child = config.native_arguments(&plan, Some(&key));
            assert_eq!(
                child
                    .array_windows()
                    .filter(|[flag, value]| flag == "--prompt-reuse" && value == mode.as_str())
                    .count(),
                usize::from(mode.enabled())
            );
            selected.extend(["--prompt-reuse", name].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(selected).err(),
                Some(LaunchError::Arguments)
            );
        }
        for value in ["Latest", "true", "", "snapshot", "approximate"] {
            let mut invalid = native.clone();
            invalid.extend(["--prompt-reuse", value].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(invalid).err(),
                Some(LaunchError::Arguments)
            );
        }
        let mut reference = arguments();
        reference.extend(["--prompt-reuse", "latest"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(reference).err(),
            Some(LaunchError::Arguments)
        );
        Ok(())
    }

    #[test]
    fn kv_cache_selection_rejects_unsupported_pins_and_reaches_only_the_native_child()
    -> Result<(), LaunchError> {
        use crate::inference::KvCache;
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(native.clone())?.kv_cache,
            Some(KvCache::Rsq4)
        );
        let mut selected = native.clone();
        selected.extend(["--kv-cache", "f16"].map(OsString::from));
        assert_eq!(LaunchConfig::parse(selected)?.kv_cache, Some(KvCache::F16));
        selected = native.clone();
        selected.extend(["--kv-cache", "rsq4"].map(OsString::from));
        assert_eq!(LaunchConfig::parse(selected)?.kv_cache, Some(KvCache::Rsq4));
        for suffix in [
            vec!["--kv-cache", "F16"],
            vec!["--kv-cache"],
            vec!["--kv-cache", "f16", "--kv-cache", "f16"],
        ] {
            let mut rejected = native.clone();
            rejected.extend(suffix.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }
        let mut rsq4kvf = native.clone();
        rsq4kvf.extend(["--kv-cache", "rsq4kvf"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rsq4kvf)?.kv_cache,
            Some(KvCache::Rsq4Kvf)
        );
        let mut unsupported = native.clone();
        unsupported.extend(["--kv-cache", "rsq4k3v"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(unsupported).err(),
            Some(LaunchError::NativeRuntime),
            "rsq4k3v ({:?}) should wait for its reviewed release pin",
            KvCache::Rsq4K3v
        );
        let data = std::env::temp_dir().join("Bonsai-kv-routing");
        let key = data.join("backend.key");
        let plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        let mut config = LaunchConfig::parse(native)?;
        for policy in [
            KvCache::Rsq4,
            KvCache::Rsq4Kvf,
            KvCache::F16,
            KvCache::Rsq4K3v,
        ] {
            config.kv_cache = Some(policy);
            let child = config.native_arguments(&plan, Some(&key));
            assert_eq!(
                child
                    .array_windows::<2>()
                    .filter(|[flag, value]| flag == "--kv-cache" && value == policy.as_str())
                    .count(),
                1
            );
        }
        Ok(())
    }

    #[test]
    fn placement_selection_is_native_only_gated_and_reaches_the_owned_child()
    -> Result<(), LaunchError> {
        use crate::inference::Placement;
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));
        let mut config = LaunchConfig::parse(native.clone())?;
        assert_eq!(config.placement, Placement::Auto);
        let mut selected = native.clone();
        selected.extend(["--placement", "auto"].map(OsString::from));
        assert_eq!(LaunchConfig::parse(selected)?.placement, Placement::Auto);
        selected = native.clone();
        selected.extend(["--placement", "cpu"].map(OsString::from));
        assert_eq!(LaunchConfig::parse(selected)?.placement, Placement::Cpu);
        for suffix in [
            vec!["--placement"],
            vec!["--placement", "CPU"],
            vec!["--placement", ""],
            vec!["--placement", "npu"],
            vec!["--placement", "auto", "--placement", "cpu"],
        ] {
            let mut rejected = native.clone();
            rejected.extend(suffix.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }
        for (flag, expected) in [
            ("vulkan", Placement::Vulkan),
            ("composite", Placement::Composite),
        ] {
            let mut admitted = native.clone();
            admitted.extend(["--placement", flag].map(OsString::from));
            assert_eq!(LaunchConfig::parse(admitted)?.placement, expected);
        }
        for placement in ["auto", "cpu", "vulkan", "composite"] {
            let mut rejected = arguments();
            rejected.extend(["--placement", placement].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }
        let data = std::env::temp_dir().join("Bonsai-placement-routing");
        let key = data.join("backend.key");
        let plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        let admitted = config.native_context_plan(20 * 1024 * 1024 * 1024)?;
        for placement in [
            Placement::Auto,
            Placement::Cpu,
            Placement::Vulkan,
            Placement::Composite,
        ] {
            // Model-free routing control for the exact reviewed source-bound release.
            config.placement = placement;
            let child = config.native_arguments(&plan, Some(&key));
            let expected =
                (placement != Placement::Auto).then_some(std::ffi::OsStr::new(placement.as_str()));
            assert_eq!(
                child
                    .array_windows::<2>()
                    .filter(|[flag, _]| flag == "--placement")
                    .map(|[_, value]| value.as_os_str())
                    .collect::<Vec<_>>(),
                expected.into_iter().collect::<Vec<_>>()
            );
            assert_eq!(
                config.native_context_plan(20 * 1024 * 1024 * 1024)?,
                admitted
            );
        }
        let pipe_child = config.native_arguments(&plan, None);
        assert!(pipe_child.iter().any(|arg| arg == "--broker-pipe"));
        assert!(
            !pipe_child
                .iter()
                .any(|arg| arg == "--port" || arg == "--key-file")
        );
        Ok(())
    }

    #[test]
    fn native_context_sizing_preserves_packed_and_f16_admission() -> Result<(), LaunchError> {
        use crate::inference::KvCache;
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        let mut config = LaunchConfig::parse(args)?;
        // The exact reviewed release implements paired launch flags and the
        // selected-cache accounting contract. Other identities remain rejected.
        assert!(config.memory_context_supported());
        let gib = 1024 * 1024 * 1024_u64;
        let available = 20 * gib;
        // Under promoted 0.1.34 calibrated-CoW admission, full 262,144 K4/V4 context fits at 20 GiB,
        // while constrained 18 GiB scales back cleanly below 262,144.
        let packed_18g = config.native_context_plan(18 * gib)?;
        assert!(packed_18g.context_tokens < 262_144);
        let packed = config.native_context_plan(available)?;
        assert_eq!(packed.context_tokens, 262_144);
        assert_eq!(
            config.native_context_plan(24 * gib)?.context_tokens,
            262_144
        );
        config.kv_cache = Some(KvCache::Rsq4K3v);
        let capacity = config.native_context_plan(available)?;
        assert_eq!(capacity.context_tokens, 262_144);
        assert!(config.memory_context_supported());
        config.kv_cache = Some(KvCache::F16);
        let f16 = config.native_context_plan(available)?;
        assert!(f16.context_tokens < packed.context_tokens);
        assert!(config.native_context_plan(0).is_err());
        config.kv_cache = None;
        assert_eq!(config.native_context_plan(available)?, f16);

        Ok(())
    }

    #[test]
    fn native_chat_accepts_legacy_profile_alias_and_rejects_swift_publisher() {
        for profile in ["native-chat", "swift-pq2-assessment"] {
            let mut native = arguments();
            native.extend(["--profile", profile].map(OsString::from));
            assert!(LaunchConfig::parse(native.clone()).is_ok_and(|config| {
                config.uses_native_engine()
                    && config.native_row_workers == 4
                    && config.bonsai25_variant() == Some(bonsai_cpu_policy::Bonsai25Variant::Pq2)
            }));
            for (engine, expected) in [
                ("--native-engine", None),
                ("--publisher-engine", Some(LaunchError::RetiredPublisher)),
            ] {
                let mut selected = native.clone();
                selected.push(engine.into());
                assert_eq!(LaunchConfig::parse(selected.clone()).err(), expected);
                selected.push(engine.into());
                assert_eq!(
                    LaunchConfig::parse(selected).err(),
                    Some(LaunchError::Arguments)
                );
            }
        }
        let mut reference = arguments();
        reference.push("--publisher-engine".into());
        assert!(LaunchConfig::parse(reference).is_ok_and(|config| {
            !config.uses_native_engine() && config.native_row_workers == 1
        }));
        let mut invalid_reference = arguments();
        invalid_reference.push("--native-engine".into());
        assert_eq!(
            LaunchConfig::parse(invalid_reference).err(),
            Some(LaunchError::Arguments)
        );
    }

    #[test]
    fn native_readiness_requires_exact_model_template_runtime_context_and_seed()
    -> std::io::Result<()> {
        use bonsai_cpu_policy::Bonsai25Variant;
        use serde_json::json;
        let workers = super::WorkerReadiness::new(4);
        let variant = Bonsai25Variant::Pq2;
        let model = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": variant.sha256(),
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "weight_representation": variant.representation_name(),
            "context_tokens": 8192,
            "seed": 42,
            "row_workers": 4,
            "prefill_row_workers": 4,
            "kv_cache": "rsq4",
            "startup_graph_identity": format!(
                "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1",
                variant.sha256()
            ),
            "startup_projection": {
                "schema_version": 1,
                "requested": "auto",
                "effective": "cpu",
                "identity": null,
                "resident_tensors": 0,
                "resident_weight_bytes": 0,
                "host_metadata_bytes": 0
            }
        });
        let repr = super::WeightRepresentation::Bonsai25(variant);
        let body = serde_json::to_string(&json!({"data":[model]}))?;
        assert!(
            super::identity::validate_native_identity_for_representation(
                &response(&body),
                repr,
                super::WorkerReadiness {
                    kv_cache: Some(crate::inference::KvCache::Rsq4),
                    ..workers
                }
            )
            .is_ok()
        );
        assert!(
            super::identity::validate_native_identity_for_representation(
                &response(&body),
                super::WeightRepresentation::Source,
                workers
            )
            .is_err()
        );
        for (field, changed) in [
            ("id", json!("foreign")),
            ("object", json!("list")),
            ("model_sha256", json!("0".repeat(64))),
            ("template_sha256", json!("0".repeat(64))),
            ("runtime", json!("Prism")),
            ("context_tokens", json!(8193)),
            ("seed", json!(43)),
            ("prefill_row_workers", json!(8)),
            ("prefill_row_workers", json!(null)),
            ("weight_representation", json!(null)),
        ] {
            let mut changed_model = model.clone();
            changed_model[field] = changed;
            let body = serde_json::to_string(&json!({"data":[changed_model]}))?;
            assert!(
                super::identity::validate_native_identity_for_representation(
                    &response(&body),
                    repr,
                    super::WorkerReadiness {
                        kv_cache: Some(crate::inference::KvCache::Rsq4),
                        ..workers
                    }
                )
                .is_err(),
                "{field}"
            );
        }
        for data in [
            json!([]),
            json!([model.clone(), model]),
            json!([["positional"]]),
        ] {
            let body = serde_json::to_string(&json!({"data":data}))?;
            assert!(
                super::identity::validate_native_identity_for_representation(
                    &response(&body),
                    repr,
                    super::WorkerReadiness {
                        kv_cache: Some(crate::inference::KvCache::Rsq4),
                        ..workers
                    }
                )
                .is_err()
            );
        }
        let duplicate = body.replace("\"seed\":42", "\"seed\":42,\"seed\":42");
        assert!(
            super::identity::validate_native_identity_for_representation(
                &response(&duplicate),
                repr,
                super::WorkerReadiness {
                    kv_cache: Some(crate::inference::KvCache::Rsq4),
                    ..workers
                }
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn native_readiness_rejects_legacy_abliteration_adapter_fields() -> std::io::Result<()> {
        use bonsai_cpu_policy::Bonsai25Variant;
        use serde_json::json;
        let variant = Bonsai25Variant::Pq2;
        let workers = super::WorkerReadiness {
            kv_cache: Some(crate::inference::KvCache::Rsq4),
            ..super::WorkerReadiness::new(4)
        };
        for field in [
            "adapter_sha256",
            "supports_abliteration_scale",
            "abliteration_scale_range",
        ] {
            let model = json!({
                "id": variant.model_id(),
                "object": "model",
                "model_sha256": variant.sha256(),
                "template_sha256": crate::inference::TEMPLATE_SHA256,
                "runtime": "prism-inference",
                "weight_representation": variant.representation_name(),
                "context_tokens": 8192,
                "seed": 42,
                "row_workers": 4,
                "prefill_row_workers": 4,
                "kv_cache": "rsq4",
                "startup_graph_identity": format!(
                    "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1",
                    variant.sha256()
                ),
                "startup_projection": {
                    "schema_version": 1,
                    "requested": "auto",
                    "effective": "cpu",
                    "identity": null,
                    "resident_tensors": 0,
                    "resident_weight_bytes": 0,
                    "host_metadata_bytes": 0
                },
                field: null
            });
            let body = serde_json::to_string(&json!({"data":[model]}))?;
            assert!(
                super::identity::validate_native_identity_for_representation(
                    &response(&body),
                    super::WeightRepresentation::Bonsai25(variant),
                    workers
                )
                .is_err(),
                "{field}"
            );
        }
        Ok(())
    }

    #[test]
    fn profiles_are_explicit_exact_unique_and_default_to_reference() {
        let default = LaunchConfig::parse(arguments());
        assert_eq!(
            default.map(|config| config.profile()),
            Ok(LaunchProfile::ReferenceCpu)
        );
        for profile in [LaunchProfile::ReferenceCpu, LaunchProfile::NativeChat] {
            let mut args = arguments();
            args.extend([OsString::from("--profile"), OsString::from(profile.name())]);
            assert_eq!(
                LaunchConfig::parse(args).map(|config| config.profile()),
                Ok(profile)
            );
        }
        for extra in [
            vec!["--profile"],
            vec!["--profile", ""],
            vec!["--profile", "Swift-pq2-assessment"],
            vec!["--profile", "swift-ptq1-assessment"],
            vec!["--profile", "C:\\ExternalProfile.json"],
            vec!["--profile", "native-chat", "--profile", "reference-cpu"],
            vec!["--profile", "native-chat", "--lora", "C:\\Adapter.gguf"],
            vec!["--profile", "native-chat", "--model", "C:\\Other.gguf"],
            vec!["--profile", "native-chat", "--runtime", "C:\\Other.exe"],
            vec!["--profile", "native-chat", "--batch-size", "256"],
        ] {
            let mut args = arguments();
            args.extend(extra.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(args).err(),
                Some(LaunchError::Arguments)
            );
        }
    }

    fn response(body: &str) -> Vec<u8> {
        crate::test_util::http_json_response(body)
    }

    #[test]
    fn readiness_requires_bounded_complete_unambiguous_json() {
        assert!(validate_health(&response(r#"{"status":"ok"}"#)).is_ok());
        assert!(validate_health(&response(r#"{"status":"loading model"}"#)).is_err());
        assert!(validate_health(&response(r#"{"status":"ok","extra":true}"#)).is_err());
        assert!(validate_health(&response(r#"["ok"]"#)).is_err());
        assert!(validate_health(&response(r#"{"status":"ok"}garbage"#)).is_err());
        let complete = response(r#"{"status":"ok"}"#);
        let complete = String::from_utf8_lossy(&complete);
        assert!(
            validate_health(
                complete
                    .replace("Content-Length: 15", "Content-Length: 00015")
                    .as_bytes()
            )
            .is_ok()
        );
        for length in ["+15", "15x", "99999999999999999999999999999999999999"] {
            assert!(
                validate_health(
                    complete
                        .replace("Content-Length: 15", &format!("Content-Length: {length}"))
                        .as_bytes()
                )
                .is_err()
            );
        }
        for message in [
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}",
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 16\r\n\r\n{\"status\":\"ok\"}",
            "HTTP/1.1 503 Busy\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}",
        ] {
            assert!(validate_health(message.as_bytes()).is_err());
        }
        assert!(validate_health(&vec![b' '; 20 * 1024 + 1]).is_err());
    }

    #[test]
    fn model_readiness_requires_one_data_array_and_denied_unauthenticated_probe() {
        let denied = b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
        let allowed = response(r#"{"object":"list","data":[{"id":"reference"}]}"#);
        assert!(validate_models_pair(denied, &allowed).is_ok());
        assert!(validate_models_pair(&allowed, &allowed).is_err());
        for body in [
            r#"{"object":"list"}"#,
            r#"{"data":null}"#,
            r#"{"data":{},"data":[]}"#,
            r#"{"data":[],"d\u0061ta":[]}"#,
            r#"[[{"id":"reference"}]]"#,
        ] {
            assert!(
                validate_models_pair(denied, &response(body)).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn no_mmproj_and_mmproj_guard_enforce_native_fallback_and_integrity() -> Result<(), LaunchError>
    {
        let mut swift = arguments();
        swift.extend(["--profile", "native-chat"].map(OsString::from));
        let native = LaunchConfig::parse(swift.clone())?;
        assert!(native.runtime_supports_vision());

        let mut opt_out = swift;
        opt_out.push("--no-mmproj".into());
        let parsed_opt_out = LaunchConfig::parse(opt_out.clone())?;
        assert!(parsed_opt_out.no_mmproj);
        assert!(!parsed_opt_out.runtime_supports_vision());
        assert!(parsed_opt_out.mmproj_guard(1)?.is_none());

        // Duplicate --no-mmproj and reference-cpu --no-mmproj are rejected.
        let mut dup = opt_out;
        dup.push("--no-mmproj".into());
        assert_eq!(LaunchConfig::parse(dup).err(), Some(LaunchError::Arguments));
        let mut reference = arguments();
        reference.push("--no-mmproj".into());
        assert_eq!(
            LaunchConfig::parse(reference).err(),
            Some(LaunchError::Arguments)
        );

        // Real temp data directory: missing mmproj falls back cleanly to None;
        // wrong bytes at the locked mmproj path fails closed with Artifacts.
        let temp_dir = crate::test_util::TempDir::new("Bonsai-mmproj-guard-test")
            .map_err(|_| LaunchError::Path)?;
        let temp = temp_dir.path();
        let evidence = temp.join("evidence");
        std::fs::create_dir_all(&evidence).map_err(|_| LaunchError::Path)?;
        let mut temp_cfg = LaunchConfig::parse([
            OsString::from("--launch-development"),
            "--allow-unisolated-backend".into(),
            "--profile".into(),
            "native-chat".into(),
            "--data-directory".into(),
            temp.as_os_str().to_owned(),
            "--evidence-parent".into(),
            evidence.as_os_str().to_owned(),
            "--frontend-port".into(),
            "0".into(),
            "--backend-port".into(),
            "8081".into(),
        ])?;
        assert!(temp_cfg.mmproj_guard(1)?.is_none());

        let artifact =
            bonsai_cpu_policy::bonsai25_mmproj_artifact(temp).map_err(|_| LaunchError::Policy)?;
        if let Some(parent) = artifact.path.parent() {
            std::fs::create_dir_all(parent).map_err(|_| LaunchError::Path)?;
        }
        std::fs::write(&artifact.path, b"not the genuine mmproj").map_err(|_| LaunchError::Path)?;
        assert_eq!(temp_cfg.mmproj_guard(1).err(), Some(LaunchError::Artifacts));
        temp_cfg.no_mmproj = true;
        assert!(temp_cfg.mmproj_guard(1)?.is_none());
        Ok(())
    }

    #[test]
    fn require_broker_pipe_enforces_sandbox_native_engine_and_reviewed_release()
    -> Result<(), LaunchError> {
        let sandboxed_args = |isolation: &str, extra: &[&str]| -> Vec<OsString> {
            let mut args = vec![
                "--launch-development",
                isolation,
                "--require-broker-pipe",
                "--data-directory",
                "C:\\ExternalData",
                "--evidence-parent",
                "C:\\ExternalEvidence",
                "--frontend-port",
                "0",
            ];
            args.extend_from_slice(extra);
            args.into_iter().map(OsString::from).collect()
        };
        let mut valid = sandboxed_args("--require-native-sandbox", &["--profile", "native-chat"]);
        let parsed = LaunchConfig::parse(valid.clone())?;
        assert!(parsed.uses_broker_pipe_transport());

        // Duplicate flag is rejected as Arguments.
        let mut dup = valid.clone();
        dup.push("--require-broker-pipe".into());
        assert_eq!(LaunchConfig::parse(dup).err(), Some(LaunchError::Arguments));

        // Optional explicit --backend-port also succeeds with --require-broker-pipe.
        valid.extend(["--backend-port", "8081"].map(OsString::from));
        let with_port = LaunchConfig::parse(valid)?;
        assert!(with_port.uses_broker_pipe_transport());

        // Invalid combinations reject with Arguments before release gating.
        for bad in [
            sandboxed_args("--allow-unisolated-backend", &["--profile", "native-chat"]),
            sandboxed_args("--require-native-sandbox", &[]),
        ] {
            assert_eq!(LaunchConfig::parse(bad).err(), Some(LaunchError::Arguments));
        }

        // Omitting --backend-port without --require-broker-pipe still rejects.
        let missing_port = [
            "--launch-development",
            "--require-native-sandbox",
            "--profile",
            "native-chat",
            "--data-directory",
            "C:\\ExternalData",
            "--evidence-parent",
            "C:\\ExternalEvidence",
            "--frontend-port",
            "0",
        ]
        .into_iter()
        .map(OsString::from)
        .collect::<Vec<_>>();
        assert_eq!(
            LaunchConfig::parse(missing_port).err(),
            Some(LaunchError::Arguments)
        );
        Ok(())
    }

    #[test]
    fn native_arguments_with_vision_pass_base_memory_limit_without_double_counting_mmproj_reserve()
    -> Result<(), LaunchError> {
        use crate::inference::KvCache;
        use bonsai_cpu_policy::{
            MMPROJ_RESERVE_BYTES,
            context::{HOST_RESERVE_BYTES, STARTUP_RESERVE_BYTES, SwiftContextPlan},
        };

        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        let mut config = LaunchConfig::parse(args)?;
        let data = std::env::temp_dir().join("Bonsai-vision-memory-limit-routing");
        let key = data.join("backend.key");
        let mmproj =
            bonsai_cpu_policy::bonsai25_mmproj_artifact(&data).map_err(|_| LaunchError::Policy)?;
        let gib = 1024 * 1024 * 1024_u64;

        for policy in [
            KvCache::Rsq4,
            KvCache::Rsq4Kvf,
            KvCache::F16,
            KvCache::Rsq4K3v,
        ] {
            config.kv_cache = Some(policy);
            let profile = config.native_context_profile();
            for available in [17 * gib, 18 * gib, 20 * gib, 22 * gib, 24 * gib, 48 * gib] {
                let (vision_context, vision_admitted) =
                    SwiftContextPlan::for_profile_with_vision(available, profile, true)
                        .map_err(|_| LaunchError::Memory)?;
                assert!(vision_admitted, "expected vision admission at {available}");
                let base_context =
                    SwiftContextPlan::for_profile(available - MMPROJ_RESERVE_BYTES, profile)
                        .map_err(|_| LaunchError::Memory)?;
                assert_eq!(vision_context.context_tokens, base_context.context_tokens);

                let mut plan = super::LaunchPlan::for_bonsai25(
                    &data,
                    8081,
                    &key,
                    bonsai_cpu_policy::Bonsai25Variant::Pq2,
                )
                .map_err(|_| LaunchError::Policy)?;
                plan.apply_context_plan(vision_context);
                plan.enable_vision_projector(mmproj.clone())
                    .map_err(|_| LaunchError::Policy)?;

                // Windows Job ceiling retains the full vision reserve, while the child's
                // --memory-limit-bytes receives the base text memory limit so adding
                // 4 GiB + 768 MiB inside the child matches required_available_bytes.
                assert_eq!(plan.memory_limit_bytes, vision_context.memory_limit_bytes);
                assert_eq!(
                    plan.native_child_memory_limit_bytes(),
                    base_context.memory_limit_bytes
                );
                let child = config.native_arguments(&plan, Some(&key));
                let child_limit = child
                    .array_windows::<2>()
                    .find_map(|[flag, value]| {
                        (flag == "--memory-limit-bytes")
                            .then(|| value.to_str()?.parse::<u64>().ok())
                            .flatten()
                    })
                    .ok_or(LaunchError::Arguments)?;
                assert_eq!(
                    child_limit,
                    u64::try_from(base_context.memory_limit_bytes)
                        .map_err(|_| LaunchError::Memory)?
                );
                let child_required_available =
                    child_limit + HOST_RESERVE_BYTES + MMPROJ_RESERVE_BYTES;
                assert_eq!(child_required_available, plan.required_available_bytes);
                assert!(child_required_available + STARTUP_RESERVE_BYTES <= available);
            }
        }
        Ok(())
    }

    #[test]
    fn child_startup_stderr_classification_maps_value_free_stages_and_resets_worker_files()
    -> std::io::Result<()> {
        use super::{
            ChildStartupStage, StartupStage, parse_child_startup_failure,
            refine_backend_startup_error, reset_worker_attempt_files, write_startup_failure,
        };

        for (line, expected_stage, expected_error, expected_marker) in [
            (
                b"private-inference-startup-failed stage=memory errorKind=Other osCode=none\n"
                    .as_slice(),
                ChildStartupStage::Memory,
                LaunchError::Memory,
                "error=Memory",
            ),
            (
                b"private-inference-startup-failed stage=environment errorKind=PermissionDenied osCode=none\n".as_slice(),
                ChildStartupStage::Environment,
                LaunchError::Policy,
                "error=Backend",
            ),
            (
                b"private-inference-startup-failed stage=key errorKind=PermissionDenied osCode=5\n".as_slice(),
                ChildStartupStage::Key,
                LaunchError::Credentials,
                "error=Backend",
            ),
            (
                b"private-inference-startup-failed stage=listener errorKind=AddrInUse osCode=10048\n".as_slice(),
                ChildStartupStage::Listener,
                LaunchError::Port,
                "error=Backend",
            ),
            (
                b"private-inference-startup-failed stage=arguments errorKind=InvalidInput osCode=none\n".as_slice(),
                ChildStartupStage::Arguments,
                LaunchError::Backend,
                "error=Backend",
            ),
            (
                b"private-inference-startup-failed stage=model errorKind=InvalidData osCode=-1\n".as_slice(),
                ChildStartupStage::Model,
                LaunchError::Backend,
                "error=Backend",
            ),
        ] {
            let parsed = parse_child_startup_failure(line);
            assert_eq!(parsed, Some(expected_stage));
            assert_eq!(expected_stage.launch_error(), expected_error);
            let mut marker = Vec::new();
            write_startup_failure(
                &mut marker,
                StartupStage::AuthenticatedReadiness,
                expected_error,
                &Ok(Some(1)),
            )?;
            let marker = String::from_utf8(marker).map_err(std::io::Error::other)?;
            assert!(marker.contains(expected_marker), "{marker}");
        }

        for rejected in [
            b"".as_slice(),
            b"arbitrary stderr line\n".as_slice(),
            b"private-inference-startup-failed stage=memory\n".as_slice(),
            b"private-inference-startup-failed stage=memory errorKind=Other osCode=none extra\n"
                .as_slice(),
            b"private-inference-startup-failed stage=forged errorKind=Other osCode=none\n"
                .as_slice(),
            b"private-inference-startup-failed stage=memory errorKind=Other! osCode=none\n"
                .as_slice(),
            b"private-inference-startup-failed stage=memory errorKind=Other osCode=abc\n"
                .as_slice(),
        ] {
            assert_eq!(parse_child_startup_failure(rejected), None);
        }

        let temp = crate::test_util::TempDir::new("Bonsai-child-stderr-classify")?;
        let dir = temp.path();
        std::fs::create_dir_all(dir.join("worker/nested"))?;
        std::fs::write(dir.join("frontend.key"), b"retained-frontend-key")?;
        std::fs::write(dir.join("backend.key"), b"retained-backend-key")?;
        std::fs::write(dir.join("worker/nested/state.bin"), b"scratch")?;
        std::fs::write(dir.join("backend.stdout"), b"stdout")?;
        let stderr_path = dir.join("backend.stderr");
        std::fs::write(
            &stderr_path,
            b"private-inference-startup-failed stage=memory errorKind=Other osCode=none\r\n",
        )?;
        assert_eq!(
            refine_backend_startup_error(LaunchError::Backend, &stderr_path),
            (LaunchError::Memory, Some(ChildStartupStage::Memory))
        );
        assert_eq!(
            refine_backend_startup_error(LaunchError::Cancelled, &stderr_path),
            (LaunchError::Cancelled, None)
        );
        reset_worker_attempt_files(dir).map_err(|_| std::io::Error::other("reset failed"))?;
        assert!(!dir.join("worker").exists());
        assert!(!dir.join("backend.stdout").exists());
        assert!(!dir.join("backend.stderr").exists());
        assert!(dir.join("frontend.key").is_file());
        assert!(dir.join("backend.key").is_file());
        Ok(())
    }

    #[test]
    fn native_identity_failure_evidence_emits_closed_value_free_reasons() -> std::io::Result<()> {
        use super::{NativeIdentityError, write_native_identity_failure};

        let all = [
            (NativeIdentityError::Framing, "framing"),
            (NativeIdentityError::Schema, "schema"),
            (NativeIdentityError::Model, "model"),
            (NativeIdentityError::ContextTokens, "context-tokens"),
            (NativeIdentityError::RowWorkers, "row-workers"),
            (NativeIdentityError::PromptReuse, "prompt-reuse"),
            (NativeIdentityError::KvCacheGraph, "kv-cache-graph"),
            (NativeIdentityError::Placement, "placement"),
            (NativeIdentityError::StartupProjection, "startup-projection"),
            (NativeIdentityError::Adapter, "adapter"),
            (NativeIdentityError::Vision, "vision"),
        ];
        for (variant, expected_reason) in all {
            assert_eq!(variant.reason(), expected_reason);
            let mut buffer = Vec::new();
            write_native_identity_failure(&mut buffer, variant)?;
            assert_eq!(
                String::from_utf8(buffer).map_err(std::io::Error::other)?,
                format!("Native identity verification failed: reason={expected_reason}.\n")
            );
        }
        Ok(())
    }

    #[test]
    fn initial_guard_error_preserves_memory_and_sandbox_classifications() {
        use super::classify_initial_guard_error;

        assert_eq!(
            classify_initial_guard_error(LaunchError::Memory, None),
            LaunchError::Memory
        );
        assert_eq!(
            classify_initial_guard_error(LaunchError::Memory, Some(LaunchError::Sandbox)),
            LaunchError::Memory
        );
        assert_eq!(
            classify_initial_guard_error(LaunchError::Sandbox, None),
            LaunchError::Sandbox
        );
        assert_eq!(
            classify_initial_guard_error(LaunchError::Backend, Some(LaunchError::Sandbox)),
            LaunchError::Sandbox
        );
        assert_eq!(
            classify_initial_guard_error(LaunchError::Backend, None),
            LaunchError::Backend
        );
    }

    #[test]
    fn child_startup_stderr_classification_tolerates_invalid_utf8_and_long_preambles()
    -> std::io::Result<()> {
        use super::{ChildStartupStage, parse_child_startup_failure, refine_backend_startup_error};

        let mut payload = vec![0xFF_u8, 0xFE, b'\n'];
        payload.extend(std::iter::repeat_n(b'a', 12_000));
        payload.push(b'\n');
        payload.extend_from_slice(
            b"private-inference-startup-failed stage=memory errorKind=Other osCode=none\r\n",
        );
        assert_eq!(
            parse_child_startup_failure(&payload),
            Some(ChildStartupStage::Memory)
        );

        let dir = crate::test_util::TempDir::new("Bonsai-long-stderr-classify")?;
        let stderr_path = dir.path().join("backend.stderr");
        std::fs::write(&stderr_path, &payload)?;
        assert_eq!(
            refine_backend_startup_error(LaunchError::Backend, &stderr_path),
            (LaunchError::Memory, Some(ChildStartupStage::Memory))
        );
        Ok(())
    }

    #[test]
    fn occupied_frontend_port_is_rejected_as_service_error() -> std::io::Result<()> {
        use super::preflight_frontend_port;
        use std::net::{Ipv4Addr, TcpListener};

        assert_eq!(preflight_frontend_port(0), Ok(()));
        let occupied = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = occupied.local_addr()?.port();
        assert_eq!(preflight_frontend_port(port), Err(LaunchError::Service));
        drop(occupied);
        assert_eq!(preflight_frontend_port(port), Ok(()));
        Ok(())
    }

    #[test]
    fn cpu_prefill_tokens_require_native_chat_and_emit_paired_scratch_bytes()
    -> Result<(), LaunchError> {
        use bonsai_cpu_policy::context::{
            FIXED_RUNTIME_BYTES, SwiftContextPlan, SwiftContextProfile,
            swift_tiled_prefill_scratch_bytes,
        };

        let gib = 1024 * 1024 * 1024_u64;
        for (tokens, value) in [(8_u8, "8"), (16, "16"), (32, "32")] {
            let mut args = arguments();
            args.extend(
                ["--profile", "native-chat", "--cpu-prefill-tokens", value].map(OsString::from),
            );
            let config = LaunchConfig::parse(args.clone())?;
            assert_eq!(config.cpu_prefill_tokens, Some(tokens));
            let (plan, scratch) = SwiftContextPlan::for_profile_with_prefill(
                24 * gib,
                SwiftContextProfile::NativeRsq4Full,
                Some(usize::from(tokens)),
            )
            .map_err(|_| LaunchError::Memory)?;
            let scratch = scratch.ok_or(LaunchError::Memory)?;
            assert_eq!(
                u64::try_from(scratch).ok(),
                swift_tiled_prefill_scratch_bytes(
                    usize::from(tokens),
                    plan.context_tokens,
                    bonsai_cpu_policy::context::SwiftKvCacheFormat::Rsq4,
                )
            );
            assert!(
                u64::try_from(plan.memory_limit_bytes - scratch).ok() >= Some(FIXED_RUNTIME_BYTES)
            );
            let data = std::env::temp_dir().join("Bonsai-prefill-args");
            let key = data.join("backend.key");
            let mut launch_plan = super::LaunchPlan::for_bonsai25(
                &data,
                8081,
                &key,
                bonsai_cpu_policy::Bonsai25Variant::Pq2,
            )
            .map_err(|_| LaunchError::Policy)?;
            launch_plan.apply_context_plan(plan);
            launch_plan.cpu_prefill = Some((tokens, scratch));
            let child_args = config.native_arguments(&launch_plan, Some(&key));
            assert!(
                child_args
                    .array_windows::<2>()
                    .any(|pair| pair[0] == "--cpu-prefill-tokens" && pair[1] == value)
            );
            assert!(child_args.array_windows::<2>().any(|pair| {
                pair[0] == "--cpu-prefill-scratch-bytes" && pair[1] == scratch.to_string().as_str()
            }));
            args.extend(["--cpu-prefill-tokens", value].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(args).err(),
                Some(LaunchError::Arguments)
            );
        }
        for invalid in ["0", "4", "12", "eight"] {
            let mut args = arguments();
            args.extend(
                ["--profile", "native-chat", "--cpu-prefill-tokens", invalid].map(OsString::from),
            );
            assert_eq!(
                LaunchConfig::parse(args).err(),
                Some(LaunchError::Arguments)
            );
        }
        let mut admitted_64 = arguments();
        admitted_64
            .extend(["--profile", "native-chat", "--cpu-prefill-tokens", "64"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(admitted_64)?.cpu_prefill_tokens,
            Some(64)
        );
        let mut reference = arguments();
        reference.extend(["--cpu-prefill-tokens", "8"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(reference).err(),
            Some(LaunchError::Arguments)
        );
        Ok(())
    }

    #[test]
    fn native_arguments_emit_verified_sections_for_broker_pipe_and_omit_for_loopback()
    -> Result<(), LaunchError> {
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        let config = LaunchConfig::parse(args)?;
        let data = std::env::temp_dir().join("Bonsai-verified-sections-args");
        let key = data.join("backend.key");
        let mmproj =
            bonsai_cpu_policy::bonsai25_mmproj_artifact(&data).map_err(|_| LaunchError::Policy)?;

        for (with_mmproj, expected_count) in [(false, "1"), (true, "2")] {
            let mut plan = super::LaunchPlan::for_bonsai25(
                &data,
                8081,
                &key,
                bonsai_cpu_policy::Bonsai25Variant::Pq2,
            )
            .map_err(|_| LaunchError::Policy)?;
            if with_mmproj {
                plan.enable_vision_projector(mmproj.clone())
                    .map_err(|_| LaunchError::Policy)?;
            }

            let pipe_args = config.native_arguments(&plan, None);
            assert!(pipe_args.iter().any(|arg| arg == "--broker-pipe"));
            assert!(
                pipe_args
                    .array_windows::<2>()
                    .any(|pair| pair[0] == "--verified-sections" && pair[1] == expected_count)
            );
            assert!(!pipe_args.iter().any(|arg| arg == "--key-file"));

            let loopback_args = config.native_arguments(&plan, Some(&key));
            assert!(!loopback_args.iter().any(|arg| arg == "--broker-pipe"));
            assert!(!loopback_args.iter().any(|arg| arg == "--verified-sections"));
            assert!(loopback_args.iter().any(|arg| arg == "--key-file"));
        }
        Ok(())
    }

    #[test]
    fn hexagon_runtime_readonly_paths_selects_present_runtime_files_only() -> std::io::Result<()> {
        let root = crate::test_util::TempDir::new("Bonsai-hexagon-readonly-paths")?;
        assert!(super::hexagon_runtime_readonly_paths(root.path()).is_empty());

        let runtime_dir = root.path().join("hexagon").join("runtime");
        std::fs::create_dir_all(&runtime_dir)?;
        std::fs::write(runtime_dir.join("libggml-htp-v81.so"), b"so81")?;
        std::fs::write(runtime_dir.join("hexagon-runtime.receipt.json"), b"{}")?;
        std::fs::write(runtime_dir.join("unrelated.bin"), b"ignored")?;

        let selected = super::hexagon_runtime_readonly_paths(root.path());
        assert_eq!(
            selected,
            vec![
                runtime_dir.join("libggml-htp-v81.so"),
                runtime_dir.join("hexagon-runtime.receipt.json"),
            ]
        );
        Ok(())
    }

    #[test]
    fn calibrated_cow_default_admission_credits_mapped_weights_and_splits_child_limits()
    -> Result<(), LaunchError> {
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        let config = LaunchConfig::parse(args)?;
        let gib = 1024 * 1024 * 1024_u64;
        let calibrated = config.calibrated_context_plan(24 * gib, true)?;
        assert_eq!(calibrated.context_plan.context_tokens, 262_144);
        assert!(calibrated.vision_admitted);
        assert!(calibrated.context_plan.memory_limit_bytes < calibrated.working_set_limit_bytes);

        let data = std::env::temp_dir().join("Bonsai-calibrated-cow-args");
        let key = data.join("backend.key");
        let mmproj =
            bonsai_cpu_policy::bonsai25_mmproj_artifact(&data).map_err(|_| LaunchError::Policy)?;
        let mut plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        plan.apply_calibrated_context_plan(&calibrated);
        plan.enable_vision_projector(mmproj)
            .map_err(|_| LaunchError::Policy)?;

        let mmproj_reserve = usize::try_from(bonsai_cpu_policy::MMPROJ_RESERVE_BYTES)
            .map_err(|_| LaunchError::Memory)?;
        assert_eq!(
            plan.native_child_memory_limit_bytes() + mmproj_reserve,
            plan.working_set_limit_bytes
        );

        let child = config.native_arguments(&plan, None);
        assert!(
            child
                .array_windows::<2>()
                .any(|pair| pair[0] == "--admission-policy" && pair[1] == "calibrated-cow")
        );
        assert!(child.array_windows::<2>().any(|pair| {
            pair[0] == "--memory-limit-bytes"
                && pair[1] == plan.native_child_memory_limit_bytes().to_string().as_str()
        }));
        Ok(())
    }

    #[test]
    fn session_options_0_1_32_validate_reserves_vision_suppression_and_child_arguments()
    -> Result<(), LaunchError> {
        use crate::inference::{CpuFamily, CpuPrefillGdn, PromptReuseMode, SpeculationType};
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));

        let mut branch_args = native.clone();
        branch_args.extend(
            [
                "--prompt-reuse",
                "prompt-end-and-latest",
                "--prompt-reuse-checkpoints",
                "4",
                "--cpu-prefill-tokens",
                "16",
                "--kv-cache",
                "f16",
                "--cpu-prefill-gdn",
                "wy-f32",
                "--cpu-family",
                "x1",
            ]
            .map(OsString::from),
        );
        let branch = LaunchConfig::parse(branch_args)?;
        assert_eq!(branch.prompt_reuse, PromptReuseMode::PromptEndAndLatest);
        assert_eq!(branch.prompt_reuse_checkpoints, Some(4));
        assert_eq!(branch.cpu_prefill_tokens, Some(16));
        assert_eq!(branch.cpu_prefill_gdn, Some(CpuPrefillGdn::WyF32));
        assert_eq!(branch.cpu_family, Some(CpuFamily::X1));
        assert_eq!(branch.native_row_workers, 8);
        assert!(branch.runtime_supports_vision());

        let gib = 1024 * 1024 * 1024_u64;
        let calibrated_branch = branch.calibrated_context_plan(48 * gib, true)?;
        let mut branch_plan = super::LaunchPlan::for_bonsai25(
            &branch.data,
            8081,
            &branch.evidence_parent.join("backend.key"),
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        branch_plan.apply_calibrated_context_plan(&calibrated_branch);
        branch_plan.cpu_prefill = branch
            .cpu_prefill_tokens
            .zip(calibrated_branch.prefill_scratch_bytes);
        let branch_child = branch.native_arguments(&branch_plan, None);
        for [flag, value] in [
            ["--cpu-family", "x1"],
            ["--prompt-reuse", "prompt-end-and-latest"],
            ["--prompt-reuse-checkpoints", "4"],
            ["--cpu-prefill-gdn", "wy-f32"],
        ] {
            assert!(
                branch_child
                    .array_windows::<2>()
                    .any(|pair| pair[0] == flag && pair[1] == value),
                "missing [{flag}, {value}] in {branch_child:?}"
            );
        }

        let mut spec_args = native.clone();
        spec_args.extend(
            [
                "--cpu-prefill-tokens",
                "16",
                "--spec-type",
                "suffix",
                "--draft-max",
                "6",
                "--cpu-family",
                "x2",
                "--native-row-workers",
                "4",
            ]
            .map(OsString::from),
        );
        let spec = LaunchConfig::parse(spec_args)?;
        assert_eq!(spec.spec_type, Some(SpeculationType::Suffix));
        assert_eq!(spec.draft_max, Some(6));
        assert_eq!(spec.effective_speculation_tokens(), Some(6));
        assert_eq!(spec.native_row_workers, 4);
        assert!(
            !spec.runtime_supports_vision(),
            "suffix speculation must automatically suppress optional mmproj"
        );
        let calibrated_spec = spec.calibrated_context_plan(24 * gib, false)?;
        let mut spec_plan = super::LaunchPlan::for_bonsai25(
            &spec.data,
            8081,
            &spec.evidence_parent.join("backend.key"),
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        spec_plan.apply_calibrated_context_plan(&calibrated_spec);
        spec_plan.cpu_prefill = spec
            .cpu_prefill_tokens
            .zip(calibrated_spec.prefill_scratch_bytes);
        spec_plan.cpu_speculation = spec
            .effective_speculation_tokens()
            .zip(calibrated_spec.speculation_reserves)
            .map(|(tokens, (verify, checkpoint))| (tokens, verify, checkpoint));
        let spec_child = spec.native_arguments(&spec_plan, None);
        assert!(
            spec_child
                .array_windows::<2>()
                .any(|pair| pair[0] == "--spec-type" && pair[1] == "suffix")
        );
        assert!(
            spec_child
                .array_windows::<2>()
                .any(|pair| pair[0] == "--draft-max" && pair[1] == "6")
        );
        assert!(
            spec_child
                .iter()
                .all(|flag| flag != "--cpu-speculative-tokens")
        );
        assert!(
            spec_child
                .iter()
                .any(|flag| flag == "--cpu-verification-scratch-bytes")
        );
        assert!(
            spec_child
                .iter()
                .any(|flag| flag == "--cpu-speculative-checkpoint-bytes")
        );

        for invalid in [
            vec!["--prompt-reuse-checkpoints", "2"],
            vec![
                "--prompt-reuse",
                "disabled",
                "--prompt-reuse-checkpoints",
                "2",
            ],
            vec![
                "--prompt-reuse",
                "latest",
                "--prompt-reuse-checkpoints",
                "0",
            ],
            vec![
                "--prompt-reuse",
                "latest",
                "--prompt-reuse-checkpoints",
                "9",
            ],
            vec![
                "--prompt-reuse",
                "latest",
                "--prompt-reuse-checkpoints",
                "02",
            ],
            vec![
                "--prompt-reuse",
                "latest",
                "--prompt-reuse-checkpoint-bytes",
                "0",
            ],
            vec!["--cpu-prefill-gdn", "wy-f32"],
            vec!["--draft-max", "4"],
            vec!["--spec-type", "none", "--draft-max", "4"],
            vec!["--spec-type", "suffix"],
            vec![
                "--cpu-prefill-tokens",
                "16",
                "--kv-cache",
                "f16",
                "--cpu-prefill-gdn",
                "wy-f32",
                "--spec-type",
                "suffix",
            ],
            vec!["--cpu-family", "x3"],
        ] {
            let mut rejected = native.clone();
            rejected.extend(invalid.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }
        for admitted in [
            vec!["--cpu-prefill-tokens", "16", "--cpu-prefill-gdn", "wy-f32"],
            vec![
                "--cpu-prefill-tokens",
                "16",
                "--kv-cache",
                "rsq4",
                "--cpu-prefill-gdn",
                "wy-f32",
            ],
        ] {
            let mut parsed_args = native.clone();
            parsed_args.extend(admitted.into_iter().map(OsString::from));
            let parsed = LaunchConfig::parse(parsed_args)?;
            assert_eq!(parsed.cpu_prefill_gdn, Some(CpuPrefillGdn::WyF32));
        }
        let mut rsq4k3v_rejected = native.clone();
        rsq4k3v_rejected.extend(
            [
                "--cpu-prefill-tokens",
                "16",
                "--kv-cache",
                "rsq4k3v",
                "--cpu-prefill-gdn",
                "wy-f32",
            ]
            .into_iter()
            .map(OsString::from),
        );
        assert_eq!(
            LaunchConfig::parse(rsq4k3v_rejected).err(),
            Some(LaunchError::NativeRuntime)
        );
        Ok(())
    }

    #[test]
    fn hexagon_arena_cache_validates_paths_rejects_incompatible_options_and_emits_args()
    -> std::io::Result<()> {
        let temp = crate::test_util::TempDir::new("Bonsai-hexagon-arena-cache")?;
        let existing_dir = temp.path().join("arena-cache-existing");
        std::fs::create_dir(&existing_dir)?;
        let leaf_dir = temp.path().join("arena-cache-leaf");
        let existing_file = temp.path().join("not-a-directory");
        std::fs::write(&existing_file, b"file")?;

        let existing_str = existing_dir.to_string_lossy().into_owned();
        let leaf_str = leaf_dir.to_string_lossy().into_owned();
        let file_str = existing_file.to_string_lossy().into_owned();

        assert!(super::LAUNCH_USAGE.contains("--hexagon-arena-cache"));

        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));
        let default_cfg = LaunchConfig::parse(native.clone())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert_eq!(default_cfg.hexagon_arena_cache, None);

        // Promoted 0.1.34 admits `--hexagon-arena-cache` for unisolated native launches with valid dirs.
        for valid_dir in [&existing_str, &leaf_str] {
            let mut admitted = native.clone();
            admitted.extend(["--hexagon-arena-cache", valid_dir].map(OsString::from));
            let parsed = LaunchConfig::parse(admitted)
                .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
            assert_eq!(
                parsed.hexagon_arena_cache.as_deref(),
                Some(std::path::Path::new(valid_dir))
            );
        }

        // Incompatible option combinations reject with LaunchError::Arguments.
        for bad_args in [
            vec!["--hexagon-arena-cache"],
            vec![
                "--hexagon-arena-cache",
                &existing_str,
                "--hexagon-arena-cache",
                &leaf_str,
            ],
            vec!["--placement", "cpu", "--hexagon-arena-cache", &existing_str],
            vec![
                "--placement",
                "vulkan",
                "--hexagon-arena-cache",
                &existing_str,
            ],
        ] {
            let mut rejected = native.clone();
            rejected.extend(bad_args.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }

        // Default reference-cpu profile rejects `--hexagon-arena-cache`.
        let mut ref_rejected = arguments();
        ref_rejected.extend(["--hexagon-arena-cache", &existing_str].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(ref_rejected).err(),
            Some(LaunchError::Arguments)
        );

        // Sandbox containment rejects `--hexagon-arena-cache` at parse time and specification time.
        let mut sandboxed = native.clone();
        sandboxed[1] = "--require-native-sandbox".into();
        let mut sandbox_cfg = LaunchConfig::parse(sandboxed.clone())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        sandboxed.extend(["--hexagon-arena-cache", &existing_str].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(sandboxed).err(),
            Some(LaunchError::Arguments)
        );

        // Invalid path spellings and non-directory files reject with LaunchError::Path.
        let nul_path = format!("{}\\bad\0leaf", temp.path().display());
        let repo_inside = std::env::current_dir()?;
        let repo_inside_str = repo_inside.to_string_lossy().into_owned();
        for invalid_path in [
            "",
            "relative-cache",
            "C:\\",
            "\\\\server\\share\\cache",
            "C:\\Users\\%USERNAME%\\arena-cache",
            &nul_path,
            &file_str,
            &repo_inside_str,
        ] {
            let mut rejected = native.clone();
            rejected.extend(["--hexagon-arena-cache", invalid_path].map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Path),
                "expected Path error for {invalid_path:?}"
            );
        }

        // When symlink creation is permitted on the host, verify symlinked cache dir is rejected.
        let symlink_path = temp.path().join("arena-cache-symlink");
        if std::os::windows::fs::symlink_dir(&existing_dir, &symlink_path).is_ok() {
            let symlink_str = symlink_path.to_string_lossy().into_owned();
            let mut rejected = native.clone();
            rejected.extend(["--hexagon-arena-cache", &symlink_str].map(OsString::from));
            assert_eq!(LaunchConfig::parse(rejected).err(), Some(LaunchError::Path));
        }

        // Verify unisolated argument emission, validate_paths, and specification behavior.
        let mut unisolated_cfg = LaunchConfig::parse(native)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        unisolated_cfg.data = temp.path().to_path_buf();
        unisolated_cfg.evidence_parent = temp.path().to_path_buf();
        unisolated_cfg.hexagon_arena_cache = Some(existing_dir.clone());
        unisolated_cfg
            .validate_paths()
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;

        let creds = super::PrivateCredentials::create(temp.path())?;
        let plan = bonsai25_pq2_plan_for(temp.path(), creds.backend_path())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        let child_args = unisolated_cfg.native_arguments(&plan, None);
        assert!(has_flag_pair(
            &child_args,
            "--hexagon-arena-cache",
            existing_dir.as_os_str()
        ));
        let spec = unisolated_cfg
            .specification(
                plan,
                &creds,
                Some(std::path::Path::new("C:\\ExternalData\\prism.exe")),
                true,
            )
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert!(has_flag_pair(
            &spec.arguments,
            "--hexagon-arena-cache",
            existing_dir.as_os_str()
        ));

        // Even if mutated directly on a sandboxed config, specification must deny it.
        sandbox_cfg.hexagon_arena_cache = Some(existing_dir);
        let sandbox_plan = bonsai25_pq2_plan_for(temp.path(), creds.backend_path())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert_eq!(
            sandbox_cfg
                .specification(
                    sandbox_plan,
                    &creds,
                    Some(std::path::Path::new("C:\\ExternalData\\prism.exe")),
                    true,
                )
                .err(),
            Some(LaunchError::Sandbox)
        );
        Ok(())
    }

    #[test]
    fn nariq_options_validate_conflicts_and_release_gate() {
        assert!(super::LAUNCH_USAGE.contains("--nariq"));
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));

        for bad_extra in [
            vec!["--nariq", "invalid"],
            vec!["--nariq", "2.5bpw", "--nariq", "3.0bpw"],
            vec!["--use-repacked-ptq1", "--nariq", "2.5bpw"],
            vec!["--use-original-pq2", "--nariq", "2.5bpw"],
            vec!["--use-abliterate-lora", "--nariq", "2.5bpw"],
            vec!["--placement", "vulkan", "--nariq", "2.5bpw"],
            vec!["--placement", "composite", "--nariq", "2.5bpw"],
        ] {
            let mut rejected = native.clone();
            rejected.extend(bad_extra.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }

        let mut promoted = native;
        promoted.extend(["--nariq", "2.5bpw"].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(promoted).map(|cfg| cfg.weight_representation),
            Ok(super::WeightRepresentation::NariQ(
                bonsai_cpu_policy::NariqVariant::Bpw2_5
            ))
        );
    }

    #[test]
    fn bonsai25_options_validate_conflicts_release_gate_and_stacking() -> std::io::Result<()> {
        assert!(super::LAUNCH_USAGE.contains("--bonsai-2-5"));
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));

        for bad_extra in [
            vec!["--bonsai-2-5", "invalid"],
            vec!["--bonsai-2-5", "pq2", "--bonsai-2-5", "ptq1"],
            vec!["--use-repacked-ptq1", "--bonsai-2-5", "pq2"],
            vec!["--use-original-pq2", "--bonsai-2-5", "ptq1"],
            vec!["--nariq", "2.5bpw", "--bonsai-2-5", "pq2"],
        ] {
            let mut rejected = native.clone();
            rejected.extend(bad_extra.into_iter().map(OsString::from));
            assert_eq!(
                LaunchConfig::parse(rejected).err(),
                Some(LaunchError::Arguments)
            );
        }

        // Promoted v0.1.35 release pin admits `--bonsai-2-5` with placements and DaisyRose parsing.
        for (extra, expected_variant, expected_placement) in [
            (
                vec!["--bonsai-2-5", "pq2"],
                bonsai_cpu_policy::Bonsai25Variant::Pq2,
                crate::inference::Placement::Auto,
            ),
            (
                vec!["--bonsai-2-5", "ptq1"],
                bonsai_cpu_policy::Bonsai25Variant::Ptq1,
                crate::inference::Placement::Auto,
            ),
            (
                vec!["--bonsai-2-5", "ptq1", "--placement", "composite"],
                bonsai_cpu_policy::Bonsai25Variant::Ptq1,
                crate::inference::Placement::Composite,
            ),
        ] {
            let mut promoted = native.clone();
            promoted.extend(extra.into_iter().map(OsString::from));
            let parsed = LaunchConfig::parse(promoted)
                .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
            assert_eq!(
                parsed.weight_representation,
                super::WeightRepresentation::Bonsai25(expected_variant)
            );
            assert_eq!(parsed.placement, expected_placement);
        }

        let temp = crate::test_util::TempDir::new("Bonsai-bonsai25-launcher")?;
        for variant in [
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
            bonsai_cpu_policy::Bonsai25Variant::Ptq1,
        ] {
            let mut cfg = LaunchConfig::parse(native.clone())
                .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
            cfg.data = temp.path().to_path_buf();
            cfg.evidence_parent = temp.path().to_path_buf();
            cfg.kv_cache = Some(crate::inference::KvCache::Rsq4);
            cfg.weight_representation = super::WeightRepresentation::Bonsai25(variant);
            assert!(cfg.runtime_supports_vision());

            // Foreign-base DaisyRose locks (such as legacy Swift PQ2) never auto-attach onto Bonsai 2.5.
            let foreign_promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
                path: temp.path().join("pq2-promoted.gguf"),
                bytes: 1024,
                sha256: "a".repeat(64),
                base_model_sha256: "5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5".into(),
                envelope: "npu-friendly".into(),
                dtype: "f16".into(),
                max_rank: 16,
                target_count: 1,
                repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
                revision: "0123456789abcdef0123456789abcdef01234567".into(),
                release: None,
                filename: "pq2-promoted.gguf".into(),
                url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/pq2-promoted.gguf".into(),
                default_enabled: true,
                default_scale_tenths: Some(10),
            };
            assert_eq!(
                cfg.resolve_daisyrose_selection_with(Some(foreign_promoted.clone())),
                None
            );
            let mut b25_pq2_promoted = foreign_promoted;
            b25_pq2_promoted.base_model_sha256 =
                bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256().into();
            let resolved_b25 = cfg.resolve_daisyrose_selection_with(Some(b25_pq2_promoted));
            assert_eq!(
                resolved_b25.is_some(),
                variant == bonsai_cpu_policy::Bonsai25Variant::Pq2
            );

            let creds = super::PrivateCredentials::create(temp.path())?;
            let plan = cfg
                .build_launch_plan(cfg.backend_port, creds.backend_path())
                .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
            assert!(plan.model_path.ends_with(variant.filename()));
            let args = cfg.native_arguments(&plan, None);
            assert!(has_flag_pair(
                &args,
                "--bonsai-2-5",
                std::ffi::OsStr::new(variant.as_str())
            ));
        }
        Ok(())
    }

    #[test]
    fn nariq_configuration_plans_args_memory_and_disables_vision() -> std::io::Result<()> {
        let temp = crate::test_util::TempDir::new("Bonsai-nariq-launcher")?;
        let mut native = arguments();
        native.extend(["--profile", "native-chat"].map(OsString::from));
        let mut cfg = LaunchConfig::parse(native)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        cfg.data = temp.path().to_path_buf();
        cfg.evidence_parent = temp.path().to_path_buf();
        cfg.kv_cache = Some(crate::inference::KvCache::Rsq4);
        cfg.weight_representation =
            super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);

        assert!(!cfg.runtime_supports_vision());
        let creds = super::PrivateCredentials::create(temp.path())?;
        let plan = cfg
            .build_launch_plan(cfg.backend_port, creds.backend_path())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert!(plan.model_path.ends_with("Qwen3.8-27B-NariQ-2.5bpw.gguf"));
        let args = cfg.native_arguments(&plan, None);
        assert!(has_flag_pair(
            &args,
            "--nariq",
            std::ffi::OsStr::new("2.5bpw")
        ));
        assert!(!args.iter().any(|arg| arg == "--use-repacked-ptq1"));

        let calibrated = cfg
            .calibrated_context_plan(32 * 1024 * 1024 * 1024, false)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        let fixed_runtime = bonsai_cpu_policy::context::SwiftWeightPacking::from_nariq(
            bonsai_cpu_policy::NariqVariant::Bpw2_5,
        )
        .calibrated_fixed_runtime_bytes();
        let fixed_runtime_usize = usize::try_from(fixed_runtime)
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        let nariq_weight_bytes =
            usize::try_from(bonsai_cpu_policy::NariqVariant::Bpw2_5.weight_bytes())
                .map_err(|error| std::io::Error::other(error.to_string()))?;
        assert!(calibrated.working_set_limit_bytes > fixed_runtime_usize);
        assert_eq!(
            calibrated.working_set_limit_bytes - calibrated.context_plan.memory_limit_bytes,
            nariq_weight_bytes
        );
        Ok(())
    }

    #[test]
    fn daisyrose_stacks_with_nariq_cow_reserve_and_ignores_pq2_pinned_lock() -> std::io::Result<()>
    {
        let temp = crate::test_util::TempDir::new("Bonsai-nariq-daisyrose")?;
        let gguf_path = temp.path().join("nariq-daisy.gguf");
        let sha256 = build_test_daisyrose_gguf(&gguf_path, 8)?;
        let bytes = std::fs::metadata(&gguf_path)?.len();

        let mut args = arguments();
        args.extend(
            [
                "--profile",
                "native-chat",
                "--daisyrose-lora",
                gguf_path
                    .to_str()
                    .ok_or_else(|| std::io::Error::other("utf8 path"))?,
            ]
            .map(OsString::from),
        );
        let mut cfg =
            LaunchConfig::parse(args).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        cfg.data = temp.path().to_path_buf();
        cfg.evidence_parent = temp.path().to_path_buf();
        cfg.kv_cache = Some(crate::inference::KvCache::Rsq4);
        cfg.weight_representation =
            super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);

        // Even if a future PQ2 DaisyRose lock is promoted, NariQ must never auto-attach it.
        let pq2_promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
            path: temp.path().join("pq2-promoted.gguf"),
            bytes: 1024,
            sha256: "a".repeat(64),
            base_model_sha256: "b".repeat(64),
            envelope: "npu-friendly".into(),
            dtype: "f16".into(),
            max_rank: 16,
            target_count: 1,
            repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            release: None,
            filename: "pq2-promoted.gguf".into(),
            url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/pq2-promoted.gguf".into(),
            default_enabled: true,
            default_scale_tenths: Some(10),
        };
        let mut implicit_nariq = LaunchConfig::parse(
            [arguments(), vec!["--profile".into(), "native-chat".into()]].concat(),
        )
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        implicit_nariq.weight_representation =
            super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);
        assert_eq!(
            implicit_nariq.resolve_daisyrose_selection_with(Some(pq2_promoted.clone())),
            None
        );

        let selection = cfg.resolve_daisyrose_selection_with(Some(pq2_promoted));
        assert_eq!(
            selection,
            Some(super::DaisyRoseSelection::Explicit(gguf_path.clone()))
        );
        let verified = selection
            .as_ref()
            .map(LaunchConfig::verify_daisyrose_selection)
            .transpose()
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?
            .flatten()
            .ok_or_else(|| std::io::Error::other("missing verified daisyrose"))?;
        assert!(!verified.sheddable);
        assert_eq!(verified.default_scale_tenths, 0);
        let reserve = verified.reserve_bytes();
        assert_eq!(
            reserve,
            bytes + bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES
        );

        fn find_min_budget(max_probe: u64, probe: impl Fn(u64) -> bool) -> u64 {
            let mut lo = 1_u64;
            let mut hi = max_probe;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if probe(mid) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            lo
        }

        let min_nariq_budget = find_min_budget(64 * 1024 * 1024 * 1024_u64, |bytes| {
            cfg.calibrated_context_plan_with_daisyrose(bytes, false, 0)
                .is_ok()
        });
        let boundary = min_nariq_budget.saturating_add(reserve);
        let (stacked, admitted) = cfg
            .resolve_calibrated_daisyrose_admission(boundary, false, reserve, verified.sheddable)
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        assert!(admitted);
        // Explicit DaisyRose on NariQ is non-sheddable: 1 byte short rejects rather than dropping.
        assert_eq!(
            cfg.resolve_calibrated_daisyrose_admission(
                boundary - 1,
                false,
                reserve,
                verified.sheddable,
            )
            .err(),
            Some(LaunchError::Memory)
        );

        let creds = super::PrivateCredentials::create(temp.path())?;
        let mut plan = cfg
            .build_launch_plan(cfg.backend_port, creds.backend_path())
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        assert!(plan.mmproj.is_none());
        plan.apply_calibrated_context_plan(&stacked);
        plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
            path: verified.guard.path().to_path_buf(),
            bytes,
            sha256: sha256.clone(),
            max_rank: verified.guard.max_rank(),
        })
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;

        let reserve_usize = usize::try_from(reserve).map_err(std::io::Error::other)?;
        assert_eq!(
            plan.native_child_memory_limit_bytes() + reserve_usize,
            plan.working_set_limit_bytes
        );

        let child_args = cfg.native_arguments(&plan, None);
        assert!(has_flag_pair(
            &child_args,
            "--nariq",
            std::ffi::OsStr::new("2.5bpw")
        ));
        assert!(has_flag_pair(
            &child_args,
            "--daisyrose-lora",
            gguf_path.as_os_str()
        ));
        assert!(has_flag_pair(
            &child_args,
            "--daisyrose-lora-sha256",
            std::ffi::OsStr::new(&sha256),
        ));
        assert!(!child_args.iter().any(|arg| arg == "--abliterate-lora"));
        Ok(())
    }

    #[test]
    fn daisyrose_stacks_with_vulkan_and_with_composite_suffix_speculation() -> std::io::Result<()> {
        let temp = crate::test_util::TempDir::new("Bonsai-suffix-placement-daisy")?;
        let gguf_path = temp.path().join("daisy-stack.gguf");
        let sha256 = build_test_daisyrose_gguf(&gguf_path, 16)?;
        let bytes = std::fs::metadata(&gguf_path)?.len();
        let verified = LaunchConfig::verify_daisyrose_selection(
            &super::DaisyRoseSelection::Explicit(gguf_path.clone()),
        )
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?
        .ok_or_else(|| std::io::Error::other("missing verified daisyrose"))?;
        let reserve = verified.reserve_bytes();

        let htp_dir = temp.path().join("hexagon").join("runtime");
        std::fs::create_dir_all(&htp_dir)?;
        let htp_so = htp_dir.join("libggml-htp-v81.so");
        std::fs::write(&htp_so, b"htp-v81")?;
        let creds = super::PrivateCredentials::create(temp.path())?;
        let artifacts = super::VerifiedArtifacts::synthetic_for_test();
        let exe = temp.path().join("prism-inference.exe");

        for (placement, expects_hexagon) in [("vulkan", false), ("composite", true)] {
            let mut args = arguments();
            args.extend(
                [
                    "--profile",
                    "native-chat",
                    "--placement",
                    placement,
                    "--daisyrose-lora",
                    gguf_path
                        .to_str()
                        .ok_or_else(|| std::io::Error::other("utf8 path"))?,
                ]
                .map(OsString::from),
            );
            if expects_hexagon {
                args.extend(
                    [
                        "--cpu-prefill-tokens",
                        "16",
                        "--spec-type",
                        "suffix",
                        "--draft-max",
                        "6",
                    ]
                    .map(OsString::from),
                );
            }
            let mut cfg =
                LaunchConfig::parse(args).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            cfg.data = temp.path().to_path_buf();
            cfg.evidence_parent = temp.path().to_path_buf();
            assert!(!cfg.runtime_supports_vision());

            let (calibrated, admitted) = cfg
                .resolve_calibrated_daisyrose_admission(
                    24 * 1024 * 1024 * 1024_u64,
                    false,
                    reserve,
                    false,
                )
                .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            assert!(admitted);

            let mut plan = cfg
                .build_launch_plan(cfg.backend_port, creds.backend_path())
                .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            plan.apply_calibrated_context_plan(&calibrated);
            plan.cpu_prefill = cfg.cpu_prefill_tokens.zip(calibrated.prefill_scratch_bytes);
            plan.cpu_speculation = cfg
                .effective_speculation_tokens()
                .zip(calibrated.speculation_reserves)
                .map(|(tokens, (verify, checkpoint))| (tokens, verify, checkpoint));
            plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
                path: verified.guard.path().to_path_buf(),
                bytes,
                sha256: sha256.clone(),
                max_rank: verified.guard.max_rank(),
            })
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;

            let reserve_usize = usize::try_from(reserve).map_err(std::io::Error::other)?;
            assert_eq!(
                plan.native_child_memory_limit_bytes() + reserve_usize,
                plan.working_set_limit_bytes
            );

            let child_args = cfg.native_arguments(&plan, None);
            assert_eq!(
                has_flag_pair(&child_args, "--spec-type", std::ffi::OsStr::new("suffix")),
                expects_hexagon
            );
            assert_eq!(
                has_flag_pair(&child_args, "--draft-max", std::ffi::OsStr::new("6")),
                expects_hexagon
            );
            assert!(has_flag_pair(
                &child_args,
                "--placement",
                std::ffi::OsStr::new(placement),
            ));
            assert!(has_flag_pair(
                &child_args,
                "--daisyrose-lora",
                gguf_path.as_os_str(),
            ));

            let readonly = cfg.sandbox_readonly_paths(
                &exe,
                &artifacts,
                Some(&verified.guard),
                None,
                None,
                &creds,
                true,
            );
            assert!(readonly.contains(&gguf_path));
            assert_eq!(readonly.contains(&htp_so), expects_hexagon);
        }
        Ok(())
    }

    #[test]
    fn readiness_probe_coalesces_request_head_into_single_write() -> std::io::Result<()> {
        use std::{
            pin::Pin,
            task::{Context, Poll},
        };
        use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

        struct ProbeStream {
            written: Vec<u8>,
            write_calls: usize,
            flush_calls: usize,
            response: std::io::Cursor<Vec<u8>>,
        }

        impl AsyncRead for ProbeStream {
            fn poll_read(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
                buf: &mut ReadBuf<'_>,
            ) -> Poll<std::io::Result<()>> {
                let n = std::io::Read::read(&mut self.response, buf.initialize_unfilled())?;
                buf.advance(n);
                Poll::Ready(Ok(()))
            }
        }

        impl AsyncWrite for ProbeStream {
            fn poll_write(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                self.write_calls += 1;
                self.written.extend_from_slice(buf);
                Poll::Ready(Ok(buf.len()))
            }

            fn poll_flush(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                self.flush_calls += 1;
                Poll::Ready(Ok(()))
            }

            fn poll_shutdown(
                self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Ready(Ok(()))
            }
        }

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            for key in [None, Some("0123456789abcdef")] {
                let mut stream = ProbeStream {
                    written: Vec::new(),
                    write_calls: 0,
                    flush_calls: 0,
                    response: std::io::Cursor::new(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\"}"
                            .to_vec(),
                    ),
                };
                let reply = super::exchange_http(&mut stream, 8192, "/health", key).await?;
                assert!(reply.ends_with(b"{\"status\":\"ok\"}"));
                assert_eq!(stream.write_calls, 1);
                assert_eq!(stream.flush_calls, 1);
                let expected = match key {
                    Some(secret) => format!(
                        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8192\r\nAuthorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
                    ),
                    None => {
                        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8192\r\nConnection: close\r\n\r\n"
                            .to_owned()
                    }
                };
                assert_eq!(stream.written, expected.as_bytes());
            }
            Ok(())
        })
    }

    #[test]
    fn join_guard_handle_handles_none_spawn_error_panic_and_value() {
        assert!(matches!(
            LaunchConfig::join_guard_handle::<u32>(None, LaunchError::NativeRuntime),
            Ok(None)
        ));
        assert!(matches!(
            LaunchConfig::join_guard_handle::<u32>(
                Some(Err(LaunchError::Adapter)),
                LaunchError::NativeRuntime,
            ),
            Err(LaunchError::Adapter)
        ));
        std::thread::scope(|scope| {
            let panicked = std::thread::Builder::new()
                .spawn_scoped(scope, || -> Result<Option<u32>, LaunchError> {
                    std::panic::resume_unwind(Box::new("guard panic"))
                })
                .map_err(|_| LaunchError::Artifacts);
            assert!(matches!(
                LaunchConfig::join_guard_handle(Some(panicked), LaunchError::Artifacts),
                Err(LaunchError::Artifacts)
            ));

            let ok_handle = std::thread::Builder::new()
                .spawn_scoped(scope, || Ok(Some(42_u32)))
                .map_err(|_| LaunchError::Adapter);
            assert!(matches!(
                LaunchConfig::join_guard_handle(Some(ok_handle), LaunchError::Adapter),
                Ok(Some(42))
            ));
        });
    }

    #[test]
    fn remove_worker_directory_removes_nested_dirs_and_rejects_excess_depth() -> std::io::Result<()>
    {
        let root = std::env::temp_dir().join(format!(
            "BonsaiWorkerCleanup-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(std::io::Error::other)?
                .as_nanos()
        ));
        std::fs::create_dir(&root)?;
        let worker = root.join("worker");
        let nested = worker.join("a").join("b").join("c");
        std::fs::create_dir_all(&nested)?;
        std::fs::write(nested.join("temp.bin"), b"data")?;
        super::remove_worker_directory(&worker)
            .map_err(|_| std::io::Error::other("cleanup failed"))?;
        assert!(!worker.exists());

        let mut deep = worker.clone();
        for idx in 0..=super::MAX_WORKER_CLEANUP_DEPTH {
            deep = deep.join(format!("d{idx}"));
        }
        std::fs::create_dir_all(&deep)?;
        assert_eq!(
            super::remove_worker_directory(&worker),
            Err(LaunchError::Path)
        );

        std::fs::remove_dir_all(&root)
    }

    #[test]
    fn scrub_bytes_zeroes_secret_on_drop() {
        let secret = b"Authorization: Bearer 0123456789abcdef\r\n".to_vec();
        let mut guard = super::ScrubBytes(secret);
        guard.0[0] = b'A';
        drop(guard);
        let mut buf = b"secret-key-bytes".to_vec();
        crate::scrub_bytes(&mut buf);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn failed_frontend_setup_stops_process_before_pipe_teardown() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct RecordDrop(Rc<RefCell<Vec<&'static str>>>);
        impl Drop for RecordDrop {
            fn drop(&mut self) {
                self.0.borrow_mut().push("drop-pipe");
            }
        }

        let events = Rc::new(RefCell::new(Vec::new()));
        let err = super::finish_frontend_setup(
            Err::<(), _>(LaunchError::Service),
            || {
                events.borrow_mut().push("stop");
                Ok(())
            },
            Some(RecordDrop(Rc::clone(&events))),
        )
        .err();
        assert_eq!(err, Some(LaunchError::Service));
        assert_eq!(*events.borrow(), vec!["stop", "drop-pipe"]);

        events.borrow_mut().clear();
        let stop_err = super::finish_frontend_setup(
            Err::<(), _>(LaunchError::Service),
            || {
                events.borrow_mut().push("stop");
                Err(std::io::Error::other("stop failed"))
            },
            Some(RecordDrop(Rc::clone(&events))),
        )
        .err();
        assert_eq!(stop_err, Some(LaunchError::Stop));
        assert_eq!(*events.borrow(), vec!["stop", "drop-pipe"]);

        events.borrow_mut().clear();
        let success = super::finish_frontend_setup(
            Ok(42),
            || {
                events.borrow_mut().push("stop");
                Ok(())
            },
            Some(RecordDrop(Rc::clone(&events))),
        );
        assert_eq!(success, Ok(42));
        assert_eq!(*events.borrow(), vec!["drop-pipe"]);
    }

    #[test]
    fn reserve_frontend_port_holds_port_exclusively_and_allows_ephemeral_zero()
    -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            assert!(super::reserve_frontend_port(0).is_ok_and(|sock| sock.is_none()));
            let probe = crate::service::bound_loopback_socket(0)?;
            let free_port = probe.local_addr()?.port();
            drop(probe);

            let reserved = super::reserve_frontend_port(free_port)
                .map_err(|_| std::io::Error::other("reserve failed"))?
                .ok_or_else(|| std::io::Error::other("expected reserved socket"))?;
            assert_eq!(reserved.local_addr()?.port(), free_port);
            assert_eq!(
                super::reserve_frontend_port(free_port).err(),
                Some(LaunchError::Service)
            );
            drop(reserved);

            let reacquired = super::reserve_frontend_port(free_port)
                .map_err(|_| std::io::Error::other("re-reserve failed"))?;
            assert!(reacquired.is_some());
            Ok(())
        })
    }

    #[test]
    fn retry_transient_remove_retries_transient_codes_and_accepts_not_found() -> std::io::Result<()>
    {
        for code in [5_i32, 32, 33, 145] {
            let mut attempts = 0_usize;
            super::retry_transient_remove(|| {
                attempts += 1;
                if attempts < 3 {
                    Err(std::io::Error::from_raw_os_error(code))
                } else {
                    Ok(())
                }
            })?;
            assert_eq!(attempts, 3);
        }

        let mut not_found_attempts = 0_usize;
        super::retry_transient_remove(|| {
            not_found_attempts += 1;
            Err(std::io::Error::from(std::io::ErrorKind::NotFound))
        })?;
        assert_eq!(not_found_attempts, 1);

        let mut permanent_attempts = 0_usize;
        let err = super::retry_transient_remove(|| {
            permanent_attempts += 1;
            Err(std::io::Error::from(std::io::ErrorKind::InvalidInput))
        })
        .err()
        .ok_or_else(|| std::io::Error::other("expected permanent failure"))?;
        assert_eq!(permanent_attempts, 1);
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        Ok(())
    }

    #[test]
    fn remove_worker_directory_rejects_directory_junction_without_deleting_target()
    -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "BonsaiWorkerJunction-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(std::io::Error::other)?
                .as_nanos()
        ));
        let worker = root.join("worker");
        let target = root.join("outside-target");
        let sentinel = target.join("sentinel.txt");
        std::fs::create_dir_all(&worker)?;
        std::fs::create_dir_all(&target)?;
        std::fs::write(&sentinel, b"must-survive")?;

        let junction = worker.join("redirect");
        let output = std::process::Command::new("cmd")
            .args([
                "/c",
                "mklink",
                "/J",
                &junction.to_string_lossy(),
                &target.to_string_lossy(),
            ])
            .output()?;
        assert!(output.status.success(), "mklink /J failed");

        let remove_res = super::remove_worker_directory(&worker);
        assert_eq!(remove_res, Err(LaunchError::Path));
        assert!(sentinel.is_file(), "junction target file must survive");

        let _ = std::fs::remove_dir(&junction);
        std::fs::remove_dir_all(&root)
    }

    #[test]
    fn exchange_http_cancellation_drops_scrubbed_request_cleanly() -> std::io::Result<()> {
        use std::pin::Pin;
        use std::task::{Context, Poll, Waker};

        struct PendingWriteStream;
        impl tokio::io::AsyncRead for PendingWriteStream {
            fn poll_read(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                _buf: &mut tokio::io::ReadBuf<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Pending
            }
        }
        impl tokio::io::AsyncWrite for PendingWriteStream {
            fn poll_write(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                _buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                Poll::Pending
            }
            fn poll_flush(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Pending
            }
            fn poll_shutdown(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Pending
            }
        }

        super::LAST_SCRUB_ALL_ZERO.with(|cell| cell.set(None));
        let mut fut = Box::pin(super::exchange_http(
            PendingWriteStream,
            8080,
            "/health",
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(super::LAST_SCRUB_ALL_ZERO.with(|cell| cell.get()), None);
        drop(fut);
        assert_eq!(
            super::LAST_SCRUB_ALL_ZERO.with(|cell| cell.get()),
            Some(true)
        );
        Ok(())
    }

    #[test]
    fn residual_projection_flags_v0141_guard_and_native_child_arguments() -> Result<(), LaunchError>
    {
        let data = std::env::temp_dir().join("Bonsai-residual-args");
        let key = data.join("backend.key");
        let dir_path = std::env::temp_dir().join("refusal_dir_fp32.bin");
        let dir_sha = "06ab5afef2529d9302748507c85913d55dff53b7b739ccc98d8db7716ebd36b2";
        let dir_flag = dir_path.to_string_lossy().into_owned();

        let mut cfg =
            LaunchConfig::parse(args_with(&["--profile", "native-chat", "--native-engine"]))?;
        // v0.1.41 rejects explicit residual direction. v0.1.42 admits it.
        cfg.residual_direction = Some(dir_path.clone());
        assert_eq!(
            cfg.validate_selection_with(false),
            Err(LaunchError::NativeRuntime)
        );
        cfg.validate_selection_with(true)?;
        cfg.residual_direction = None;

        let conflict = args_with(&[
            "--profile",
            "native-chat",
            "--native-engine",
            "--residual-direction",
            &dir_flag,
            "--no-residual-direction",
        ]);
        assert_eq!(
            LaunchConfig::parse(conflict).err(),
            Some(LaunchError::Arguments)
        );

        let no_rp = LaunchConfig::parse(args_with(&[
            "--profile",
            "native-chat",
            "--native-engine",
            "--no-residual-direction",
        ]))?;
        assert!(no_rp.no_residual_direction);
        no_rp.validate_selection_with(false)?;

        let artifact = bonsai_cpu_policy::pinned_residual_projection_artifact(&data)
            .map_err(|_| LaunchError::Policy)?;
        // v0.1.41 auto-selection omits residual direction completely.
        assert_eq!(
            cfg.resolve_residual_projection_selection_with(Some(artifact.clone()), false),
            None
        );
        // v0.1.42+ auto-selection attaches pinned artifact cleanly with NariQ opt-in false.
        let selected_b25 =
            cfg.resolve_residual_projection_selection_with(Some(artifact.clone()), true);
        assert!(matches!(
            selected_b25,
            Some(super::ResidualProjectionSelection::Pinned {
                default_enabled: false,
                explicitly_passed: false,
                ..
            })
        ));
        cfg.weight_representation =
            super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);
        let selected_nariq = cfg.resolve_residual_projection_selection_with(Some(artifact), true);
        assert!(matches!(
            selected_nariq,
            Some(super::ResidualProjectionSelection::Pinned {
                default_enabled: false,
                explicitly_passed: false,
                ..
            })
        ));
        assert_eq!(
            no_rp.resolve_residual_projection_selection_with(None, true),
            None
        );

        let mut plan = bonsai25_pq2_plan_for(&data, &key)?;
        plan.enable_residual_projection(crate::launch_policy::ResidualProjectionPlan {
            path: dir_path.clone(),
            bytes: 20_480,
            sha256: dir_sha.to_owned(),
            default_enabled: false,
            default_scale_tenths: 10,
            default_norm_preserving: true,
        })
        .map_err(|_| LaunchError::Policy)?;
        let pipe_args = cfg.native_arguments(&plan, None);
        // --verified-sections stays 1 (residual direction is not added to verified-sections count).
        assert!(has_flag_pair(
            &pipe_args,
            "--verified-sections",
            std::ffi::OsStr::new("1")
        ));
        assert!(has_flag_pair(
            &pipe_args,
            "--residual-direction",
            dir_path.as_os_str()
        ));
        assert!(has_flag_pair(
            &pipe_args,
            "--residual-direction-bytes",
            std::ffi::OsStr::new("20480")
        ));
        assert!(has_flag_pair(
            &pipe_args,
            "--residual-direction-sha256",
            std::ffi::OsStr::new(dir_sha)
        ));
        Ok(())
    }

    #[test]
    fn residual_projection_v1_and_v2_bundle_verification_and_fail_closed_gates()
    -> std::io::Result<()> {
        use crate::inference::Placement;
        use crate::test_util::TempDir;

        let dir = TempDir::new("Bonsai-ResidualV2Verify")?;
        let v1_path = dir.path().join("v1.bin");
        let mut v1_bytes = Vec::with_capacity(20_480);
        v1_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        v1_bytes.resize(20_480, 0);
        std::fs::write(&v1_path, &v1_bytes)?;

        let v1_selection = super::ResidualProjectionSelection::Explicit {
            path: v1_path,
            default_enabled: false,
            default_scale_tenths: 10,
            default_norm_preserving: true,
        };
        let verified_v1 = LaunchConfig::verify_residual_projection_selection_with(
            &v1_selection,
            Placement::Vulkan,
            false,
        )
        .map_err(|err| std::io::Error::other(format!("v1 verify failed: {err:?}")))?
        .ok_or_else(|| std::io::Error::other("missing v1 guard"))?;
        assert!(!verified_v1.is_v2);
        assert_eq!(verified_v1.bytes, 20_480);
        assert!(verified_v1.default_norm_preserving);

        // Minimal valid SB2STR02 v2 bundle (dim=5120, num_layers=64, entry_count=1, rank=1, default_norm_preserving=false).
        let mut v2_bytes = Vec::new();
        v2_bytes.extend_from_slice(bonsai_cpu_policy::residual_projection::SB2STR02_MAGIC);
        v2_bytes.extend_from_slice(&2_u32.to_le_bytes());
        v2_bytes.extend_from_slice(&5_120_u32.to_le_bytes());
        v2_bytes.extend_from_slice(&64_u32.to_le_bytes());
        v2_bytes.extend_from_slice(&1_u32.to_le_bytes());
        v2_bytes.extend_from_slice(&0_u32.to_le_bytes()); // flags = 0 (default_norm_preserving = false)
        v2_bytes.extend_from_slice(&0_u32.to_le_bytes()); // withdrawal_tokens = 0
        v2_bytes.extend_from_slice(&24_u32.to_le_bytes()); // layer_idx = 24
        v2_bytes.push(14); // site_mask
        v2_bytes.push(1); // rank
        v2_bytes.push(0); // has_cast_gate
        v2_bytes.push(1); // rectified_half_space
        v2_bytes.extend_from_slice(&0.0_f32.to_le_bytes()); // cast_threshold
        v2_bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // alpha[0]
        v2_bytes.extend_from_slice(&0.25_f32.to_le_bytes()); // threshold[0]
        v2_bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // basis[0][0] = 1.0
        v2_bytes.resize(v2_bytes.len() + 5_119 * 4, 0);

        let v2_path = dir.path().join("v2.bin");
        std::fs::write(&v2_path, &v2_bytes)?;
        let v2_selection = super::ResidualProjectionSelection::Explicit {
            path: v2_path.clone(),
            default_enabled: false,
            default_scale_tenths: 10,
            default_norm_preserving: true,
        };

        // Fail-closed when pinned Prism < 0.1.49 (supports_v2 == false).
        assert_eq!(
            LaunchConfig::verify_residual_projection_selection_with(
                &v2_selection,
                Placement::Auto,
                false
            )
            .err(),
            Some(LaunchError::NativeRuntime)
        );
        // Fail-closed when placement is Vulkan even if supports_v2 == true.
        assert_eq!(
            LaunchConfig::verify_residual_projection_selection_with(
                &v2_selection,
                Placement::Vulkan,
                true
            )
            .err(),
            Some(LaunchError::Adapter)
        );
        // Admitted on non-Vulkan placements when supports_v2 == true.
        let expected_v2_len =
            u64::try_from(v2_bytes.len()).map_err(|_| std::io::Error::other("len overflow"))?;
        for placement in [Placement::Auto, Placement::Cpu, Placement::Composite] {
            let verified_v2 = LaunchConfig::verify_residual_projection_selection_with(
                &v2_selection,
                placement,
                true,
            )
            .map_err(|err| std::io::Error::other(format!("v2 verify failed: {err:?}")))?
            .ok_or_else(|| std::io::Error::other("missing v2 guard"))?;
            assert!(verified_v2.is_v2);
            assert_eq!(verified_v2.bytes, expected_v2_len);
            assert!(!verified_v2.default_norm_preserving);
            assert_eq!(verified_v2.guard.path(), v2_path.as_path());
        }

        // Malformed SB2STR02 is rejected even when supports_v2 == true.
        let mut bad_v2 = v2_bytes;
        bad_v2.push(0);
        std::fs::write(&v2_path, &bad_v2)?;
        assert_eq!(
            LaunchConfig::verify_residual_projection_selection_with(
                &v2_selection,
                Placement::Cpu,
                true
            )
            .err(),
            Some(LaunchError::Adapter)
        );
        Ok(())
    }

    #[test]
    fn hexagon_poll_ms_gates_placement_bounds_and_child_arguments() -> Result<(), LaunchError> {
        let data = std::env::temp_dir().join("Bonsai-hexagon-poll-args");
        let key = data.join("backend.key");
        let data_arg = data.to_string_lossy().into_owned();
        let args_with = |extra: &[&str]| {
            let mut argv = vec![
                OsString::from("--launch-development"),
                OsString::from("--allow-unisolated-backend"),
                OsString::from("--data-directory"),
                OsString::from(&data_arg),
                OsString::from("--evidence-parent"),
                OsString::from(&data_arg),
                OsString::from("--frontend-port"),
                OsString::from("4123"),
                OsString::from("--backend-port"),
                OsString::from("4124"),
            ];
            argv.extend(extra.iter().map(OsString::from));
            argv
        };

        assert!(super::LAUNCH_USAGE.contains("--hexagon-poll-ms"));

        for bad in [
            vec!["--profile", "native-chat", "--hexagon-poll-ms"],
            vec!["--profile", "native-chat", "--hexagon-poll-ms", "501"],
            vec!["--profile", "native-chat", "--hexagon-poll-ms", "01"],
            vec![
                "--profile",
                "native-chat",
                "--placement",
                "cpu",
                "--hexagon-poll-ms",
                "10",
            ],
            vec![
                "--profile",
                "native-chat",
                "--placement",
                "vulkan",
                "--hexagon-poll-ms",
                "10",
            ],
            vec!["--hexagon-poll-ms", "10"],
        ] {
            assert_eq!(
                LaunchConfig::parse_with_capabilities(args_with(&bad), true, true).err(),
                Some(LaunchError::Arguments)
            );
        }

        // Independent of live lock version: `--hexagon-poll-ms` is rejected when
        // `supports_poll_ms = false` and accepted when `supports_poll_ms = true`.
        assert_eq!(
            LaunchConfig::parse_with_capabilities(
                args_with(&[
                    "--profile",
                    "native-chat",
                    "--native-engine",
                    "--hexagon-poll-ms",
                    "250",
                ]),
                true,
                false,
            )
            .err(),
            Some(LaunchError::NativeRuntime)
        );
        let parsed_poll = LaunchConfig::parse_with_capabilities(
            args_with(&[
                "--profile",
                "native-chat",
                "--native-engine",
                "--hexagon-poll-ms",
                "250",
            ]),
            true,
            true,
        )?;
        assert_eq!(parsed_poll.hexagon_poll_ms, Some(250));

        let mut cfg = LaunchConfig::parse_with_capabilities(
            args_with(&["--profile", "native-chat", "--native-engine"]),
            true,
            false,
        )?;
        cfg.hexagon_poll_ms = Some(250);
        assert_eq!(
            cfg.validate_selection_with_flags(true, false),
            Err(LaunchError::NativeRuntime)
        );
        cfg.validate_selection_with_flags(true, true)?;

        let plan = bonsai25_pq2_plan_for(&data, &key)?;
        let pipe_args = cfg.native_arguments(&plan, None);
        assert!(has_flag_pair(
            &pipe_args,
            "--hexagon-poll-ms",
            std::ffi::OsStr::new("250")
        ));
        Ok(())
    }
}
