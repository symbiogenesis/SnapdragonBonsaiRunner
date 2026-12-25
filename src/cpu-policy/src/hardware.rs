//! H0 wire contracts for runtime discovery and future qualified profiles.
//!
//! Parsing checks structure and bounds, not provenance or qualification. A
//! runtime report never authorizes execution. Live memory/power admission and
//! verification of retained evidence remain the caller's responsibility.

use serde::{Deserialize, Serialize};

/// Offline ranking of reviewed, same-workload CPU/GPU/NPU observations.
pub mod ranking;

/// Bounded profile selection with current resource and backend checks.
pub mod catalog;

const MAX_DOCUMENT_BYTES: usize = 16 * 1024;
const MAX_CONTRACTS: usize = 16;
const GIB: u64 = 1024 * 1024 * 1024;

/// Target Snapdragon family; this never implies SKU or ISA support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapdragonFamily {
    /// Original Snapdragon X Elite family.
    XElite,
    /// Snapdragon X2 Elite Extreme family.
    X2EliteExtreme,
}

impl SnapdragonFamily {
    /// Recognize only Snapdragon X Elite and X2 Elite Extreme processor names.
    ///
    /// Trademark punctuation and an optional Qualcomm prefix are tolerated.
    /// The name is only an inventory observation, never execution eligibility.
    #[must_use]
    pub fn from_processor_name(name: &str) -> Option<Self> {
        if name.is_empty() || name.len() > 512 || name.chars().any(char::is_control) {
            return None;
        }
        let mut words = name
            .split(|character: char| !character.is_ascii_alphanumeric())
            .filter(|word| {
                !word.is_empty()
                    && !word.eq_ignore_ascii_case("r")
                    && !word.eq_ignore_ascii_case("tm")
            });
        let mut word = words.next()?;
        if word.eq_ignore_ascii_case("qualcomm") {
            word = words.next()?;
        }
        if !word.eq_ignore_ascii_case("snapdragon") {
            return None;
        }
        let generation = words.next()?;
        if !words.next()?.eq_ignore_ascii_case("elite") {
            return None;
        }
        let extreme = words
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case("extreme"));
        if (generation.eq_ignore_ascii_case("x") || generation.eq_ignore_ascii_case("x1"))
            && !extreme
        {
            Some(Self::XElite)
        } else if generation.eq_ignore_ascii_case("x2") && extreme {
            Some(Self::X2EliteExtreme)
        } else {
            None
        }
    }

    /// Exact evidence label; the legacy X1 spelling remains stable.
    #[must_use]
    pub const fn device_model(self) -> &'static str {
        match self {
            Self::XElite => "Snapdragon X Elite",
            Self::X2EliteExtreme => "Snapdragon X2 Elite Extreme",
        }
    }

    /// Extract a reviewed SKU spelling from a Windows processor-name observation.
    ///
    /// Recognizes the scoped `X1E-78-100`, `X2E-94-100` and `X2E-96-100` labels in
    /// compact or dashed form. A missing, ambiguous or opposing SKU stays
    /// unknown. This is a registry label, with no independent SKU verification.
    #[must_use]
    pub fn observed_processor_sku(name: &str) -> Option<&'static str> {
        let family = Self::from_processor_name(name)?;
        let mut candidates = name
            .split(|character: char| !character.is_ascii_alphanumeric() && character != '-')
            .map(|word| word.trim_matches('-'))
            .filter(|word| {
                word.get(..3).is_some_and(|prefix| {
                    (prefix.eq_ignore_ascii_case("x1e") || prefix.eq_ignore_ascii_case("x2e"))
                        && word
                            .as_bytes()
                            .get(3)
                            .is_some_and(|byte| *byte == b'-' || byte.is_ascii_digit())
                })
            });
        let sku = candidates.next()?.to_ascii_uppercase();
        if candidates.next().is_some() {
            return None;
        }
        match (family, sku.as_str()) {
            (Self::XElite, "X1E78100" | "X1E-78-100") => Some("X1E-78-100"),
            (Self::X2EliteExtreme, "X2E94100" | "X2E-94-100") => Some("X2E-94-100"),
            (Self::X2EliteExtreme, "X2E96100" | "X2E-96-100") => Some("X2E-96-100"),
            _ => None,
        }
    }

    /// Conservative default `(decode, prefill)` CPU thread budget for this family.
    ///
    /// Snapdragon X Elite uses `8` decode threads across two Oryon clusters to avoid
    /// three-cluster coherency splitting on `67 GB/s` LPDDR5x while prefilling across all
    /// `12` homogeneous Oryon cores; X2 Elite Extreme uses symmetric `(6, 6)`.
    #[must_use]
    pub const fn default_thread_budget(self) -> (u16, u16) {
        match self {
            Self::XElite => (8, 12),
            Self::X2EliteExtreme => (6, 6),
        }
    }

    /// Default `(decode, batch)` CPU thread budget for Qwen3-ASR 1.7B on this family.
    ///
    /// Snapdragon X Elite uses `8` single-token decode/session threads across two
    /// Oryon clusters and `10` batch threads (`12 - 2`, reserving two cores for the
    /// UI and audio capture) across compute-dense frontend, CNN, encoder and prefill
    /// phases; X2 Elite Extreme uses `(8, 16)`.
    #[must_use]
    pub const fn default_speech_asr_budget(self) -> (u16, u16) {
        match self {
            Self::XElite => (8, 10),
            Self::X2EliteExtreme => (8, 16),
        }
    }

    /// Default native inference CPU row-worker count for an observed host family.
    ///
    /// Snapdragon X Elite and Snapdragon X2 Elite Extreme both default to `8`
    /// workers (`attend_group::<3>` across Swift's 24 query / 4 KV heads) while
    /// unrecognized hosts default to `4` workers.
    #[must_use]
    pub const fn default_native_row_workers(family: Option<Self>) -> u8 {
        match family {
            Some(Self::XElite | Self::X2EliteExtreme) => 8,
            None => 4,
        }
    }

    /// Default native inference `(decode, prefill)` CPU row-worker budget.
    ///
    /// Snapdragon X Elite uses `8` decode workers across two Oryon clusters and
    /// `12` prefill workers across all `12` homogeneous Oryon cores; Snapdragon
    /// X2 Elite Extreme uses `8` decode workers and `16` prefill workers;
    /// unrecognized hosts default to `(4, 4)`.
    #[must_use]
    pub const fn default_native_row_worker_budget(family: Option<Self>) -> (u8, u8) {
        match family {
            Some(Self::XElite) => (8, 12),
            Some(Self::X2EliteExtreme) => (8, 16),
            None => (4, 4),
        }
    }

    /// Check an evidence label against the observed name when present.
    ///
    /// Only legacy X1 receipts may omit the processor observation. Newer family
    /// labels require the matching name so relabeling old evidence rejects.
    #[must_use]
    pub fn from_evidence(device_model: &str, processor_name: Option<&str>) -> Option<Self> {
        let family = match device_model {
            "Snapdragon X Elite" => Self::XElite,
            "Snapdragon X2 Elite Extreme" => Self::X2EliteExtreme,
            _ => return None,
        };
        let matches_observation = processor_name.map_or(family == Self::XElite, |name| {
            Self::from_processor_name(name) == Some(family)
        });
        matches_observation.then_some(family)
    }
}

/// Native speculative decoding mode selection.
///
/// Defaults to [`Self::None`]; both [`Self::Suffix`] and [`Self::Mtp`] require
/// explicit opt-in so production defaults remain unchanged.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculativeMode {
    /// Disable speculative decoding (`--spec-type none`).
    #[default]
    None,
    /// Prompt-suffix speculative drafting (`--spec-type suffix`).
    Suffix,
    /// Multi-token prediction speculative drafting (`--spec-type mtp`, B25-2 opt-in).
    Mtp,
}

impl SpeculativeMode {
    /// Exact canonical CLI and JSON spelling for this speculative mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Suffix => "suffix",
            Self::Mtp => "mtp",
        }
    }

    /// Parse only an exact canonical CLI spelling.
    #[must_use]
    pub fn from_cli(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "suffix" => Some(Self::Suffix),
            "mtp" => Some(Self::Mtp),
            _ => None,
        }
    }

    /// Whether speculative decoding is explicitly enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Explicit opt-in flags for experimental Hexagon and Adreno Vulkan trial modes.
///
/// Every flag defaults to `false` so existing production defaults and lock files
/// remain unchanged unless a caller explicitly opts in.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AcceleratorTrialOptions {
    /// Opt in to 16-arena Hexagon v81 full-model placement (`--hexagon-full-residency`).
    #[serde(default)]
    pub hexagon_full_residency: bool,
    /// Opt in to resident Hexagon tiled prefill with `N > 1` (`--hexagon-prefill-n-gt-1`).
    #[serde(default)]
    pub hexagon_prefill_n_gt_1: bool,
    /// Opt in to Adreno Vulkan cooperative-matrix prefill (`--vulkan-coopmat-prefill`).
    #[serde(default)]
    pub vulkan_coopmat_prefill: bool,
    /// Opt in to Adreno Vulkan chunkwise GDN prefill (`--vulkan-chunkwise-gdn`).
    #[serde(default)]
    pub vulkan_chunkwise_gdn: bool,
}

impl AcceleratorTrialOptions {
    /// Whether any experimental accelerator trial flag is explicitly enabled.
    #[must_use]
    pub const fn any_enabled(self) -> bool {
        self.hexagon_full_residency
            || self.hexagon_prefill_n_gt_1
            || self.vulkan_coopmat_prefill
            || self.vulkan_chunkwise_gdn
    }
}

struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                T::deserialize(serde::de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }

        // Reject positional JSON arrays that Serde's struct derives accept.
        deserializer.deserialize_map(ObjectVisitor(std::marker::PhantomData))
    }
}

fn object<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    Object::<T>::deserialize(deserializer).map(|Object(value)| value)
}

fn parse<T: serde::de::DeserializeOwned>(input: &str) -> Result<T, String> {
    if input.len() > MAX_DOCUMENT_BYTES {
        return Err("Hardware contract exceeds its byte limit.".into());
    }
    serde_json::from_str::<Object<T>>(input)
        .map(|Object(value)| value)
        .map_err(|_| "Invalid hardware contract.".into())
}

fn require(condition: bool) -> Result<(), String> {
    condition.ok_or_else(|| "Unsupported or incomplete hardware contract.".into())
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 192
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':' | b'+')
        })
}

fn concrete_identifier(value: &str) -> bool {
    identifier(value) && !value.eq_ignore_ascii_case("unknown")
}

/// Exact compiler target facts reported by the runtime, not host SKU inference.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RuntimeTarget {
    architecture: String,
    os: String,
    environment: String,
}

impl RuntimeTarget {
    fn validate(&self) -> Result<(), String> {
        require(
            identifier(&self.architecture) && identifier(&self.os) && identifier(&self.environment),
        )
    }

    /// Whether this is the native Windows ARM64 MSVC target required by Runner.
    ///
    /// This does not establish host ISA eligibility or artifact trust.
    #[must_use]
    pub fn is_windows_arm64(&self) -> bool {
        self.architecture == "aarch64" && self.os == "windows" && self.environment == "msvc"
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct RuntimeIdentity {
    name: String,
    version: String,
    #[serde(deserialize_with = "object")]
    target: RuntimeTarget,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct CpuCapabilities {
    scalar: bool,
    neon_build_eligible: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum BackendAvailability {
    Unavailable,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Backends {
    vulkan: BackendAvailability,
    hexagon: BackendAvailability,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum DiscoveryQualification {
    Unqualified,
}

/// Checked v1 Prism report; claims describe support and never device acceptance.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct RuntimeReport {
    schema_version: u32,
    kind: String,
    #[serde(deserialize_with = "object")]
    runtime: RuntimeIdentity,
    #[serde(deserialize_with = "object")]
    cpu: CpuCapabilities,
    #[serde(deserialize_with = "object")]
    backends: Backends,
    supported_contracts: Vec<String>,
    qualification: DiscoveryQualification,
}

/// Structurally checked runtime discovery, without any qualification verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeCapabilities(RuntimeReport);

impl RuntimeCapabilities {
    /// Parse a bounded report with exact fields, types and schema identity.
    ///
    /// # Errors
    /// Rejects malformed/oversized reports, unknown fields or versions and
    /// contradictory v1 CPU claims. It does not verify the reporting binary.
    pub fn from_json(input: &str) -> Result<Self, String> {
        let report: RuntimeReport = parse(input)?;
        require(report.schema_version == 1 && report.kind == "prism-runtime-capabilities")?;
        require(report.runtime.name == "prism-inference" && identifier(&report.runtime.version))?;
        report.runtime.target.validate()?;
        require(report.cpu.scalar)?;
        require(!report.cpu.neon_build_eligible || report.runtime.target.is_windows_arm64())?;
        require(
            !report.supported_contracts.is_empty()
                && report.supported_contracts.len() <= MAX_CONTRACTS,
        )?;
        for (index, contract) in report.supported_contracts.iter().enumerate() {
            require(
                identifier(contract) && !report.supported_contracts[..index].contains(contract),
            )?;
        }
        Ok(Self(report))
    }

    /// Compiler target used to build the reporting executable.
    #[must_use]
    pub const fn target(&self) -> &RuntimeTarget {
        &self.0.runtime.target
    }

    /// Whether the runtime's existing compile-time NEON guard admits this build.
    ///
    /// A true result is neither a host ISA probe nor numerical qualification.
    #[must_use]
    pub const fn neon_build_eligible(&self) -> bool {
        self.0.cpu.neon_build_eligible
    }

    /// Whether the runtime declares the exact graph contract string.
    ///
    /// Model-specific contracts still require the matching verified model.
    #[must_use]
    pub fn declares_contract(&self, contract: &str) -> bool {
        self.0
            .supported_contracts
            .iter()
            .any(|value| value == contract)
    }
}

/// Measured objective for a future profile; ordinary startup does not tune it.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Objective {
    /// Minimize complete-task latency within the qualified constraints.
    Interactive,
    /// Minimize measured energy within the qualified latency constraints.
    Battery,
}

/// Frozen offline qualification profile classes; never wired into live serving.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileClass {
    /// Creative generation within quality, responsiveness, and thermal limits.
    Creative,
    /// Routine daily interactive chat within comfort, thermal, and memory bounds.
    Daily,
    /// Extended-context requests within full-request memory and latency ceilings.
    LongContext,
    /// Energy-minimizing profile within accepted latency, responsiveness, and thermal limits.
    Battery,
}

impl ProfileClass {
    /// Ranking objective governed by this profile class.
    #[must_use]
    pub const fn objective(self) -> Objective {
        match self {
            Self::Creative | Self::Daily | Self::LongContext => Objective::Interactive,
            Self::Battery => Objective::Battery,
        }
    }

    /// Stable kebab-case identifier for this profile class.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Creative => "creative",
            Self::Daily => "daily",
            Self::LongContext => "long-context",
            Self::Battery => "battery",
        }
    }

    /// Frozen offline qualification ceilings for this profile class.
    #[must_use]
    pub const fn frozen_ceilings(self) -> ProfileCeilings {
        ProfileCeilings::for_class(self)
    }
}

/// Frozen full-request ceiling violated by an offline observation or profile.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum CeilingViolation {
    /// Full-request memory charge exceeded the frozen ceiling or was inconsistent.
    Memory,
    /// Full-request energy upper bound exceeded the frozen ceiling or was missing.
    Energy,
    /// Complete-task latency upper bound exceeded the frozen ceiling.
    Latency,
    /// Input-to-frame, Stop/Retry, or frame-stall responsiveness failed or was missing.
    Responsiveness,
    /// Peak temperature or thermal throttling telemetry failed or was missing.
    Thermal,
}

/// Frozen full-request memory, energy, latency, responsiveness, and thermal ceilings.
///
/// These bounds govern offline qualification and ranking only; live serving
/// does not invoke automatic profile selection.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProfileCeilings {
    /// Maximum allowed Job-wide committed bytes for the complete request.
    pub max_job_commit_bytes: u64,
    /// Maximum allowed system-wide committed bytes, including outside-Job allocations.
    pub max_system_commit_bytes: u64,
    /// Maximum allowed unique physical bytes across CPU and device allocations.
    pub max_physical_bytes: u64,
    /// Optional maximum allowed upper energy estimate in microjoules; required for `Battery`.
    pub max_energy_uj: Option<u64>,
    /// Maximum allowed conservative upper complete-task latency in nanoseconds.
    pub max_complete_task_ns: u64,
    /// Maximum allowed upper input-to-frame latency in nanoseconds.
    pub max_input_to_frame_ns: u64,
    /// Maximum allowed upper Stop/Retry cancellation latency in nanoseconds.
    pub max_stop_retry_ns: u64,
    /// Maximum allowed generation or speech frame stall duration in nanoseconds.
    pub max_frame_stall_ns: u64,
    /// Maximum allowed peak device or package temperature in millidegrees Celsius.
    pub max_temp_milli_c: u32,
    /// Whether thermal throttling is tolerated for this qualification class.
    pub allow_thermal_throttling: bool,
}

impl ProfileCeilings {
    /// Frozen offline ceilings for the specified [`ProfileClass`].
    #[must_use]
    pub const fn for_class(class: ProfileClass) -> Self {
        match class {
            ProfileClass::Creative => Self {
                max_job_commit_bytes: 14 * GIB,
                max_system_commit_bytes: 18 * GIB,
                max_physical_bytes: 18 * GIB,
                max_energy_uj: None,
                max_complete_task_ns: 120_000_000_000,
                max_input_to_frame_ns: 100_000_000,
                max_stop_retry_ns: 500_000_000,
                max_frame_stall_ns: 50_000_000,
                max_temp_milli_c: 85_000,
                allow_thermal_throttling: false,
            },
            ProfileClass::Daily => Self {
                max_job_commit_bytes: 12 * GIB,
                max_system_commit_bytes: 16 * GIB,
                max_physical_bytes: 16 * GIB,
                max_energy_uj: None,
                max_complete_task_ns: 30_000_000_000,
                max_input_to_frame_ns: 100_000_000,
                max_stop_retry_ns: 500_000_000,
                max_frame_stall_ns: 50_000_000,
                max_temp_milli_c: 85_000,
                allow_thermal_throttling: false,
            },
            ProfileClass::LongContext => Self {
                max_job_commit_bytes: 18 * GIB,
                max_system_commit_bytes: 22 * GIB,
                max_physical_bytes: 20 * GIB,
                max_energy_uj: None,
                max_complete_task_ns: 180_000_000_000,
                max_input_to_frame_ns: 150_000_000,
                max_stop_retry_ns: 500_000_000,
                max_frame_stall_ns: 66_000_000,
                max_temp_milli_c: 85_000,
                allow_thermal_throttling: false,
            },
            ProfileClass::Battery => Self {
                max_job_commit_bytes: 12 * GIB,
                max_system_commit_bytes: 16 * GIB,
                max_physical_bytes: 14 * GIB,
                max_energy_uj: Some(1_500_000_000),
                max_complete_task_ns: 45_000_000_000,
                max_input_to_frame_ns: 100_000_000,
                max_stop_retry_ns: 500_000_000,
                max_frame_stall_ns: 50_000_000,
                max_temp_milli_c: 75_000,
                allow_thermal_throttling: false,
            },
        }
    }

    /// Parse bounded profile ceilings from JSON and validate invariants for `class`.
    ///
    /// # Errors
    /// Rejects oversized or malformed JSON, positional arrays, unknown fields,
    /// zero ceilings, inconsistent commit bounds, or `ProfileClass::Battery`
    /// without a positive energy ceiling.
    pub fn from_json(input: &str, class: ProfileClass) -> Result<Self, String> {
        let ceilings: Self = parse(input)?;
        ceilings.validate(class)?;
        Ok(ceilings)
    }

    /// Validate that all ceiling bounds are positive, consistent, and complete for `class`.
    ///
    /// # Errors
    /// Rejects zero memory/latency/responsiveness/thermal ceilings,
    /// `max_system_commit_bytes < max_job_commit_bytes`, zero energy caps, or
    /// `ProfileClass::Battery` without `max_energy_uj`.
    pub fn validate(self, class: ProfileClass) -> Result<(), String> {
        require(
            self.max_job_commit_bytes > 0
                && self.max_system_commit_bytes >= self.max_job_commit_bytes
                && self.max_physical_bytes > 0
                && self.max_complete_task_ns > 0
                && self.max_input_to_frame_ns > 0
                && self.max_stop_retry_ns > 0
                && self.max_temp_milli_c > 0
                && self.max_energy_uj.is_none_or(|limit| limit > 0)
                && (class != ProfileClass::Battery || self.max_energy_uj.is_some()),
        )
    }
}

/// Explicit absence differs from a missing or unknown adapter identity.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum AdapterIdentity {
    /// The profile deliberately executes without an adapter.
    None,
    /// The exact verified adapter bytes are part of compatibility.
    Artifact {
        /// Lowercase SHA-256 of the complete adapter artifact.
        sha256: String,
    },
}

impl<'de> Deserialize<'de> for AdapterIdentity {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Serde's internally tagged unit variants otherwise ignore extra
        // fields, which would conflate explicit absence and an unknown hash.
        let Object(wire) = Object::<AdapterWire>::deserialize(deserializer)?;
        match (wire.kind.as_str(), wire.sha256) {
            ("none", None) => Ok(Self::None),
            ("artifact", Some(sha256)) => Ok(Self::Artifact { sha256 }),
            _ => Err(serde::de::Error::custom("Invalid adapter identity.")),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AdapterWire {
    kind: String,
    #[serde(default, deserialize_with = "present_digest")]
    sha256: Option<String>,
}

fn present_digest<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    // Absent is distinct from an explicitly null/ill-typed digest. The derived
    // wire parser also rejects duplicate kind/hash fields before projection.
    String::deserialize(deserializer).map(Some)
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct RuntimeBuild {
    archive_sha256: String,
    source_revision: String,
    #[serde(deserialize_with = "object")]
    target: RuntimeTarget,
}

/// State treatment is part of a workload's retained evidence identity.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum StateUse {
    /// Empty state with the complete prompt ingested for this request.
    Fresh,
    /// Qualified restoration of the complete matching hybrid state.
    Reused,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Workload {
    context_tokens: u32,
    minimum_prompt_tokens: u32,
    maximum_prompt_tokens: u32,
    maximum_output_tokens: u32,
    state: StateUse,
}

/// Immutable identity for future profile evidence, separate from live budgets.
///
/// The capability-class digest excludes timestamps, tool paths, changing free
/// memory and power snapshots. Exact model bytes cover derived exports too;
/// settings bind placement, threads, batching, precision and migration policy.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct ProfileKey {
    schema_version: u32,
    objective: Objective,
    model_sha256: String,
    adapter: AdapterIdentity,
    #[serde(deserialize_with = "object")]
    runtime: RuntimeBuild,
    capability_class_sha256: String,
    backend_driver_sha256: String,
    graph_contract: String,
    state_layout: String,
    settings_sha256: String,
    #[serde(deserialize_with = "object")]
    workload: Workload,
}

/// Validated immutable profile identity. Parsing does not verify provenance.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct ProfileCompatibilityKey(ProfileKey);

impl ProfileCompatibilityKey {
    /// Parse a concrete key. Unknown identities must remain outside a key.
    ///
    /// # Errors
    /// Rejects unknown fields/versions, missing identities, invalid digests and
    /// workload bounds that cannot reserve the entire declared output.
    pub fn from_json(input: &str) -> Result<Self, String> {
        let key: ProfileKey = parse(input)?;
        key.validate()?;
        Ok(Self(key))
    }
}

impl ProfileKey {
    fn validate(&self) -> Result<(), String> {
        require(self.schema_version == 1)?;
        for digest in [
            &self.model_sha256,
            &self.runtime.archive_sha256,
            &self.capability_class_sha256,
            &self.backend_driver_sha256,
            &self.settings_sha256,
        ] {
            require(super::hex(digest, 64))?;
        }
        if let AdapterIdentity::Artifact { sha256 } = &self.adapter {
            require(super::hex(sha256, 64))?;
        }
        require(super::hex(&self.runtime.source_revision, 40))?;
        self.runtime.target.validate()?;
        require(
            concrete_identifier(&self.runtime.target.architecture)
                && concrete_identifier(&self.runtime.target.os)
                && concrete_identifier(&self.runtime.target.environment)
                && concrete_identifier(&self.graph_contract)
                && concrete_identifier(&self.state_layout),
        )?;
        let workload = &self.workload;
        require(
            workload.minimum_prompt_tokens > 0
                && workload.minimum_prompt_tokens <= workload.maximum_prompt_tokens
                && workload.maximum_output_tokens > 0
                && workload
                    .maximum_prompt_tokens
                    .checked_add(workload.maximum_output_tokens)
                    .is_some_and(|total| total <= workload.context_tokens),
        )
    }
}

/// Retained outcome; absence of a verdict is represented explicitly.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    /// Evidence is missing or has not been reviewed.
    Unknown,
    /// The declared evidence scope passed review.
    Passed,
    /// The declared evidence scope failed review.
    Failed,
    /// Retained evidence rules out this candidate for its declared scope.
    NoGo,
}

/// Evidence reference bound to one exact compatibility key and tested revision.
///
/// This schema is a receipt contract, not an attestation verifier or selector.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Evidence {
    schema_version: u32,
    #[serde(deserialize_with = "object")]
    compatibility: ProfileKey,
    tested_main_revision: String,
    ci_run_id: String,
    capture_sha256: String,
    verdict: Verdict,
    energy_verdict: Verdict,
}

/// Validated evidence receipt structure, without trusting its assertions.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct ProfileEvidence(Evidence);

impl ProfileEvidence {
    /// Parse a receipt without treating its assertions as trusted qualification.
    ///
    /// # Errors
    /// Rejects invalid identities and a claimed battery pass without an energy
    /// pass. Run existence, main ancestry, signatures and captures need review.
    pub fn from_json(input: &str) -> Result<Self, String> {
        let evidence: Evidence = parse(input)?;
        require(evidence.schema_version == 1)?;
        evidence.compatibility.validate()?;
        require(
            super::hex(&evidence.tested_main_revision, 40)
                && super::hex(&evidence.capture_sha256, 64)
                && !evidence.ci_run_id.is_empty()
                && evidence.ci_run_id.len() <= 32
                && evidence.ci_run_id.bytes().all(|byte| byte.is_ascii_digit()),
        )?;
        require(
            evidence.compatibility.objective != Objective::Battery
                || evidence.verdict != Verdict::Passed
                || evidence.energy_verdict == Verdict::Passed,
        )?;
        Ok(Self(evidence))
    }

    /// Exact identity match, independent of the receipt's asserted verdict.
    ///
    /// A match alone never authorizes a profile or replaces evidence review.
    #[must_use]
    pub fn applies_to(&self, current: &ProfileCompatibilityKey) -> bool {
        self.0.compatibility == current.0
    }
}

/// Value-free diagnostics reserved for future fallback and strict requests.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum FallbackReason {
    /// A required capability could not be observed.
    UnknownCapability,
    /// The required backend is unavailable.
    UnavailableBackend,
    /// Runtime bytes or compiler target differ from retained evidence.
    IncompatibleRuntime,
    /// Driver/backend compatibility differs from retained evidence.
    IncompatibleDriver,
    /// Retained evidence does not apply to the current immutable key.
    StaleEvidence,
    /// Current resource admission cannot reserve the full declared workload.
    InsufficientMemory,
    /// An explicit strict-backend requirement cannot be met.
    StrictBackendUnavailable,
}

#[cfg(test)]
mod tests;
