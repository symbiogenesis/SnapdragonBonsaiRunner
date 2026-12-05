use bonsai_artifacts::{ArtifactError, VerifiedFile, validate_external_path};
use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    io::{Read as _, Seek as _},
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

use crate::{Result, bounded_input, host_cpu, identity, startup_cache, startup_process};

mod broker_build;

const ORDER: [bool; 4] = [false, true, true, false];
const IMAGE: &str = "bonsai-broker.exe";
const PDB: &str = "bonsai-broker.pdb";
const TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const OWNER_START: &str = "BONSAI_LINKER_OWNER_START";

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    #[serde(rename_all = "camelCase")]
    OwnerStart {
        run_id: String,
        revision: String,
        budget_seconds: u64,
        scratch_root: PathBuf,
    },
    #[serde(rename_all = "camelCase")]
    OwnerFinish {
        listener_exit_code: Option<i32>,
    },
    #[serde(rename_all = "camelCase")]
    Start {
        device: Device,
        budget_seconds: u64,
        estimate_seconds: u64,
        retention_seconds: u64,
        reason: String,
        job_started_tick: u64,
    },
    Replay {
        manifest: PathBuf,
    },
    MeasureBuild {
        manifest: PathBuf,
    },
    Preflight {
        manifest: PathBuf,
    },
    Finalize {},
}

#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Device {
    X1,
    X2,
}

impl Device {
    fn family(self) -> SnapdragonFamily {
        match self {
            Self::X1 => SnapdragonFamily::XElite,
            Self::X2 => SnapdragonFamily::X2EliteExtreme,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct OwnerStart {
    run_id: String,
    revision: String,
    started_tick: u64,
    frequency: u64,
    budget_seconds: u64,
    scratch_root: PathBuf,
    host: Value,
    power_before: Value,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Start {
    run_id: String,
    attempt: String,
    revision: String,
    helper_sha256: String,
    manifest_sha256: String,
    device: Device,
    started_tick: u64,
    frequency: u64,
    budget_seconds: u64,
    estimate_seconds: u64,
    retention_seconds: u64,
    reason: String,
    host: Value,
    power_before: Value,
    job_started_tick: u64,
    job_power_before: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FileIdentity {
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum Argument {
    Flag { value: String },
    Input { path: PathBuf },
    WholeArchive { path: PathBuf },
    Natvis { path: PathBuf },
    Output {},
    Pdb {},
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Fixture {
    schema_version: u64,
    revision: String,
    capture_sha256: String,
    compatibility_receipt_sha256: String,
    inputs: Vec<FileIdentity>,
    arguments: Vec<Argument>,
    rust_lld: FileIdentity,
    bald: FileIdentity,
    arm_timeout_seconds: u64,
}

struct Context {
    root: PathBuf,
    run_id: String,
    attempt: String,
    revision: String,
    helper_sha256: String,
    manifest_sha256: String,
}

fn require(condition: bool, error: &str) -> Result<()> {
    if condition { Ok(()) } else { Err(error.into()) }
}

fn variable(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

fn decimal(text: &str) -> bool {
    (1..=20).contains(&text.len())
        && !text.starts_with('0')
        && text.bytes().all(|byte| byte.is_ascii_digit())
}

fn ticks() -> Result<(u64, u64)> {
    bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())
}

fn reviewed_workflow(hosted: bool, value: impl Fn(&str) -> String) -> bool {
    let Some(repository) = crate::ci_context::repository() else {
        return false;
    };
    let reference = value("GITHUB_REF");
    if reference != "refs/heads/main"
        && (hosted || reference != "refs/heads/codex/bald-runner-preparation")
    {
        return false;
    }
    value("GITHUB_REPOSITORY") == repository
        && value("GITHUB_ACTIONS") == "true"
        && value("RUNNER_ARCH") == "ARM64"
        && value("GITHUB_WORKFLOW_REF")
            == format!("{repository}/.github/workflows/linker-performance.yml@{reference}")
}

fn context(hosted: bool) -> Result<Context> {
    let (job, runner) = if hosted {
        ("linker-performance-prepare", "github-hosted")
    } else {
        ("linker-performance-device", "self-hosted")
    };
    require(
        cfg!(target_arch = "aarch64")
            && reviewed_workflow(hosted, variable)
            && variable("GITHUB_EVENT_NAME") == "workflow_dispatch"
            && variable("GITHUB_JOB") == job
            && variable("RUNNER_ENVIRONMENT") == runner
            && variable("RUNNER_OS") == "Windows"
            && !variable("RUNNER_NAME").is_empty(),
        "Linker replay requires its explicitly dispatched native Windows ARM64 CI job.",
    )?;
    let run_id = variable("GITHUB_RUN_ID");
    let attempt = variable("GITHUB_RUN_ATTEMPT");
    let revision = variable("GITHUB_SHA");
    let helper_sha256 = variable("BONSAI_LINKER_TIMING_TOOL_SHA256");
    let manifest_sha256 = variable("BONSAI_LINKER_TIMING_MANIFEST_SHA256");
    require(
        decimal(&run_id)
            && decimal(&attempt)
            && (hosted || attempt == "1")
            && identity::is_lower_hex(&revision, 40)
            && variable("GITHUB_WORKFLOW_SHA") == revision
            && identity::is_lower_hex(&helper_sha256, 64)
            && identity::is_lower_hex(&manifest_sha256, 64),
        "Missing approved timing identities or an attempt to reopen a CI run.",
    )?;
    let current = std::env::current_exe().map_err(|error| error.to_string())?;
    require(
        startup_cache::digest_file(&current)? == helper_sha256,
        "Linker timing supervisor digest differs.",
    )?;
    let temp = if hosted {
        PathBuf::from(variable("RUNNER_TEMP"))
    } else {
        OwnerStart::from_environment()?.scratch_root
    };
    let root = temp.join(format!("Bonsai-LinkerTiming-{run_id}-{attempt}"));
    external(&root)?;
    require(
        temp.is_dir(),
        "The reviewed runner scratch root is missing.",
    )?;
    Ok(Context {
        root,
        run_id,
        attempt,
        revision,
        helper_sha256,
        manifest_sha256,
    })
}

fn external(path: &Path) -> Result<()> {
    validate_external_path(path).map_err(|error| error.to_string())
}

fn host(device: Device) -> Result<Value> {
    let host = bonsai_windows_process::native_build_host().map_err(|error| error.to_string())?;
    require(
        SnapdragonFamily::from_processor_name(&host.processor_name) == Some(device.family()),
        "The observed processor does not match the reviewed Snapdragon family.",
    )?;
    Ok(
        json!({"processorName":host.processor_name,"processorIdentifier":host.processor_identifier,
        "vendorIdentifier":host.vendor_identifier,"windowsVersion":host.windows_version}),
    )
}

fn power(value: &Value) -> Option<(bool, bool)> {
    (value["status"] == "observed" && value["source"] == "GetSystemPowerStatus")
        .then(|| {
            Some((
                value["ac_online"].as_bool()?,
                value["battery_saver"].as_bool()?,
            ))
        })
        .flatten()
}

impl OwnerStart {
    fn validate(&self) -> Result<()> {
        require(
            decimal(&self.run_id)
                && identity::is_lower_hex(&self.revision, 40)
                && matches!(self.budget_seconds, 300 | 600 | 900)
                && self.started_tick > 0
                && self.frequency > 0,
            "The original owner observation requires a valid run, clock and allowance.",
        )
    }

    fn from_environment() -> Result<Self> {
        let text = variable(OWNER_START);
        require(
            !text.is_empty() && text.len() <= 4096,
            "The original owner clock must be inherited from the ephemeral runner listener.",
        )?;
        let original: Self = parse(text.as_bytes())?;
        original.validate()?;
        external(&original.scratch_root)?;
        Ok(original)
    }

    fn admits_job(
        &self,
        context: &Context,
        budget_seconds: u64,
        job_started_tick: u64,
        now: (u64, u64),
        observed_host: &Value,
        observed_power: &Value,
    ) -> Result<()> {
        let (observed_tick, frequency) = now;
        let expected_power = power(&self.power_before);
        require(
            self.run_id == context.run_id
                && self.revision == context.revision
                && self.budget_seconds == budget_seconds
                && self.frequency == frequency
                && self.started_tick <= job_started_tick
                && job_started_tick <= observed_tick
                && &self.host == observed_host
                && expected_power.is_some_and(|before| power(observed_power) == Some(before)),
            "The original owner run, allowance, clock, host or power differs at job admission.",
        )
    }
}

fn owner_start(
    run_id: String,
    revision: String,
    budget_seconds: u64,
    scratch_root: PathBuf,
) -> Result<Value> {
    let (started_tick, frequency) = ticks()?;
    let power_before = host_cpu::power_snapshot();
    require(
        cfg!(target_arch = "aarch64") && variable("GITHUB_ACTIONS") != "true",
        "The owner observation must precede CI on native Windows ARM64.",
    )?;
    external(&scratch_root)?;
    require(
        scratch_root.is_dir(),
        "The owner runner scratch root is missing.",
    )?;
    let owner = OwnerStart {
        run_id,
        revision,
        started_tick,
        frequency,
        budget_seconds,
        scratch_root,
        host: host(Device::X2)?,
        power_before,
    };
    owner.validate()?;
    serde_json::to_value(owner).map_err(|error| error.to_string())
}

fn time_left(started_tick: u64, now: u64, frequency: u64, seconds: u64) -> Result<Duration> {
    require(
        frequency > 0 && now >= started_tick,
        "Invalid linker timing clock.",
    )?;
    let end = u128::from(started_tick) + u128::from(seconds) * u128::from(frequency);
    let remaining = end
        .checked_sub(u128::from(now))
        .filter(|ticks| *ticks > 0)
        .ok_or("The original aggregate linker timing deadline has closed.")?;
    let nanos = remaining * 1_000_000_000 / u128::from(frequency);
    Ok(Duration::from_nanos(
        u64::try_from(nanos).map_err(|_| "Invalid linker timing clock.")?,
    ))
}

impl Start {
    fn validate(&self) -> Result<()> {
        require(
            (1..=900).contains(&self.budget_seconds)
                && (1..=self.budget_seconds).contains(&self.estimate_seconds)
                && (self.budget_seconds <= 300 || self.estimate_seconds > 300)
                && (1..self.estimate_seconds).contains(&self.retention_seconds)
                && !self.reason.trim().is_empty()
                && self.reason.len() <= 2048
                && !self.reason.chars().any(char::is_control)
                && self.frequency > 0,
            "The fixed replay requires a valid predeclared aggregate estimate and retention reserve.",
        )
    }

    fn remaining(&self, reserve: u64) -> Result<Duration> {
        let (now, frequency) = ticks()?;
        self.remaining_at(now, frequency, reserve)
    }

    fn remaining_at(&self, now: u64, frequency: u64, reserve: u64) -> Result<Duration> {
        require(
            frequency == self.frequency && now >= self.started_tick,
            "The original owner clock differs.",
        )?;
        let work = self
            .budget_seconds
            .checked_sub(reserve)
            .ok_or("Invalid retention reserve.")?;
        time_left(self.started_tick, now, frequency, work)
    }

    fn work(&self) -> Result<Duration> {
        crate::startup_cancel::checkpoint()?;
        self.remaining(self.retention_seconds)
    }
}

fn parse<T: for<'a> Deserialize<'a>>(bytes: &[u8]) -> Result<T> {
    let value = crate::strict_json::decode(bytes)
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

fn read_manifest<T: for<'a> Deserialize<'a>>(path: &Path, context: &Context) -> Result<T> {
    require(
        path == context.root.join("manifest.json"),
        "Linker timing requires this run's staged manifest path.",
    )?;
    let manifest =
        bounded_input::read_regular_file(path, 1024 * 1024, "Oversized linker timing manifest.")?;
    require(
        identity::sha256(&manifest) == context.manifest_sha256,
        "Linker timing manifest digest differs.",
    )?;
    parse(&manifest)
}

fn compatibility_receipt(root: &Path, sha256: &str) -> Result<Value> {
    let compatibility = bounded_input::read_regular_file(
        &root.join("compatibility.json"),
        1024 * 1024,
        "Oversized compatibility receipt.",
    )?;
    let receipt: Value = parse(&compatibility)?;
    require(
        identity::sha256(&compatibility) == sha256 && receipt.is_object(),
        "The independently reviewed compatibility receipt differs.",
    )?;
    Ok(receipt)
}

fn relative(path: &Path) -> Result<String> {
    let text = path
        .to_str()
        .ok_or("Linker fixture paths must be Unicode.")?;
    require(
        !text.is_empty()
            && text.len() <= 512
            && !text.contains(['\\', ':', '%', '"'])
            && text.split('/').all(|part| !matches!(part, "" | "." | ".."))
            && text.split('/').count() <= 16
            && !text.chars().any(char::is_control)
            && path
                .components()
                .all(|component| matches!(component, Component::Normal(_))),
        "Linker fixture paths must be ordinary relative paths with forward slashes.",
    )?;
    Ok(text.to_ascii_lowercase())
}

fn admitted_flag(flag: &str) -> bool {
    matches!(
        flag.to_ascii_lowercase().as_str(),
        "/nologo"
            | "/nodefaultlib"
            | "/machine:arm64"
            | "/subsystem:console"
            | "/fixed:no"
            | "/dynamicbase"
            | "/nxcompat"
            | "/highentropyva"
            | "/incremental:no"
            | "/opt:ref"
            | "/opt:icf"
            | "/opt:ref,icf"
            | "/opt:ref,noicf"
            | "/opt:noref,noicf"
            | "/debug:none"
            | "/debug"
            | "/debug:full"
            | "/pdbaltpath:%_pdb%"
            | "/manifest:no"
            | "/manifest:embed"
            | "/entry:maincrtstartup"
            | "/brepro"
    )
}

fn ordinary_file(path: &Path) -> Result<u64> {
    external(path)?;
    let meta = fs::symlink_metadata(path).map_err(|error| error.to_string())?;
    require(
        meta.is_file() && !bonsai_artifacts::is_redirect(&meta) && meta.len() > 0,
        "Expected a nonempty ordinary linker file.",
    )?;
    Ok(meta.len())
}

fn linked_output(
    path: &Path,
    pdb: bool,
    remaining: &impl Fn() -> Result<Duration>,
) -> Result<(u64, String)> {
    let bytes = ordinary_file(path)?;
    require(bytes <= 512 * 1024 * 1024, "Oversized replay output.")?;
    let mut file = bounded_input::open_sequential_file(path)?;
    if pdb {
        let mut magic = [0; 32];
        file.read_exact(&mut magic)
            .map_err(|error| error.to_string())?;
        require(
            &magic == b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0",
            "Expected an MSF 7.00 linker PDB.",
        )?;
    } else {
        startup_cache::assert_arm64_file(&mut file, bytes)?;
    }
    file.rewind().map_err(|error| error.to_string())?;
    identity::hash_reader_checked(&mut file, Some(bytes), None, &mut || {
        remaining().map(|_| ())
    })
}

fn verify(
    spec: &FileIdentity,
    path: &Path,
    remaining: &impl Fn() -> Result<Duration>,
) -> Result<VerifiedFile> {
    require(
        spec.bytes > 0 && spec.bytes <= TOTAL_BYTES && identity::is_lower_hex(&spec.sha256, 64),
        "Invalid reviewed linker input identity.",
    )?;
    VerifiedFile::verify_with(path, spec.bytes, &spec.sha256, || {
        remaining()
            .map(|_| ())
            .map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| error.to_string())
}

fn check_machine(file: &VerifiedFile, bytes: u64) -> Result<()> {
    let mut handle = file
        .file()
        .ok_or("Missing verified linker handle.")?
        .try_clone()
        .map_err(|error| error.to_string())?;
    handle.rewind().map_err(|error| error.to_string())?;
    startup_cache::assert_arm64_file(&mut handle, bytes)
}

fn check_input(file: &VerifiedFile) -> Result<()> {
    let extension = file
        .path()
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    require(
        matches!(
            extension.as_str(),
            "a" | "lib" | "obj" | "rlib" | "res" | "natvis"
        ),
        "Unsupported fixture input type.",
    )?;
    if matches!(extension.as_str(), "a" | "lib" | "rlib") {
        let mut handle = file
            .file()
            .ok_or("Missing verified archive handle.")?
            .try_clone()
            .map_err(|error| error.to_string())?;
        handle.rewind().map_err(|error| error.to_string())?;
        let mut magic = [0; 8];
        handle
            .read_exact(&mut magic)
            .map_err(|error| error.to_string())?;
        require(
            &magic == b"!<arch>\n",
            "Expected an ordinary archive; thin members are unsupported.",
        )?;
    }
    Ok(())
}

// Include only files and directories named in the manifest. This also closes
// library lookup for /defaultlib directives against the staged fixture.
fn check_tree(
    root: &Path,
    path: &Path,
    files: &BTreeSet<String>,
    dirs: &BTreeSet<String>,
    remaining: &impl Fn() -> Result<Duration>,
) -> Result<()> {
    for entry in fs::read_dir(path).map_err(|error| error.to_string())? {
        remaining()?;
        let path = entry.map_err(|error| error.to_string())?.path();
        let meta = fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
        let rel = path.strip_prefix(root).map_err(|error| error.to_string())?;
        let spelling = rel
            .components()
            .map(|part| part.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        let spelling = relative(Path::new(&spelling))?;
        require(
            !bonsai_artifacts::is_redirect(&meta),
            "Redirected linker fixture entry.",
        )?;
        if meta.is_dir() {
            require(
                dirs.contains(&spelling),
                "Unexpected directory in linker fixture.",
            )?;
            check_tree(root, &path, files, dirs, remaining)?;
        } else {
            require(
                meta.is_file() && files.contains(&spelling),
                "Unexpected file in linker fixture.",
            )?;
        }
    }
    Ok(())
}

struct Replay {
    fixture: Fixture,
    directory: PathBuf,
    files: BTreeSet<String>,
    _guards: Vec<VerifiedFile>,
}

impl Replay {
    fn prepare(
        path: &Path,
        context: &Context,
        max_arm_timeout_seconds: u64,
        remaining: &impl Fn() -> Result<Duration>,
    ) -> Result<Self> {
        remaining()?;
        let root = &context.root;
        let fixture: Fixture = read_manifest(path, context)?;
        require(
            fixture.schema_version == 1
                && fixture.revision == context.revision
                && identity::is_lower_hex(&fixture.capture_sha256, 64)
                && identity::is_lower_hex(&fixture.compatibility_receipt_sha256, 64)
                && (1..=1024).contains(&fixture.inputs.len())
                && (1..=4096).contains(&fixture.arguments.len())
                && (1..=max_arm_timeout_seconds).contains(&fixture.arm_timeout_seconds)
                && fixture.rust_lld.sha256 != fixture.bald.sha256,
            "Invalid or foreign same-input linker timing manifest.",
        )?;
        compatibility_receipt(root, &fixture.compatibility_receipt_sha256)?;
        let directory = root.join("fixture");
        external(&directory)?;
        let mut files = BTreeSet::new();
        let mut dirs = BTreeSet::new();
        let mut guards = Vec::new();
        let mut total = 0_u64;
        for item in &fixture.inputs {
            let name = relative(&item.path)?;
            require(files.insert(name), "Repeated linker input path.")?;
            for parent in item
                .path
                .ancestors()
                .skip(1)
                .filter(|path| !path.as_os_str().is_empty())
            {
                dirs.insert(relative(parent)?);
            }
            total = total
                .checked_add(item.bytes)
                .filter(|sum| *sum <= TOTAL_BYTES)
                .ok_or("Linker fixture exceeds its byte bound.")?;
            let guard = verify(item, &directory.join(&item.path), remaining)?;
            check_input(&guard)?;
            guards.push(guard);
        }
        check_tree(&directory, &directory, &files, &dirs, remaining)?;
        for (spec, name) in [
            (&fixture.rust_lld, "rust-lld.exe"),
            (&fixture.bald, "bald-pe.exe"),
        ] {
            let path = root.join("tools").join(name);
            require(
                spec.path == Path::new(name) && spec.bytes <= 512 * 1024 * 1024,
                "Linker executable is outside the reviewed run's tool directory.",
            )?;
            let guard = verify(spec, &path, remaining)?;
            check_machine(&guard, spec.bytes)?;
            guards.push(guard);
        }
        require(
            fs::read_dir(root.join("tools"))
                .map_err(|error| error.to_string())?
                .count()
                == 2,
            "The private linker executable directory must contain only its two verified executables.",
        )?;
        let replay = Self {
            fixture,
            directory,
            files,
            _guards: guards,
        };
        replay.arguments(&root.join("work"))?;
        Ok(replay)
    }

    fn argument_path(&self, relative_path: &Path) -> Result<String> {
        let name = relative(relative_path)?;
        require(
            self.files.contains(&name),
            "A replay argument references an input outside its reviewed inventory.",
        )?;
        path_text(&self.directory.join(relative_path))
    }

    fn arguments(&self, output_dir: &Path) -> Result<Vec<String>> {
        let mut output = false;
        let mut pdb = false;
        let mut machine = false;
        let mut no_default = false;
        let mut referenced = BTreeSet::new();
        let mut object_inputs = false;
        let mut args = Vec::new();
        for part in &self.fixture.arguments {
            let arg = match part {
                Argument::Flag { value } if admitted_flag(value) => {
                    machine |= value.eq_ignore_ascii_case("/machine:arm64");
                    no_default |= value.eq_ignore_ascii_case("/nodefaultlib");
                    value.clone()
                }
                Argument::Input { path } => {
                    object_inputs = true;
                    referenced.insert(relative(path)?);
                    self.argument_path(path)?
                }
                Argument::WholeArchive { path } => {
                    object_inputs = true;
                    referenced.insert(relative(path)?);
                    format!("/wholearchive:{}", self.argument_path(path)?)
                }
                Argument::Natvis { path } => {
                    referenced.insert(relative(path)?);
                    format!("/natvis:{}", self.argument_path(path)?)
                }
                Argument::Output {} if !output => {
                    output = true;
                    format!("/out:{}", path_text(&output_dir.join(IMAGE))?)
                }
                Argument::Pdb {} if !pdb => {
                    pdb = true;
                    format!("/pdb:{}", path_text(&output_dir.join(PDB))?)
                }
                _ => return Err("Unsupported or repeated linker replay argument.".into()),
            };
            args.push(arg);
        }
        require(
            output && machine && no_default && object_inputs && referenced == self.files,
            "The replay must explicitly bind its ARM64 machine, inputs and output.",
        )?;
        let debug = args.iter().any(|arg| {
            arg.eq_ignore_ascii_case("/debug") || arg.eq_ignore_ascii_case("/debug:full")
        });
        require(
            debug == pdb,
            "The replay must bind its PDB output explicitly when requesting debug information.",
        )?;
        Ok(args)
    }

    fn record_inputs(&self, record: &mut Value) {
        record["captureSha256"] = json!(self.fixture.capture_sha256);
        record["compatibilityReceiptSha256"] = json!(self.fixture.compatibility_receipt_sha256);
        record["rustLldSha256"] = json!(self.fixture.rust_lld.sha256);
        record["baldSha256"] = json!(self.fixture.bald.sha256);
    }
}

fn path_text(path: &Path) -> Result<String> {
    let text = path.to_str().ok_or("Linker paths must be Unicode.")?;
    require(
        !text.contains('"') && !text.ends_with('\\') && !text.chars().any(char::is_control),
        "Path cannot be safely placed in a linker response file.",
    )?;
    Ok(text.into())
}

fn response(args: &[String]) -> Vec<u8> {
    let mut bytes = vec![0xff, 0xfe];
    for arg in args {
        bytes.extend(
            format!("\"{arg}\"\r\n")
                .encode_utf16()
                .flat_map(u16::to_le_bytes),
        );
    }
    bytes
}

fn environment(scratch: &Path) -> Result<(BTreeMap<String, String>, Vec<String>)> {
    let system = variable("SystemRoot");
    external(Path::new(&system))?;
    let mut keep = BTreeMap::new();
    let removed = std::env::vars_os()
        .filter_map(|(name, _)| name.into_string().ok())
        .filter(|name| {
            let upper = name.to_ascii_uppercase();
            upper.starts_with("BALD_")
                || upper.starts_with("ACTIONS_")
                || matches!(
                    upper.as_str(),
                    "LIB"
                        | "LIBPATH"
                        | "LINK"
                        | "_LINK_"
                        | "LLD_REPRODUCE"
                        | "LLVM_CONFIG"
                        | "GITHUB_TOKEN"
                        | "GH_TOKEN"
                        | "SOURCE_DATE_EPOCH"
                        | "__COMPAT_LAYER"
                )
        })
        .collect();
    keep.insert(
        "PATH".into(),
        path_text(&Path::new(&system).join("System32"))?,
    );
    keep.insert("TEMP".into(), path_text(scratch)?);
    keep.insert("TMP".into(), path_text(scratch)?);
    Ok((keep, removed))
}

fn sample(
    replay: &Replay,
    remaining: &impl Fn() -> Result<Duration>,
    dir: &Path,
    use_bald: bool,
    timed: bool,
    record: &mut Value,
) -> Result<()> {
    fs::create_dir(dir).map_err(|error| error.to_string())?;
    let rsp = dir.join("replay.rsp");
    let args = replay.arguments(dir)?;
    let bytes = response(&args);
    record["responseSha256"] = json!(identity::sha256(&bytes));
    fs::write(&rsp, bytes).map_err(|error| error.to_string())?;
    let mut argv: Vec<OsString> = vec!["-flavor".into(), "link".into()];
    let tool = if use_bald {
        argv.extend([
            "--no-fork".into(),
            "--no-incremental".into(),
            "--cache=0".into(),
        ]);
        &replay.fixture.bald
    } else {
        &replay.fixture.rust_lld
    };
    argv.push(format!("@{}", path_text(&rsp)?).into());
    let (env, removed) = environment(dir)?;
    let limit = remaining()?.min(Duration::from_secs(replay.fixture.arm_timeout_seconds));
    require(
        !limit.is_zero(),
        "The linker sample has no remaining allowance.",
    )?;
    let output = startup_process::run_strict_with_removed(
        replay
            .directory
            .with_file_name("tools")
            .join(&tool.path)
            .as_os_str(),
        &argv,
        &replay.directory,
        &env,
        &removed,
        limit,
        &dir.join("link.log"),
    )?;
    if timed {
        record["elapsedNanoseconds"] = json!(
            u64::try_from(output.elapsed_through_owned_exit.as_nanos())
                .map_err(|_| "Invalid linker sample duration.")?
        );
    }
    record["exitCode"] = json!(output.code);
    record["jobEmpty"] = json!(true);
    record["stdoutBytes"] = json!(output.stdout.len());
    record["stderrBytes"] = json!(output.stderr.len());
    require(
        output.code == 0,
        "The supervised linker exited unsuccessfully.",
    )?;
    remaining()?;
    let (image_bytes, image_hash) = linked_output(&dir.join(IMAGE), false, remaining)?;
    record["imageBytes"] = json!(image_bytes);
    record["imageSha256"] = json!(image_hash);
    if replay
        .fixture
        .arguments
        .iter()
        .any(|part| matches!(part, Argument::Pdb {}))
    {
        let (pdb_bytes, pdb_hash) = linked_output(&dir.join(PDB), true, remaining)?;
        record["pdbBytes"] = json!(pdb_bytes);
        record["pdbSha256"] = json!(pdb_hash);
    }
    remaining()?;
    Ok(())
}

fn start(
    device: Device,
    budget_seconds: u64,
    estimate_seconds: u64,
    retention_seconds: u64,
    reason: String,
    job_started_tick: u64,
) -> Result<Value> {
    let observed_clock = ticks()?;
    let job_power_before = host_cpu::power_snapshot();
    let owner = OwnerStart::from_environment()?;
    let context = context(false)?;
    let host = host(device)?;
    owner.admits_job(
        &context,
        budget_seconds,
        job_started_tick,
        observed_clock,
        &host,
        &job_power_before,
    )?;
    let start = Start {
        run_id: context.run_id.clone(),
        attempt: context.attempt.clone(),
        revision: context.revision.clone(),
        helper_sha256: context.helper_sha256.clone(),
        manifest_sha256: context.manifest_sha256.clone(),
        device,
        started_tick: owner.started_tick,
        frequency: owner.frequency,
        budget_seconds,
        estimate_seconds,
        retention_seconds,
        reason,
        host,
        power_before: owner.power_before,
        job_started_tick,
        job_power_before,
    };
    start.validate()?;
    start.work()?;
    fs::create_dir(&context.root).map_err(|error| error.to_string())?;
    bounded_input::write_pretty_json_new(&context.root.join("start.json"), &start)?;
    Ok(
        json!({"status":"started","directory":context.root,"fixedOrder":["rust-lld","bald","bald","rust-lld"],"start":start}),
    )
}

fn original(context: &Context) -> Result<Start> {
    let path = context.root.join("start.json");
    let start: Start = parse(&bounded_input::read_regular_file(
        &path,
        16 * 1024,
        "Oversized linker clock receipt.",
    )?)?;
    start.validate()?;
    let owner = OwnerStart::from_environment()?;
    require(
        start.run_id == context.run_id
            && start.attempt == context.attempt
            && start.revision == context.revision
            && start.manifest_sha256 == context.manifest_sha256
            && start.helper_sha256 == context.helper_sha256
            && start.run_id == owner.run_id
            && start.revision == owner.revision
            && start.started_tick == owner.started_tick
            && start.frequency == owner.frequency
            && start.budget_seconds == owner.budget_seconds
            && start.host == owner.host
            && start.power_before == owner.power_before,
        "The original CI timing start receipt is foreign.",
    )?;
    require(
        host(start.device)? == start.host,
        "The observed replay host differs from the original host.",
    )?;
    Ok(start)
}

enum DeviceWorkload {
    FinalLink,
    BrokerBuild,
}

enum Measurement {
    FinalLink(Box<Replay>),
    BrokerBuild(Box<broker_build::Build>),
}

impl DeviceWorkload {
    const fn kind(&self) -> &'static str {
        match self {
            Self::FinalLink => "same-input-linker-timing",
            Self::BrokerBuild => broker_build::KIND,
        }
    }

    fn prepare(
        self,
        manifest: &Path,
        context: &Context,
        start: &Start,
        work: &Path,
    ) -> Result<Measurement> {
        match self {
            Self::FinalLink => {
                Replay::prepare(manifest, context, start.budget_seconds / 4, &|| {
                    start.work()
                })
                .map(Box::new)
                .map(Measurement::FinalLink)
            }
            Self::BrokerBuild => broker_build::Build::prepare(manifest, context, start, work)
                .map(Box::new)
                .map(Measurement::BrokerBuild),
        }
    }
}

impl Measurement {
    const fn arm_timeout(&self) -> u64 {
        match self {
            Self::FinalLink(replay) => replay.fixture.arm_timeout_seconds,
            Self::BrokerBuild(build) => build.arm_timeout(),
        }
    }

    const fn setup_allowance(&self) -> u64 {
        match self {
            Self::FinalLink(_) => 0,
            Self::BrokerBuild(build) => build.setup_allowance(),
        }
    }

    fn setup(&self, start: &Start, work: &Path, record: &mut Value) -> Result<()> {
        match self {
            Self::FinalLink(replay) => {
                replay.record_inputs(record);
                Ok(())
            }
            Self::BrokerBuild(build) => build.setup(start, work, record),
        }
    }

    fn sample(
        &mut self,
        start: &Start,
        arm: &Path,
        index: usize,
        use_bald: bool,
        record: &mut Value,
    ) -> Result<()> {
        match self {
            Self::FinalLink(replay) => {
                sample(replay, &|| start.work(), arm, use_bald, true, record)
            }
            Self::BrokerBuild(build) => build.sample(start, arm, index, use_bald, record),
        }
    }

    fn verify_source(&self, start: &Start, work: &Path) -> Result<()> {
        match self {
            Self::FinalLink(_) => Ok(()),
            Self::BrokerBuild(build) => build.verify_source(start, work, "final"),
        }
    }
}

fn run_measurement(context: &Context, manifest: &Path, workload: DeviceWorkload) -> Result<Value> {
    let start = original(context)?;
    let work = context.root.join("work");
    external(&work)?;
    bounded_input::write_new_synced(&context.root.join("replay.started"), b"started\n")?;
    let mut record = json!({"schemaVersion":1,"kind":workload.kind(),"start":start,"arms":[],"defaultQualified":false});
    let mut created_work = false;
    let result = (|| -> Result<()> {
        let expected_power = power(&start.power_before)
            .ok_or("Original AC or Battery Saver observation is unknown.")?;
        fs::create_dir(&work).map_err(|error| error.to_string())?;
        created_work = true;
        let mut measurement = workload.prepare(manifest, context, &start, &work)?;
        let arm_timeout = measurement.arm_timeout();
        let fixed_seconds = 4 * arm_timeout + measurement.setup_allowance();
        require(
            start.estimate_seconds >= fixed_seconds + start.retention_seconds,
            "The predeclared estimate omits part of setup, the fixed arms or retention.",
        )?;
        require(
            start.work()? >= Duration::from_secs(fixed_seconds),
            "The complete fixed ABBA work no longer fits.",
        )?;
        measurement.setup(&start, &work, &mut record)?;
        for (index, use_bald) in ORDER.into_iter().enumerate() {
            let arms_left =
                u64::try_from(ORDER.len() - index).map_err(|error| error.to_string())?;
            require(
                start.work()? >= Duration::from_secs(arms_left * arm_timeout),
                "The remaining fixed linker arms no longer fit.",
            )?;
            let before = host_cpu::power_snapshot();
            let mut arm = json!({"linker":if use_bald { "bald" } else { "rust-lld" },"powerBefore":before,"jobEmpty":null});
            let outcome = if power(&before) == Some(expected_power) {
                measurement.sample(
                    &start,
                    &work.join(format!("arm-{}", index + 1)),
                    index,
                    use_bald,
                    &mut arm,
                )
            } else {
                Err("AC or Battery Saver does not match before the linker arm.".into())
            };
            let after = host_cpu::power_snapshot();
            arm["powerAfter"] = after.clone();
            record["arms"]
                .as_array_mut()
                .ok_or("Missing linker arm inventory.")?
                .push(arm);
            outcome?;
            require(
                power(&after) == Some(expected_power),
                "AC or Battery Saver changed or became unknown during a linker arm.",
            )?;
        }
        measurement.verify_source(&start, &work)
    })();
    let cleanup = if created_work {
        crate::fs_guard::remove_dir_all_with_retry(&work).map_err(|error| error.to_string())
    } else {
        Ok(())
    };
    let after = host_cpu::power_snapshot();
    let power_matches =
        power(&start.power_before).is_some_and(|before| power(&after) == Some(before));
    let within = start.remaining(start.retention_seconds).is_ok();
    let eligible = result.is_ok() && cleanup.is_ok() && power_matches && within;
    record["status"] = json!(if eligible { "captured" } else { "no-go" });
    record["endpointPerformanceEligible"] = json!(eligible);
    record["continuousPowerObserved"] = json!(false);
    record["powerAfterCleanup"] = after;
    record["cleanupSucceeded"] = json!(cleanup.is_ok());
    record["withinAggregateBudgetBeforeRetention"] = json!(within);
    record["error"] = json!(
        result
            .err()
            .or_else(|| cleanup.err())
            .or_else(|| (!power_matches)
                .then(|| "AC or Battery Saver changed or became unknown before retention.".into()))
            .or_else(|| (!within).then(|| {
                "The original work and cleanup allowance closed before retention.".into()
            }))
    );
    bounded_input::write_pretty_json_new(&context.root.join("receipt.json"), &record)?;
    Ok(record)
}

fn preflight(context: &Context, manifest: &Path) -> Result<Value> {
    // Hosted functional validation runs independently of any owner-device clock.
    let began = Instant::now();
    let remaining = || {
        crate::startup_cancel::checkpoint()?;
        Duration::from_secs(600)
            .checked_sub(began.elapsed())
            .filter(|time| !time.is_zero())
            .ok_or_else(|| "Hosted linker preflight allowance expired.".into())
    };
    let work = context.root.join("preflight-work");
    let outputs = context.root.join("preflight-outputs");
    external(&work)?;
    external(&outputs)?;
    bounded_input::write_new_synced(&context.root.join("preflight.started"), b"started\n")?;
    let mut record = json!({"schemaVersion":1,"kind":"hosted-linker-functional-preflight",
        "revision":context.revision,"manifestSha256":context.manifest_sha256,
        "helperSha256":context.helper_sha256,"tools":[],"defaultQualified":false});
    let mut created_work = false;
    let result = (|| -> Result<()> {
        let replay = Replay::prepare(manifest, context, 225, &remaining)?;
        replay.record_inputs(&mut record);
        fs::create_dir(&work).map_err(|error| error.to_string())?;
        created_work = true;
        for (use_bald, name) in [(false, "rust-lld"), (true, "bald")] {
            let mut tool = json!({"linker":name,"jobEmpty":null});
            let outcome = sample(
                &replay,
                &remaining,
                &work.join(name),
                use_bald,
                false,
                &mut tool,
            );
            record["tools"]
                .as_array_mut()
                .ok_or("Missing hosted tool inventory.")?
                .push(tool);
            outcome?;
        }
        fs::create_dir(&outputs).map_err(|error| error.to_string())?;
        for name in ["rust-lld", "bald"] {
            let destination = outputs.join(name);
            fs::create_dir(&destination).map_err(|error| error.to_string())?;
            fs::rename(work.join(name).join(IMAGE), destination.join(IMAGE))
                .map_err(|error| error.to_string())?;
            if replay
                .fixture
                .arguments
                .iter()
                .any(|part| matches!(part, Argument::Pdb {}))
            {
                fs::rename(work.join(name).join(PDB), destination.join(PDB))
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(())
    })();
    let cleanup = if created_work {
        crate::fs_guard::remove_dir_all_with_retry(&work).map_err(|error| error.to_string())
    } else {
        Ok(())
    };
    record["status"] = json!(if result.is_ok() && cleanup.is_ok() {
        "captured"
    } else {
        "no-go"
    });
    record["cleanupSucceeded"] = json!(cleanup.is_ok());
    record["error"] = json!(result.err().or_else(|| cleanup.err()));
    bounded_input::write_pretty_json_new(&context.root.join("preflight.json"), &record)?;
    Ok(record)
}

fn finalize(context: &Context) -> Result<Value> {
    let start = original(context)?;
    let path = context.root.join("receipt.json");
    let bytes =
        bounded_input::read_regular_file(&path, 64 * 1024, "Oversized linker replay receipt.")?;
    let replay: Value = crate::strict_json::decode(&bytes)
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
    require(
        matches!(
            replay["kind"].as_str(),
            Some("same-input-linker-timing" | broker_build::KIND)
        ) && replay["start"] == serde_json::to_value(&start).map_err(|error| error.to_string())?,
        "The completed linker replay receipt is foreign.",
    )?;
    let after = if start.remaining(0).is_ok() {
        host_cpu::power_snapshot()
    } else {
        bonsai_cpu_policy::power::unknown_snapshot()
    };
    let (completed_tick, frequency) = ticks()?;
    let within = start.remaining_at(completed_tick, frequency, 0).is_ok();
    let matched = power(&start.power_before).is_some_and(|before| power(&after) == Some(before));
    let eligible = replay["endpointPerformanceEligible"] == true && within && matched;
    let result = json!({"schemaVersion":1,"kind":"same-input-linker-post-retention", "runId":start.run_id,
        "revision":start.revision,"replayReceiptSha256":identity::sha256(&bytes),
        "ownerStartedTick":start.started_tick,"clockFrequency":start.frequency,"budgetSeconds":start.budget_seconds,
        "completedTick":completed_tick,"powerAfterRetention":after,"powerMatches":matched,
        "withinAggregateBudget":within,"endpointPerformanceEligible":eligible,
        "ownerCompletionRequired":true,"continuousPowerObserved":false,"defaultQualified":false});
    bounded_input::write_pretty_json_new(&context.root.join("finalize.json"), &result)?;
    Ok(result)
}

fn owner_finish(listener_exit_code: Option<i32>) -> Result<Value> {
    require(
        cfg!(target_arch = "aarch64") && variable("GITHUB_ACTIONS") != "true",
        "The owner completion observation must follow CI on native Windows ARM64.",
    )?;
    let owner = OwnerStart::from_environment()?;
    let finalized = (|| -> Result<(String, u64, bool)> {
        let path = owner
            .scratch_root
            .join(format!("Bonsai-LinkerTiming-{}-1", owner.run_id))
            .join("finalize.json");
        external(&path)?;
        let bytes = bounded_input::read_regular_file(
            &path,
            64 * 1024,
            "Oversized linker completion receipt.",
        )?;
        let finalization: Value = parse(&bytes)?;
        let completed_tick = finalization["completedTick"]
            .as_u64()
            .ok_or("The linker completion clock is missing.")?;
        require(
            finalization["schemaVersion"] == 1
                && finalization["kind"] == "same-input-linker-post-retention"
                && finalization["runId"] == owner.run_id
                && finalization["revision"] == owner.revision
                && finalization["ownerStartedTick"] == owner.started_tick
                && finalization["clockFrequency"] == owner.frequency
                && finalization["budgetSeconds"] == owner.budget_seconds
                && completed_tick >= owner.started_tick,
            "The linker completion receipt is foreign.",
        )?;
        Ok((
            identity::sha256(&bytes),
            completed_tick,
            finalization["endpointPerformanceEligible"] == true,
        ))
    })();
    let after = host_cpu::power_snapshot();
    let same_host = host(Device::X2)? == owner.host;
    let (finished_tick, frequency) = ticks()?;
    let within = frequency == owner.frequency
        && time_left(
            owner.started_tick,
            finished_tick,
            frequency,
            owner.budget_seconds,
        )
        .is_ok();
    let matched = power(&owner.power_before).is_some_and(|before| power(&after) == Some(before));
    let completed = finalized
        .as_ref()
        .is_ok_and(|(_, tick, eligible)| *eligible && *tick <= finished_tick);
    let eligible = listener_exit_code == Some(0) && completed && within && matched && same_host;
    Ok(json!({
        "schemaVersion":1, "kind":"same-input-linker-post-runner", "ownerStart":owner,
        "listenerExitCode":listener_exit_code, "finishedTick":finished_tick,
        "powerAfterRunner":after, "powerMatches":matched, "sameHost":same_host,
        "withinAggregateBudget":within, "endpointPerformanceEligible":eligible,
        "finalizationSha256":finalized.as_ref().ok().map(|entry| &entry.0),
        "finalizationError":finalized.err(), "continuousPowerObserved":false, "defaultQualified":false,
    }))
}

pub(super) fn run(value: Value) -> Result<Value> {
    let request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    match request {
        Request::OwnerStart {
            run_id,
            revision,
            budget_seconds,
            scratch_root,
        } => owner_start(run_id, revision, budget_seconds, scratch_root),
        Request::OwnerFinish { listener_exit_code } => owner_finish(listener_exit_code),
        Request::Start {
            device,
            budget_seconds,
            estimate_seconds,
            retention_seconds,
            reason,
            job_started_tick,
        } => start(
            device,
            budget_seconds,
            estimate_seconds,
            retention_seconds,
            reason,
            job_started_tick,
        ),
        Request::Replay { manifest } => {
            run_measurement(&context(false)?, &manifest, DeviceWorkload::FinalLink)
        }
        Request::MeasureBuild { manifest } => {
            run_measurement(&context(false)?, &manifest, DeviceWorkload::BrokerBuild)
        }
        Request::Preflight { manifest } => preflight(&context(true)?, &manifest),
        Request::Finalize {} => finalize(&context(false)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linker_timing_accepts_only_the_reviewed_dispatch_workflow() -> Result<()> {
        let repository = crate::ci_context::repository().ok_or("Missing Runner repository.")?;
        let matches = |reference: &str, workflow_name: &str, hosted| {
            let workflow =
                format!("{repository}/.github/workflows/{workflow_name}.yml@{reference}");
            reviewed_workflow(hosted, |name| match name {
                "GITHUB_REF" => reference.to_owned(),
                "GITHUB_WORKFLOW_REF" => workflow.clone(),
                "GITHUB_REPOSITORY" => repository.to_owned(),
                "GITHUB_ACTIONS" => "true".to_owned(),
                "RUNNER_ARCH" => "ARM64".to_owned(),
                _ => String::new(),
            })
        };
        let branch = "refs/heads/codex/bald-runner-preparation";
        assert!(matches("refs/heads/main", "linker-performance", false));
        assert!(matches("refs/heads/main", "linker-performance", true));
        assert!(matches(branch, "linker-performance", false));
        assert!(!matches(branch, "linker-performance", true));
        assert!(!matches(branch, "sandbox-qualification", false));
        assert!(!matches("refs/heads/main", "sandbox-qualification", false));
        assert!(!matches("refs/heads/other", "linker-performance", false));
        Ok(())
    }

    #[test]
    fn linker_timing_has_one_original_clock_and_a_fixed_order() -> Result<()> {
        let start = Start {
            run_id: "12".into(),
            attempt: "1".into(),
            revision: "a".repeat(40),
            helper_sha256: "b".repeat(64),
            manifest_sha256: "c".repeat(64),
            device: Device::X1,
            started_tick: 4000,
            frequency: 1000,
            budget_seconds: 300,
            estimate_seconds: 150,
            retention_seconds: 30,
            reason: "Four staged samples".into(),
            host: Value::Null,
            power_before: Value::Null,
            job_started_tick: 4500,
            job_power_before: Value::Null,
        };
        start.validate()?;
        assert_eq!(
            start.remaining_at(5000, 1000, 30)?,
            Duration::from_secs(269)
        );
        assert!(start.remaining_at(274000, 1000, 30).is_err());
        assert!(start.remaining_at(5000, 2000, 30).is_err());
        assert_eq!(ORDER, [false, true, true, false]);
        assert!(power(&Value::Null).is_none());
        Ok(())
    }

    #[test]
    fn linker_timing_charges_runner_registration_to_the_original_owner_clock() -> Result<()> {
        let revision = "a".repeat(40);
        let power = bonsai_cpu_policy::power::observed_snapshot(Some(true), false, Some(90));
        let changed_power =
            bonsai_cpu_policy::power::observed_snapshot(Some(false), false, Some(89));
        let owner = OwnerStart {
            run_id: "12".into(),
            revision: revision.clone(),
            started_tick: 4_000,
            frequency: 1_000,
            budget_seconds: 300,
            scratch_root: PathBuf::from(r"C:\Reviewed\X2"),
            host: json!({"processorName":"Snapdragon X2 Elite Extreme"}),
            power_before: power.clone(),
        };
        let context = Context {
            root: PathBuf::new(),
            run_id: "12".into(),
            attempt: "1".into(),
            revision,
            helper_sha256: "b".repeat(64),
            manifest_sha256: "c".repeat(64),
        };
        owner.validate()?;
        owner.admits_job(&context, 300, 70_000, (75_000, 1_000), &owner.host, &power)?;
        let admits = |budget, tick, clock, power| {
            owner.admits_job(&context, budget, tick, clock, &owner.host, power)
        };
        assert!(admits(600, 70_000, (75_000, 1_000), &power).is_err());
        assert!(admits(300, 3_000, (75_000, 1_000), &power).is_err());
        assert!(admits(300, 80_000, (75_000, 1_000), &power).is_err());
        assert!(admits(300, 70_000, (75_000, 2_000), &power).is_err());
        assert!(admits(300, 70_000, (75_000, 1_000), &changed_power).is_err());
        assert!(admits(300, 70_000, (75_000, 1_000), &Value::Null).is_err());
        assert_eq!(
            time_left(4_000, 75_000, 1_000, 300)?,
            Duration::from_secs(229)
        );
        assert!(time_left(4_000, 304_000, 1_000, 300).is_err());
        Ok(())
    }

    #[test]
    fn linker_timing_rejects_shell_arguments_and_unreviewed_paths() -> Result<()> {
        assert_eq!(relative(Path::new("deps/MAIN.OBJ"))?, "deps/main.obj");
        for path in [
            "../outside.obj",
            "a/../b.obj",
            ".",
            "C:/outside.obj",
            "a\\b",
            "%input%",
        ] {
            assert!(relative(Path::new(path)).is_err());
        }
        for flag in [
            "@nested.rsp",
            "/out:C:/elsewhere",
            "/manifestinput:extra",
            "/reproduce:out.tar",
            "--lto-adapter=foo",
        ] {
            assert!(!admitted_flag(flag));
        }
        assert!(admitted_flag("/machine:ARM64"));
        assert_eq!(response(&["a b.obj".into()]).len(), 24);
        Ok(())
    }

    #[test]
    fn linker_timing_normalizes_only_declared_fixture_operands() -> Result<()> {
        let rust_lld = json!({"path":"rust-lld.exe","bytes":1,"sha256":"a".repeat(64)});
        let bald = json!({"path":"bald-pe.exe","bytes":1,"sha256":"b".repeat(64)});
        let fixture = serde_json::from_value(json!({"schemaVersion":1,"revision":"a".repeat(40),
            "captureSha256":"c".repeat(64),"compatibilityReceiptSha256":"d".repeat(64),
            "inputs":[{"path":"input.obj","bytes":1,"sha256":"e".repeat(64)}],
            "arguments":[{"kind":"flag","value":"/machine:ARM64"},
                {"kind":"flag","value":"/nodefaultlib"},{"kind":"input","path":"input.obj"},
                {"kind":"output"}],"rustLld":rust_lld,"bald":bald,"armTimeoutSeconds":30}))
        .map_err(|error| error.to_string())?;
        let mut replay = Replay {
            fixture,
            directory: PathBuf::from("fixture"),
            files: BTreeSet::from(["input.obj".into()]),
            _guards: Vec::new(),
        };
        assert_eq!(replay.arguments(Path::new("output"))?.len(), 4);
        replay.files.insert("unreferenced.lib".into());
        assert!(replay.arguments(Path::new("output")).is_err());
        assert!(serde_json::from_value::<Request>(json!({"operation":"finalize"})).is_ok());
        assert!(
            serde_json::from_value::<Request>(json!({"operation":"finalize","manifest":"unbound"}))
                .is_err()
        );
        Ok(())
    }
}
