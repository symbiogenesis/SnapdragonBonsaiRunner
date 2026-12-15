//! Model-free native host and tool inventory with explicit observation sources.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bonsai_artifacts::validate_external_path;
use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::pe_format::{MACHINE_ARM64, PeProbeError, read_pe_machine};
use crate::startup_process::ProcessOutput;

const PRISM_INFERENCE_LOCK: &str = include_str!("../../../config/prism-inference.lock.json");
const BIOS_SOURCE: &str = "HKLM/HARDWARE/DESCRIPTION/System/BIOS";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    data_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
    #[serde(default)]
    native_graphics: bool,
}

fn pe_architecture(
    reader: &mut (impl std::io::Read + std::io::Seek + ?Sized),
    length: u64,
) -> crate::Result<&'static str> {
    let machine = read_pe_machine(reader, length).map_err(|error| match error {
        PeProbeError::DosRead(error) | PeProbeError::Io(error) => error.to_string(),
        PeProbeError::DosSignature | PeProbeError::Offset => {
            "Invalid native executable header.".into()
        }
        PeProbeError::PeSignature => "Invalid PE signature.".into(),
    })?;
    Ok(match machine {
        MACHINE_ARM64 => "Arm64",
        0xa641 => "Arm64EC",
        0xa64e => "Arm64X",
        0x8664 => "X64",
        0x014c => "X86",
        _ => "unknown",
    })
}

fn architecture(path: &Path) -> crate::Result<&'static str> {
    let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    pe_architecture(&mut file, length)
}

fn program_directories() -> Vec<PathBuf> {
    ["ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .collect()
}

fn visual_studio_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for directory in program_directories() {
        let Ok(years) = fs::read_dir(directory.join("Microsoft Visual Studio")) else {
            continue;
        };
        for year in years.take(32).filter_map(Result::ok) {
            let Ok(editions) = fs::read_dir(year.path()) else {
                continue;
            };
            for edition in editions.take(16).filter_map(Result::ok) {
                if edition.path().join("Common7").is_dir() {
                    roots.push(edition.path());
                }
            }
        }
    }
    roots
}

fn bundled_linker(rustc: &Path) -> Option<PathBuf> {
    crate::hexagon_tools::pinned_linker(rustc)
        .ok()
        .filter(|path| path.is_file())
}

fn find_tool(executable: &str, visual_studio: &[PathBuf]) -> Option<PathBuf> {
    if executable == "rust-lld.exe" {
        // The linker follows Runner's pinned native compiler, not whichever
        // LLVM/MSVC tool happens to be on PATH or in Visual Studio.
        return crate::hexagon_tools::pinned_rustc()
            .ok()
            .as_deref()
            .and_then(bundled_linker);
    }
    if let Ok(path) = crate::startup_process::resolve(OsStr::new(executable)) {
        return Some(path);
    }
    let relative = match executable {
        "git.exe" => "Git/cmd/git.exe",
        _ => "",
    };
    if !relative.is_empty()
        && let Some(path) = program_directories()
            .iter()
            .map(|root| root.join(relative))
            .find(|path| path.is_file())
    {
        return Some(path);
    }
    for root in visual_studio {
        if executable == "git.exe" {
            let path = root.join("Common7/IDE/CommonExtensions/Microsoft/TeamFoundation/Team Explorer/Git/cmd/git.exe");
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn version_arguments(executable: &str) -> Vec<OsString> {
    if executable == "rust-lld.exe" {
        vec!["-flavor".into(), "link".into(), "--version".into()]
    } else {
        vec!["--version".into()]
    }
}

fn bounded_version_line(output: &ProcessOutput) -> Option<String> {
    (output.code == 0)
        .then(|| {
            output
                .stdout
                .lines()
                .chain(output.stderr.lines())
                .find(|line| !line.trim().is_empty())
                .map(|version| version.chars().take(1024).collect::<String>())
        })
        .flatten()
}

fn probe_tool_with_args(
    name: &str,
    path: &Path,
    args: &[OsString],
    log_name: &str,
    working: &Path,
    deadline: Instant,
) -> Value {
    let remaining = deadline
        .saturating_duration_since(Instant::now())
        .min(Duration::from_secs(10));
    let output = if remaining.is_zero() {
        None
    } else {
        crate::startup_process::run(
            path.as_os_str(),
            args,
            working,
            &BTreeMap::new(),
            remaining,
            &working.join(format!("{log_name}.log")),
        )
        .ok()
    };
    let version = output.as_ref().and_then(bounded_version_line);
    json!({"Name": name, "Present": true, "Path": path,
        "Architecture": architecture(path).unwrap_or("unknown"), "Version": version,
        "VersionStatus": if version.is_some() { "reported" } else { "command-failed" }})
}

fn tool(
    name: &str,
    executable: &str,
    visual_studio: &[PathBuf],
    working: &Path,
    deadline: Instant,
) -> Value {
    let Some(path) = find_tool(executable, visual_studio) else {
        return json!({"Name": name, "Present": false, "Path": null,
            "Architecture": null, "Version": null, "VersionStatus": "not-found"});
    };
    probe_tool_with_args(
        name,
        &path,
        &version_arguments(executable),
        executable,
        working,
        deadline,
    )
}

#[cfg(windows)]
fn memory() -> Value {
    bonsai_windows_process::memory_status().map_or_else(
        |_| json!({"status": "unknown", "source": "GlobalMemoryStatusEx"}),
        |memory| {
            json!({"status": "observed", "source": "GlobalMemoryStatusEx",
            "installed_physical_bytes": memory.installed_physical_bytes,
            "usable_physical_bytes": memory.total_physical_bytes,
            "available_physical_bytes": memory.available_physical_bytes,
            "effective_commit_limit_bytes": memory.commit_limit_bytes,
            "available_commit_bytes": memory.available_commit_bytes,
            "commit_scope": "current-process-or-system-limit-whichever-is-smaller"})
        },
    )
}

#[cfg(any(windows, test))]
fn driver_date(value: &str) -> Option<String> {
    let parts: Vec<_> = value.split(['-', '/']).collect();
    if parts.len() != 3 {
        return None;
    }
    let month = parts[0].parse::<u32>().ok()?;
    let day = parts[1].parse::<u32>().ok()?;
    let year = parts[2].parse::<u32>().ok()?;
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(400) || year.is_multiple_of(4) && !year.is_multiple_of(100) => 29,
        2 => 28,
        _ => return None,
    };
    (year > 0 && year < 10_000 && day > 0 && day <= days)
        .then(|| format!("{year:04}-{month:02}-{day:02}T00:00:00.0000000Z"))
}

fn devices(class: &str) -> Value {
    #[cfg(windows)]
    if let Ok(devices) = bonsai_windows_process::device_inventory(class) {
        return json!({"Status": "observed", "Source": "SetupAPI;device driver registry metadata", "Devices": devices.iter().map(|device|
            json!({"Name": device.name, "DeviceName": device.name,
                "Manufacturer": device.manufacturer, "AdapterCompatibility": device.manufacturer,
                "DriverVersion": device.driver_version,
                "DriverDate": device.driver_date.as_deref().and_then(driver_date),
                "RegistryDriverDate": device.driver_date, "InfName": device.inf_name, "IsSigned": null}))
            .collect::<Vec<_>>()});
    }
    json!({"Status": "unknown", "Class": class, "Source": "SetupAPI;device driver registry metadata", "Devices": null})
}

fn computer() -> Value {
    #[cfg(windows)]
    if let Ok(identity) = bonsai_windows_process::computer_identity() {
        return json!({"Manufacturer": identity.manufacturer, "Model": identity.model,
            "Source": BIOS_SOURCE});
    }
    Value::Null
}

struct FirmwareFields {
    bios_vendor: Option<String>,
    bios_version: Option<String>,
    bios_release_date: Option<String>,
    system_version: Option<String>,
    baseboard_product: Option<String>,
}

fn firmware_json(observed: Option<&FirmwareFields>) -> Value {
    match observed {
        Some(fields) => json!({
            "status": "observed",
            "source": BIOS_SOURCE,
            "bios_vendor": fields.bios_vendor,
            "bios_version": fields.bios_version,
            "bios_release_date": fields.bios_release_date,
            "system_version": fields.system_version,
            "baseboard_product": fields.baseboard_product,
            "serials_omitted": true,
        }),
        None => json!({
            "status": "unknown",
            "source": BIOS_SOURCE,
            "bios_vendor": null,
            "bios_version": null,
            "bios_release_date": null,
            "system_version": null,
            "baseboard_product": null,
            "serials_omitted": true,
        }),
    }
}

fn firmware() -> Value {
    #[cfg(windows)]
    if let Ok(identity) = bonsai_windows_process::firmware_identity() {
        return firmware_json(Some(&FirmwareFields {
            bios_vendor: identity.bios_vendor,
            bios_version: identity.bios_version,
            bios_release_date: identity.bios_release_date,
            system_version: identity.system_version,
            baseboard_product: identity.baseboard_product,
        }));
    }
    firmware_json(None)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeLock {
    version: String,
    commit: String,
    release: String,
    target: String,
    files: Vec<RuntimeLockFile>,
}

#[derive(Deserialize)]
struct RuntimeLockFile {
    name: String,
    bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeDirState {
    Present,
    Missing,
    RedirectedOrInvalid,
}

fn check_runtime_directory(data_path: &Path, commit: &str, target: &str) -> RuntimeDirState {
    let mut current = data_path.to_path_buf();
    for segment in ["inference", commit, target] {
        current.push(segment);
        match fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if bonsai_artifacts::is_redirect(&metadata) || !metadata.is_dir() {
                    return RuntimeDirState::RedirectedOrInvalid;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return RuntimeDirState::Missing;
            }
            Err(_) => return RuntimeDirState::RedirectedOrInvalid,
        }
    }
    RuntimeDirState::Present
}

fn inspect_runtime_file(directory: &Path, entry: &RuntimeLockFile) -> (Value, bool, bool) {
    let path = directory.join(&entry.name);
    let is_exe = Path::new(&entry.name)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"));
    let Ok(metadata) = fs::symlink_metadata(&path) else {
        return (
            json!({
                "name": entry.name,
                "present": false,
                "redirected": false,
                "expectedBytes": entry.bytes,
                "actualBytes": null,
                "bytesMatch": false,
                "expectedArm64Pe": is_exe,
                "architecture": null,
                "arm64Pe": if is_exe { json!(false) } else { Value::Null },
                "matched": false,
            }),
            false,
            false,
        );
    };
    if bonsai_artifacts::is_redirect(&metadata) || !metadata.is_file() {
        return (
            json!({
                "name": entry.name,
                "present": false,
                "redirected": bonsai_artifacts::is_redirect(&metadata),
                "expectedBytes": entry.bytes,
                "actualBytes": null,
                "bytesMatch": false,
                "expectedArm64Pe": is_exe,
                "architecture": null,
                "arm64Pe": if is_exe { json!(false) } else { Value::Null },
                "matched": false,
            }),
            false,
            false,
        );
    }
    let actual_bytes = metadata.len();
    let bytes_match = actual_bytes == entry.bytes;
    let (architecture, arm64_pe) = if is_exe {
        let detected = crate::bounded_input::open_regular_file(&path)
            .and_then(|mut file| {
                let length = file.metadata().map_err(|error| error.to_string())?.len();
                pe_architecture(&mut file, length)
            })
            .ok();
        let is_arm64 = detected == Some("Arm64");
        (detected.map_or(Value::Null, Value::from), json!(is_arm64))
    } else {
        (Value::Null, Value::Null)
    };
    let matched = bytes_match && (!is_exe || arm64_pe == true);
    (
        json!({
            "name": entry.name,
            "present": true,
            "redirected": false,
            "expectedBytes": entry.bytes,
            "actualBytes": actual_bytes,
            "bytesMatch": bytes_match,
            "expectedArm64Pe": is_exe,
            "architecture": architecture,
            "arm64Pe": arm64_pe,
            "matched": matched,
        }),
        true,
        matched,
    )
}

fn pinned_runtime_inventory(data_path: Option<&Path>) -> crate::Result<Value> {
    let lock: RuntimeLock =
        serde_json::from_str(PRISM_INFERENCE_LOCK).map_err(|error| error.to_string())?;
    let expected_count = lock.files.len();
    let Some(data_path) = data_path else {
        return Ok(json!({
            "status": "not-selected",
            "source": "config/prism-inference.lock.json",
            "version": lock.version,
            "commit": lock.commit,
            "release": lock.release,
            "target": lock.target,
            "expectedFileCount": expected_count,
            "presentFileCount": 0,
            "matchedFileCount": 0,
            "directory": null,
            "directoryRedirected": false,
            "files": null,
            "digestsVerified": false,
            "executionProbed": false,
        }));
    };
    let runtime_dir = data_path
        .join("inference")
        .join(&lock.commit)
        .join(&lock.target);
    let dir_state = check_runtime_directory(data_path, &lock.commit, &lock.target);
    let (status, present_count, matched_count, inspected_files, redirected) = match dir_state {
        RuntimeDirState::Present => {
            let mut present_count = 0_usize;
            let mut matched_count = 0_usize;
            let mut inspected = Vec::with_capacity(expected_count);
            for entry in &lock.files {
                let (record, present, matched) = inspect_runtime_file(&runtime_dir, entry);
                if present {
                    present_count += 1;
                }
                if matched {
                    matched_count += 1;
                }
                inspected.push(record);
            }
            let status = if expected_count > 0 && matched_count == expected_count {
                "observed"
            } else if present_count > 0 {
                "partial"
            } else {
                "missing"
            };
            (status, present_count, matched_count, inspected, false)
        }
        RuntimeDirState::Missing => ("missing", 0, 0, Vec::new(), false),
        RuntimeDirState::RedirectedOrInvalid => ("missing", 0, 0, Vec::new(), true),
    };
    Ok(json!({
        "status": status,
        "source": "config/prism-inference.lock.json",
        "version": lock.version,
        "commit": lock.commit,
        "release": lock.release,
        "target": lock.target,
        "expectedFileCount": expected_count,
        "presentFileCount": present_count,
        "matchedFileCount": matched_count,
        "directory": runtime_dir,
        "directoryRedirected": redirected,
        "files": inspected_files,
        "digestsVerified": false,
        "executionProbed": false,
    }))
}

fn sandbox_offline_available() -> Option<bool> {
    #[cfg(windows)]
    {
        Some(bonsai_windows_process::native_sandbox_offline_available().is_ok())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

fn signed_backend_readiness_with(
    sandbox_offline: Option<bool>,
    native_graphics: bool,
    gpu: &Value,
    device_inventory: &Value,
) -> Value {
    let sandbox_status = match sandbox_offline {
        Some(true) => "observed",
        Some(false) => "unavailable",
        None => "unknown",
    };
    let vulkan_status = if !native_graphics {
        "not-selected"
    } else if gpu["status"] == "observed" {
        "observed"
    } else {
        "unknown"
    };
    let accelerator = &device_inventory["ComputeAccelerator"];
    let hexagon_presence = if accelerator["Status"] == "observed"
        && accelerator["Devices"]
            .as_array()
            .is_some_and(|devices| !devices.is_empty())
    {
        "observed"
    } else {
        "unknown"
    };
    json!({
        "sandboxOffline": {
            "status": sandbox_status,
            "available": sandbox_offline,
            "source": "bonsai_windows_process::native_sandbox_offline_available",
        },
        "vulkan": {
            "backend_ready": false,
            "status": vulkan_status,
            "driver_signature": "unknown",
            "source": "NativeGpuObservations",
        },
        "hexagon": {
            "backend_ready": false,
            "driver_presence": hexagon_presence,
            "signed_package": "unverified",
            "dsp_vtcm": "unverified",
            "source": "NativeDeviceObservations.ComputeAccelerator",
        },
    })
}

fn signed_backend_readiness(native_graphics: bool, gpu: &Value, device_inventory: &Value) -> Value {
    signed_backend_readiness_with(
        sandbox_offline_available(),
        native_graphics,
        gpu,
        device_inventory,
    )
}

#[cfg(not(windows))]
fn memory() -> Value {
    json!({"status": "unknown", "source": "GlobalMemoryStatusEx"})
}

fn capabilities(cpu: &Value, memory: &Value, device_inventory: &Value) -> crate::Result<Value> {
    let host = &cpu["host_identity"];
    let topology = &cpu["topology"];
    let version = host["windows_version"].as_array();
    let host_observed = host["status"] == "observed";
    let architecture = if host_observed {
        json!("arm64")
    } else {
        Value::Null
    };
    let version_text = version.map(|parts| format!("{}.{}.{}", parts[0], parts[1], parts[2]));
    let build = version.and_then(|parts| parts.get(2)).map(Value::to_string);
    let cpu_observed = host_observed && cpu["status"] == "observed";
    let processors = if cpu_observed {
        json!([{
            "Name": host["processor_name"], "Manufacturer": host["vendor_identifier"],
            "NumberOfCores": topology["physical_cores"], "NumberOfLogicalProcessors": topology["logical_processors"]
        }])
    } else {
        json!([])
    };
    let mut projected = crate::host_capabilities::run(&json!({"operation": "project", "facts": {
        "OsArchitecture": architecture, "ProcessArchitecture": std::env::consts::ARCH.replace("aarch64", "arm64"),
        "OperatingSystem": {"Version": version_text, "BuildNumber": build,
            "TotalVisibleMemorySize": memory["usable_physical_bytes"].as_u64().map(|bytes| bytes / 1024)},
        "Processors": processors, "Graphics": device_inventory["Display"]["Devices"],
        "NpuDrivers": device_inventory["ComputeAccelerator"]["Devices"],
        "Computer": {"TotalPhysicalMemory": memory["installed_physical_bytes"]},
        "Memory": {"AvailableBytes": memory["available_physical_bytes"]},
        "Isa": {"AdvSimd": cpu["isa"]["advsimd"], "DotProd": cpu["isa"]["dotprod"]},
        "Probes": {"OperatingSystem": host_observed, "Computer": !memory["installed_physical_bytes"].is_null(),
            "Processors": cpu_observed, "Graphics": device_inventory["Display"]["Status"] == "observed",
            "NpuDrivers": device_inventory["ComputeAccelerator"]["Status"] == "observed",
            "Memory": memory["status"] == "observed", "Isa": cpu["isa"]["status"] == "observed"}
    }}))?;
    projected["operating_system"]["source"] = json!("RtlGetVersion;native-process-architecture");
    projected["process"]["source"] = json!("Rust compiled target architecture");
    projected["cpu"]["source"] = json!("CPU registry identity;GetSystemCpuSetInformation");
    projected["cpu"]["isa"]["source"] = json!("IsProcessorFeaturePresent");
    projected["memory"]["source"] = json!(
        "GlobalMemoryStatusEx;GetPhysicallyInstalledSystemMemory;system-wide committed usage unavailable"
    );
    projected["gpu"]["source"] = json!("SetupAPI;device driver registry metadata");
    projected["npu"]["source"] =
        json!("SetupAPI;device driver registry metadata;signature unavailable");
    Ok(projected)
}

fn snapdragon_sku_observation(cpu: &Value) -> Value {
    let host = &cpu["host_identity"];
    let sku = if host["status"] == "observed" {
        host["processor_name"]
            .as_str()
            .and_then(SnapdragonFamily::observed_processor_sku)
    } else {
        None
    };
    json!({
        "status": if sku.is_some() { "observed" } else { "unknown" },
        "source": "NativeCpuObservations.host_identity.processor_name",
        "sku": sku,
        "independently_verified": false
    })
}

/// Collect native CPU/memory observations and bounded tool versions without setup.
///
/// `nativeGraphics` explicitly requests the separately owned Vulkan/OpenCL probes.
/// Unavailable manufacturer, driver-signature and physical-memory observations stay
/// unknown. Optional report publication uses create-new external storage.
///
/// # Errors
/// Rejects malformed requests, unsafe storage, existing outputs, failed report
/// publication and unsupported capability observations. Never loads a model.
pub fn run(value: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    if let Some(data) = &request.data_path {
        validate_external_path(data).map_err(|error| error.to_string())?;
        if !data.is_dir() {
            return Err("DataPath must name an existing external directory.".into());
        }
    }
    if let Some(output) = &request.output_path {
        validate_external_path(output).map_err(|error| error.to_string())?;
        if output.exists() || output.parent().is_none_or(|parent| !parent.is_dir()) {
            return Err("OutputPath must name a new external file with an existing parent.".into());
        }
    }
    let started = Instant::now();
    let deadline = started + Duration::from_secs(90);
    let mut working_guard = crate::fs_guard::TempDirGuard::staging("Doctor")?;
    let working = working_guard.as_ref().to_path_buf();
    let cpu = crate::host_cpu::run(&json!({}))?;
    let memory = memory();
    let device_inventory =
        json!({"Display": devices("Display"), "ComputeAccelerator": devices("ComputeAccelerator")});
    let capabilities = capabilities(&cpu, &memory, &device_inventory)?;
    let snapdragon_sku = snapdragon_sku_observation(&cpu);
    let identity = crate::host_capabilities::run(
        &json!({"operation": "identity", "capabilities": capabilities}),
    )?;
    let visual_studio = visual_studio_roots();
    let tools: Vec<_> = [
        ("Git", "git.exe"),
        ("Bundled Rust LLD", "rust-lld.exe"),
        ("Rust", "rustc.exe"),
        ("Cargo", "cargo.exe"),
        ("PowerShell", "pwsh.exe"),
    ]
    .into_iter()
    .map(|(name, executable)| tool(name, executable, &visual_studio, &working, deadline))
    .collect();
    let gpu = if request.native_graphics {
        crate::host_gpu::run(&json!({}))?
    } else {
        Value::Null
    };
    let opencl = if request.native_graphics {
        crate::host_opencl::run(&json!({}))?
    } else {
        Value::Null
    };
    let firmware_info = firmware();
    let pinned_runtime = pinned_runtime_inventory(request.data_path.as_deref())?;
    let signed_readiness =
        signed_backend_readiness(request.native_graphics, &gpu, &device_inventory);
    #[cfg(windows)]
    let available_disk = request
        .data_path
        .as_ref()
        .and_then(|path| bonsai_windows_process::available_disk_bytes(path).ok());
    #[cfg(not(windows))]
    let available_disk: Option<u64> = None;
    let mut gaps = vec![
        "Device/driver names are observations; driver signatures, system-wide committed usage and backend readiness remain unverified.",
    ];
    if tools
        .iter()
        .any(|tool| tool["Present"] != true || tool["VersionStatus"] != "reported")
    {
        gaps.push("Some tools or versions are unavailable; no dependency was installed.");
    }
    if !request.native_graphics {
        gaps.push("Native graphics probes were not selected.");
    }
    let report = json!({"SchemaVersion": 2, "Kind": "runner-native-doctor", "Capabilities": capabilities,
        "OperatingSystem": capabilities["operating_system"], "Runtime": {
            "ProcessArchitecture": capabilities["process"]["architecture"],
            "IsNativeProcess": capabilities["process"]["is_native"], "Implementation": "native Rust"},
        "Processors": capabilities["cpu"]["identities"], "Graphics": capabilities["gpu"]["devices"],
        "NativeCpuObservations": cpu, "NativeGpuObservations": gpu, "NativeOpenClObservations": opencl,
        "SnapdragonSkuObservation": snapdragon_sku,
        "Memory": memory, "Computer": computer(), "Firmware": firmware_info,
        "NativeDeviceObservations": device_inventory,
        "PinnedRuntimeInventory": pinned_runtime,
        "SignedBackendReadiness": signed_readiness,
        "CpuCompatibilityIdentity": identity, "Tools": tools,
        "Storage": {"Selected": request.data_path.is_some(), "Path": request.data_path, "AvailableBytes": available_disk},
        "EvidenceDirectory": working, "ElapsedMilliseconds": started.elapsed().as_millis(), "Gaps": gaps,
        "Qualification": "Inventory only; engine correctness, backend readiness, performance and daily security remain unqualified."});
    finalize_report(working_guard, request.output_path.as_deref(), report)
}

fn finalize_report(
    mut working_guard: crate::fs_guard::TempDirGuard,
    output_path: Option<&Path>,
    report: Value,
) -> crate::Result<Value> {
    if let Some(path) = output_path {
        crate::bounded_input::write_pretty_json_new(path, &report)?;
    }
    working_guard.disarm();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_reports_only_the_bundled_coff_linker_for_the_pinned_compiler() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("Bonsai-DoctorLinker")?;
        let compiler = root.join("bin/rustc.exe");
        fs::create_dir_all(root.join("bin")).map_err(|error| error.to_string())?;
        fs::write(root.join("bin/link.exe"), b"unrelated linker")
            .map_err(|error| error.to_string())?;
        fs::write(root.join("bin/rust-lld.exe"), b"wrong LLD location")
            .map_err(|error| error.to_string())?;
        assert!(bundled_linker(&compiler).is_none());
        let linker = root.join("lib/rustlib/aarch64-pc-windows-msvc/bin/rust-lld.exe");
        fs::create_dir_all(root.join("lib/rustlib/aarch64-pc-windows-msvc/bin"))
            .map_err(|error| error.to_string())?;
        fs::write(&linker, b"pinned bundled LLD").map_err(|error| error.to_string())?;
        assert_eq!(bundled_linker(&compiler), Some(linker));
        assert_eq!(
            version_arguments("rust-lld.exe"),
            ["-flavor", "link", "--version"].map(OsString::from)
        );
        Ok(())
    }

    #[test]
    fn doctor_sku_label_requires_an_observed_registry_identity() {
        let mut cpu = json!({"host_identity": {
            "status": "observed", "processor_name": "Snapdragon X2 Elite Extreme - X2E94100"
        }});
        let result = snapdragon_sku_observation(&cpu);
        assert_eq!(result["status"], "observed");
        assert_eq!(result["sku"], "X2E-94-100");
        assert_eq!(result["independently_verified"], false);

        cpu["host_identity"]["status"] = json!("unknown");
        let result = snapdragon_sku_observation(&cpu);
        assert_eq!(result["status"], "unknown");
        assert!(result["sku"].is_null());
        assert_eq!(result["independently_verified"], false);
    }

    #[test]
    fn native_driver_dates_reject_invalid_calendar_values_and_keep_utc_transport_form() {
        assert_eq!(
            driver_date("2-29-2024").as_deref(),
            Some("2024-02-29T00:00:00.0000000Z")
        );
        for invalid in [
            "2-29-2025",
            "13-1-2026",
            "0-0-0",
            "1-1-10000",
            "2026-01-01",
            "arbitrary",
        ] {
            assert!(driver_date(invalid).is_none());
        }
    }

    #[test]
    fn doctor_does_not_invent_cpu_or_commit_identity_from_missing_observations() -> crate::Result<()>
    {
        let result = capabilities(
            &json!({"status": "unknown"}),
            &json!({"status": "unknown"}),
            &json!({}),
        )?;
        assert_eq!(result["cpu"]["status"], "unknown");
        assert!(
            result["cpu"]["identities"]
                .as_array()
                .is_some_and(Vec::is_empty)
        );
        assert!(result["memory"]["committed_bytes"].is_null());
        assert_eq!(result["npu"]["status"], "unknown");
        Ok(())
    }

    #[test]
    fn doctor_native_identity_preserves_cpu_counts_and_known_sources() -> crate::Result<()> {
        let result = capabilities(
            &json!({"status": "observed", "host_identity": {
            "status": "observed", "processor_name": "Snapdragon X2", "vendor_identifier": "Qualcomm",
            "windows_version": [10, 0, 26300]}, "topology": {"physical_cores": 18, "logical_processors": 18},
            "isa": {"status": "observed", "advsimd": true, "dotprod": true}}),
            &json!({"status": "observed", "usable_physical_bytes": 68_719_476_736_u64, "available_physical_bytes": 42_949_672_960_u64}),
            &json!({}),
        )?;
        assert_eq!(result["cpu"]["identities"][0]["physical_cores"], 18);
        assert_eq!(result["operating_system"]["version"], "10.0.26300");
        assert_eq!(
            result["memory"]["usable_physical_bytes"],
            68_719_476_736_u64
        );
        assert!(result["memory"]["reported_total_physical_bytes"].is_null());
        Ok(())
    }

    #[test]
    fn doctor_rejects_existing_report_before_any_probe() -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-DoctorOutput-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let path = root.join("report.json");
        fs::write(&path, b"existing report").map_err(|error| error.to_string())?;
        assert!(run(json!({"outputPath": path})).is_err());
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"existing report"
        );
        fs::remove_file(path).map_err(|error| error.to_string())?;
        fs::remove_dir(root).map_err(|error| error.to_string())
    }

    #[test]
    fn doctor_firmware_and_signed_backend_readiness_stay_fail_closed() {
        let missing_fw = firmware_json(None);
        assert_eq!(missing_fw["status"], "unknown");
        assert_eq!(missing_fw["source"], BIOS_SOURCE);
        assert_eq!(missing_fw["serials_omitted"], true);
        assert!(missing_fw["bios_vendor"].is_null());
        assert!(missing_fw["bios_version"].is_null());
        assert!(missing_fw["bios_release_date"].is_null());
        assert!(missing_fw["system_version"].is_null());
        assert!(missing_fw["baseboard_product"].is_null());

        let observed_fw = firmware_json(Some(&FirmwareFields {
            bios_vendor: Some("Qualcomm".into()),
            bios_version: Some("1.0".into()),
            bios_release_date: None,
            system_version: Some("X2".into()),
            baseboard_product: None,
        }));
        assert_eq!(observed_fw["status"], "observed");
        assert_eq!(observed_fw["source"], BIOS_SOURCE);
        assert_eq!(observed_fw["serials_omitted"], true);
        assert_eq!(observed_fw["bios_vendor"], "Qualcomm");
        assert_eq!(observed_fw["bios_version"], "1.0");
        assert!(observed_fw["bios_release_date"].is_null());
        assert_eq!(observed_fw["system_version"], "X2");
        assert!(observed_fw["baseboard_product"].is_null());

        let unselected = signed_backend_readiness_with(
            Some(false),
            false,
            &Value::Null,
            &json!({"ComputeAccelerator": {"Status": "unknown", "Devices": null}}),
        );
        assert_eq!(unselected["sandboxOffline"]["status"], "unavailable");
        assert_eq!(unselected["sandboxOffline"]["available"], false);
        assert_eq!(unselected["vulkan"]["backend_ready"], false);
        assert_eq!(unselected["vulkan"]["status"], "not-selected");
        assert_eq!(unselected["vulkan"]["driver_signature"], "unknown");
        assert_eq!(unselected["hexagon"]["backend_ready"], false);
        assert_eq!(unselected["hexagon"]["driver_presence"], "unknown");
        assert_eq!(unselected["hexagon"]["signed_package"], "unverified");
        assert_eq!(unselected["hexagon"]["dsp_vtcm"], "unverified");

        let observed = signed_backend_readiness_with(
            Some(true),
            true,
            &json!({"status": "observed"}),
            &json!({"ComputeAccelerator": {"Status": "observed", "Devices": [{"Name": "Qualcomm Hexagon NPU"}]}}),
        );
        assert_eq!(observed["sandboxOffline"]["status"], "observed");
        assert_eq!(observed["sandboxOffline"]["available"], true);
        assert_eq!(observed["vulkan"]["backend_ready"], false);
        assert_eq!(observed["vulkan"]["status"], "observed");
        assert_eq!(observed["vulkan"]["driver_signature"], "unknown");
        assert_eq!(observed["hexagon"]["backend_ready"], false);
        assert_eq!(observed["hexagon"]["driver_presence"], "observed");
        assert_eq!(observed["hexagon"]["signed_package"], "unverified");
        assert_eq!(observed["hexagon"]["dsp_vtcm"], "unverified");

        let unknown_platform = signed_backend_readiness_with(
            None,
            true,
            &json!({"status": "unknown"}),
            &json!({"ComputeAccelerator": {"Status": "observed", "Devices": []}}),
        );
        assert_eq!(unknown_platform["sandboxOffline"]["status"], "unknown");
        assert!(unknown_platform["sandboxOffline"]["available"].is_null());
        assert_eq!(unknown_platform["vulkan"]["backend_ready"], false);
        assert_eq!(unknown_platform["vulkan"]["status"], "unknown");
        assert_eq!(unknown_platform["hexagon"]["backend_ready"], false);
        assert_eq!(unknown_platform["hexagon"]["driver_presence"], "unknown");
    }

    fn write_pe_fixture(path: &Path, total_bytes: u64, machine: u16) -> crate::Result<()> {
        let mut header = [0_u8; 134];
        header[0] = b'M';
        header[1] = b'Z';
        header[60..64].copy_from_slice(&128_u32.to_le_bytes());
        header[128..132].copy_from_slice(&[b'P', b'E', 0, 0]);
        header[132..134].copy_from_slice(&machine.to_le_bytes());
        let mut file = fs::File::create(path).map_err(|error| error.to_string())?;
        std::io::Write::write_all(&mut file, &header).map_err(|error| error.to_string())?;
        file.set_len(total_bytes).map_err(|error| error.to_string())
    }

    #[test]
    fn doctor_pinned_runtime_inventory_checks_unselected_missing_and_staged_files()
    -> crate::Result<()> {
        let lock: RuntimeLock =
            serde_json::from_str(PRISM_INFERENCE_LOCK).map_err(|error| error.to_string())?;

        let unselected = pinned_runtime_inventory(None)?;
        assert_eq!(unselected["status"], "not-selected");
        assert_eq!(unselected["version"], lock.version);
        assert_eq!(unselected["commit"], lock.commit);
        assert_eq!(unselected["release"], lock.release);
        assert_eq!(unselected["target"], lock.target);
        assert_eq!(unselected["expectedFileCount"], lock.files.len());
        assert!(unselected["directory"].is_null());

        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DoctorRuntime")?;
        let missing = pinned_runtime_inventory(Some(&scratch))?;
        assert_eq!(missing["status"], "missing");
        assert_eq!(missing["presentFileCount"], 0);
        assert_eq!(missing["matchedFileCount"], 0);

        let runtime_dir = scratch
            .join("inference")
            .join(&lock.commit)
            .join(&lock.target);
        fs::create_dir_all(&runtime_dir).map_err(|error| error.to_string())?;

        let first = lock.files.first().ok_or("Empty runtime lock inventory.")?;
        if first.name.ends_with(".exe") {
            write_pe_fixture(&runtime_dir.join(&first.name), first.bytes, MACHINE_ARM64)?;
        } else {
            let file = fs::File::create(runtime_dir.join(&first.name))
                .map_err(|error| error.to_string())?;
            file.set_len(first.bytes)
                .map_err(|error| error.to_string())?;
        }
        let partial = pinned_runtime_inventory(Some(&scratch))?;
        assert_eq!(partial["status"], "partial");
        assert_eq!(partial["presentFileCount"], 1);
        assert_eq!(partial["matchedFileCount"], 1);

        for entry in &lock.files {
            let file_path = runtime_dir.join(&entry.name);
            if entry.name.ends_with(".exe") {
                let machine = if entry.name == "prism-inference.exe" {
                    0x8664
                } else {
                    MACHINE_ARM64
                };
                write_pe_fixture(&file_path, entry.bytes, machine)?;
            } else {
                let file = fs::File::create(&file_path).map_err(|error| error.to_string())?;
                file.set_len(entry.bytes)
                    .map_err(|error| error.to_string())?;
            }
        }
        let wrong_arch = pinned_runtime_inventory(Some(&scratch))?;
        assert_eq!(wrong_arch["status"], "partial");
        assert_eq!(wrong_arch["presentFileCount"], lock.files.len());
        assert_eq!(wrong_arch["matchedFileCount"], lock.files.len() - 1);

        let server = lock
            .files
            .iter()
            .find(|entry| entry.name == "prism-inference.exe")
            .ok_or("Missing prism-inference.exe in lock.")?;
        write_pe_fixture(&runtime_dir.join(&server.name), server.bytes, MACHINE_ARM64)?;
        let observed = pinned_runtime_inventory(Some(&scratch))?;
        assert_eq!(observed["status"], "observed");
        assert_eq!(observed["presentFileCount"], lock.files.len());
        assert_eq!(observed["matchedFileCount"], lock.files.len());

        #[cfg(windows)]
        {
            let redirected_root = crate::bounded_input::ScratchDir::new("Bonsai-DoctorRedirect")?;
            let target_parent = redirected_root.join("inference").join(&lock.commit);
            fs::create_dir_all(&target_parent).map_err(|error| error.to_string())?;
            let junction = target_parent.join(&lock.target);
            let mklink = std::process::Command::new("cmd")
                .args([
                    "/c",
                    "mklink",
                    "/J",
                    &junction.to_string_lossy(),
                    &runtime_dir.to_string_lossy(),
                ])
                .output()
                .map_err(|error| error.to_string())?;
            assert!(mklink.status.success(), "mklink /J failed");
            let redirected = pinned_runtime_inventory(Some(&redirected_root))?;
            fs::remove_dir(&junction).map_err(|error| error.to_string())?;
            assert_eq!(redirected["status"], "missing");
            assert_eq!(redirected["directoryRedirected"], true);
            assert_eq!(redirected["matchedFileCount"], 0);
        }
        Ok(())
    }

    #[test]
    fn doctor_enforces_bounded_tool_output_and_deadline_expiry() -> crate::Result<()> {
        let oversized = ProcessOutput {
            stdout: format!("\n   \n{}\nsecond line", "x".repeat(4096)),
            stderr: String::new(),
            code: 0,
        };
        let bounded = bounded_version_line(&oversized)
            .ok_or("Expected bounded version line from zero-exit output.")?;
        assert_eq!(bounded.chars().count(), 1024);

        let failed = ProcessOutput {
            stdout: "ignored".into(),
            stderr: String::new(),
            code: 1,
        };
        assert!(bounded_version_line(&failed).is_none());

        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DoctorToolBounds")?;
        let current_exe = std::env::current_exe().map_err(|error| error.to_string())?;
        let expired = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        let expired_result = probe_tool_with_args(
            "Self",
            &current_exe,
            &[OsString::from("--help")],
            "expired-self",
            &scratch,
            expired,
        );
        assert_eq!(expired_result["Present"], true);
        assert!(expired_result["Version"].is_null());
        assert_eq!(expired_result["VersionStatus"], "command-failed");
        assert!(!scratch.join("expired-self.log").exists());

        let active_result = probe_tool_with_args(
            "Self",
            &current_exe,
            &[OsString::from("--help")],
            "active-self",
            &scratch,
            Instant::now() + Duration::from_secs(10),
        );
        assert_eq!(active_result["Present"], true);
        assert_eq!(active_result["VersionStatus"], "reported");
        let reported = active_result["Version"]
            .as_str()
            .ok_or("Expected reported version line from active tool probe.")?;
        assert!(!reported.trim().is_empty());
        assert!(reported.chars().count() <= 1024);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "subprocess entry point; invoked only in a doctor probe fixture directory"]
    fn hung_tool_probe_entrypoint() -> std::io::Result<()> {
        let creation = bonsai_windows_process::current_process_creation_time()?;
        fs::write(
            "probe-pid.partial",
            format!("{}\n{creation}", std::process::id()),
        )?;
        fs::rename("probe-pid.partial", "probe-pid.txt")?;
        std::thread::sleep(Duration::from_secs(30));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn doctor_terminates_hung_tool_probe_via_job_teardown() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DoctorHungProbe")?;
        let current_exe = std::env::current_exe().map_err(|error| error.to_string())?;
        let args = [
            OsString::from("--exact"),
            OsString::from("doctor::tests::hung_tool_probe_entrypoint"),
            OsString::from("--ignored"),
            OsString::from("--nocapture"),
        ];
        let result = probe_tool_with_args(
            "HungProbe",
            &current_exe,
            &args,
            "hung-probe",
            &scratch,
            Instant::now() + Duration::from_millis(1500),
        );
        assert_eq!(result["Name"], "HungProbe");
        assert_eq!(result["Present"], true);
        assert!(result["Version"].is_null());
        assert_eq!(result["VersionStatus"], "command-failed");

        let marker = scratch.join("probe-pid.txt");
        assert!(
            marker.is_file(),
            "Hung child probe did not record its process identity before timeout."
        );
        let identity = fs::read_to_string(&marker).map_err(|error| error.to_string())?;
        let (pid_text, creation_text) = identity
            .split_once('\n')
            .ok_or("Incomplete hung probe process identity.")?;
        let pid: u32 = pid_text
            .trim()
            .parse()
            .map_err(|error| format!("Invalid probe PID: {error}"))?;
        let creation: u64 = creation_text
            .trim()
            .parse()
            .map_err(|error| format!("Invalid probe creation time: {error}"))?;
        let alive = bonsai_windows_process::ParentProcess::open(pid, creation)
            .and_then(|process| process.ensure_alive());
        assert!(
            alive.is_err(),
            "Hung child probe survived Job teardown after doctor deadline."
        );

        let log = fs::read_to_string(scratch.join("hung-probe.log"))
            .map_err(|error| error.to_string())?;
        assert!(log.contains("timed out"));
        assert!(log.contains("Owned process cleanup: confirmed"));
        Ok(())
    }

    #[test]
    fn doctor_publishes_schema_v2_receipt_and_cleans_up_staging_on_error() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DoctorReceipt")?;
        let missing_parent = scratch.join("missing/doctor.json");
        assert!(run(json!({"outputPath": missing_parent})).is_err());
        assert!(!scratch.join("missing").exists());

        let output_path = scratch.join("doctor-receipt.json");
        let report = run(json!({"outputPath": &output_path}))?;
        let evidence_dir = PathBuf::from(
            report["EvidenceDirectory"]
                .as_str()
                .ok_or("Missing EvidenceDirectory in doctor receipt.")?,
        );
        assert!(evidence_dir.is_dir());
        crate::fs_guard::remove_dir_all_with_retry(&evidence_dir)
            .map_err(|error| error.to_string())?;

        assert!(output_path.is_file());
        let written_bytes = fs::read(&output_path).map_err(|error| error.to_string())?;
        let disk_report: Value =
            serde_json::from_slice(&written_bytes).map_err(|error| error.to_string())?;
        assert_eq!(disk_report, report);
        assert_eq!(report["SchemaVersion"], 2);
        assert_eq!(report["Kind"], "runner-native-doctor");
        assert_eq!(report["Runtime"]["Implementation"], "native Rust");
        assert!(report["NativeGpuObservations"].is_null());
        assert!(report["NativeOpenClObservations"].is_null());
        assert_eq!(
            report["SnapdragonSkuObservation"]["independently_verified"],
            false
        );
        assert_eq!(report["Firmware"]["serials_omitted"], true);
        assert_eq!(report["PinnedRuntimeInventory"]["status"], "not-selected");
        assert_eq!(
            report["PinnedRuntimeInventory"]["source"],
            "config/prism-inference.lock.json"
        );
        assert_eq!(
            report["SignedBackendReadiness"]["vulkan"]["status"],
            "not-selected"
        );
        assert_eq!(report["Storage"]["Selected"], false);
        assert!(
            report["Tools"]
                .as_array()
                .is_some_and(|tools| tools.len() == 5)
        );
        assert!(
            report["Gaps"]
                .as_array()
                .is_some_and(|gaps| !gaps.is_empty())
        );
        for key in [
            "SchemaVersion",
            "Kind",
            "Capabilities",
            "OperatingSystem",
            "Runtime",
            "Processors",
            "Graphics",
            "NativeCpuObservations",
            "NativeGpuObservations",
            "NativeOpenClObservations",
            "SnapdragonSkuObservation",
            "Memory",
            "Computer",
            "Firmware",
            "NativeDeviceObservations",
            "PinnedRuntimeInventory",
            "SignedBackendReadiness",
            "CpuCompatibilityIdentity",
            "Tools",
            "Storage",
            "EvidenceDirectory",
            "ElapsedMilliseconds",
            "Gaps",
            "Qualification",
        ] {
            assert!(
                report.get(key).is_some(),
                "Missing doctor schema v2 field: {key}"
            );
        }

        assert!(run(json!({"outputPath": &output_path})).is_err());
        assert_eq!(
            fs::read(&output_path).map_err(|error| error.to_string())?,
            written_bytes
        );

        let guard = crate::fs_guard::TempDirGuard::staging("DoctorErrCleanup")?;
        let staged_dir = guard.as_ref().to_path_buf();
        assert!(staged_dir.is_dir());
        assert!(finalize_report(guard, Some(&output_path), json!({"SchemaVersion": 2})).is_err());
        assert!(!staged_dir.exists());
        assert_eq!(
            fs::read(&output_path).map_err(|error| error.to_string())?,
            written_bytes
        );
        Ok(())
    }
}
