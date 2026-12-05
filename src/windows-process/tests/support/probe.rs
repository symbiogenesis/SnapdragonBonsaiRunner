//! Synthetic subprocess fixture; built only with the explicit test-probe feature.
#![cfg(windows)]
// File/sockets and redirected standard handles provide every fixture result.
// A console subsystem introduced an extra conhost for each synthetic tree node
// in hosted run 41333126433, invalidating its exact root-plus-descendant shape.
#![windows_subsystem = "windows"]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

#[cfg(feature = "containment")]
use bonsai_windows_process::SandboxPolicy;
use bonsai_windows_process::{OwnedProcess, ProcessSpec, ToolProcessSpec};
use windows_sys::Win32::Networking::WinSock::WSAEACCES;
use windows_sys::Win32::System::Diagnostics::Debug::{GetErrorMode, RaiseException, SetErrorMode};

fn main() -> io::Result<()> {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let Some(mode) = args.first().and_then(|value| value.to_str()) else {
        return Err(io::Error::other("missing probe mode"));
    };
    match mode {
        "report" => {
            let mut text = format!("cwd={}\n", std::env::current_dir()?.display());
            for arg in args.iter().skip(1) {
                writeln!(text, "arg={:?}", arg.encode_wide().collect::<Vec<_>>())
                    .map_err(io::Error::other)?;
            }
            for name in [
                "SystemDrive",
                "SystemRoot",
                "windir",
                "ProgramData",
                "LOCALAPPDATA",
                "APPDATA",
            ] {
                writeln!(text, "{name}={:?}", std::env::var_os(name)).map_err(io::Error::other)?;
            }
            fs::write("report.txt", text)?;
        }
        "sleep" => wait_forever(),
        "priority-report" => fs::write("priority.txt", priority_class()?.to_string())?,
        "priority-child" => {
            fs::write("child-priority.tmp", priority_class()?.to_string())?;
            fs::rename("child-priority.tmp", "child-priority.txt")?;
            wait_forever();
        }
        "priority-tree" => priority_tree()?,
        "mitigations" => report_mitigations()?,
        "--version" | "--help" => report_inspection_mitigations()?,
        "host-gpu-query" | "host-opencl-query" | "opencl-projection-worker" => {
            report_inspection_mitigations()?
        }
        #[cfg(all(target_arch = "aarch64", feature = "vulkan"))]
        "inference-vulkan-access" => report_inference_vulkan_access()?,
        "nested-mitigations" => nested_mitigations()?,
        "sandbox-files" => sandbox_files(&args)?,
        "sandbox-offline-pipes" => offline_probe(&args)?,
        "sandbox-broker-pipe" => broker_pipe_probe(&args)?,
        "sandbox-broker-pipe-storage" => broker_pipe_storage_probe()?,
        #[cfg(feature = "containment")]
        "sandbox-broker-pipe-owner" => broker_pipe_owner()?,
        "sandbox-broker-pipe-wait" => broker_pipe_wait()?,
        "sandbox-broker-pipe-sections" => broker_pipe_sections_probe()?,
        "sandbox-broker-pipe-temp-denied" => broker_pipe_temp_denied(&args)?,
        "sandbox-connect-allowed" => sandbox_connect(&args, true)?,
        "sandbox-connect-denied" => sandbox_connect(&args, false)?,
        "sandbox-temp-denied" => sandbox_temp_denied(&args)?,
        "sandbox-flood-stdout" => flood_output(&mut io::stdout().lock())?,
        "sandbox-flood-stderr" => flood_output(&mut io::stderr().lock())?,
        "sandbox-output-tail" => output_tail()?,
        "crash" => native_crash(),
        "error-policy" | "error-policy-owner" => error_policy(mode)?,
        "listen" => {
            let port = argument(&args, 1)?
                .parse::<u16>()
                .map_err(io::Error::other)?;
            let _listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))?;
            fs::write("ready.txt", std::process::id().to_string())?;
            wait_forever();
        }
        "tree" | "spawn-denied" => {
            let mut command = Command::new(std::env::current_exe()?);
            command
                .current_dir(std::env::current_dir()?)
                .creation_flags(0x0800_0000);
            if mode == "tree" {
                command.args(["listen", argument(&args, 1)?]);
            } else {
                command.arg("sleep");
            }
            match command.spawn() {
                Ok(mut child) => {
                    fs::write("spawn.txt", "allowed")?;
                    let _ = child.wait()?;
                }
                Err(_) => {
                    fs::write("spawn.txt", "denied")?;
                }
            }
            if mode == "tree" {
                wait_forever();
            }
        }
        "commit" => {
            let mut held = Vec::new();
            for _ in 0..256 {
                let mut allocation = Vec::<u8>::new();
                if allocation.try_reserve_exact(4 * 1024 * 1024).is_err() {
                    fs::write("commit.txt", "denied")?;
                    return Ok(());
                }
                allocation.resize(4 * 1024 * 1024, 0x5a);
                held.push(allocation);
                std::hint::black_box(&held);
            }
            fs::write("commit.txt", "unbounded")?;
        }
        "owner" => plain_owner(&args)?,
        #[cfg(feature = "containment")]
        "sandbox-owner" => sandbox_owner(&args)?,
        _ => return Err(io::Error::other("unknown probe mode")),
    }
    Ok(())
}

fn flood_output(output: &mut (impl io::Write + ?Sized)) -> io::Result<()> {
    // This exceeds the production 16 MiB limit without growing fixture memory.
    for _ in 0..1025 {
        output.write_all(&[b'x'; 16_384])?;
    }
    wait_forever();
    Ok(())
}

fn output_tail() -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    // Both streams exceed one pipe buffer; a single blocking reader would
    // deadlock against the other stream before this worker could exit.
    for byte in 0..17_u8 {
        stdout.write_all(&[byte; 16_384])?;
        stderr.write_all(&[255 - byte; 16_384])?;
    }
    stdout.flush()?;
    stderr.flush()
}

fn priority_tree() -> io::Result<()> {
    let directory = std::env::current_dir()?;
    fs::write("root-priority.txt", priority_class()?.to_string())?;
    // A compiler can establish another owned Job. The outer background Job
    // must continue to constrain its priority without disabling nesting.
    let _child = OwnedProcess::start_tool(&ToolProcessSpec {
        executable: std::env::current_exe()?,
        arguments: vec![OsString::from("priority-child")],
        working_directory: directory.clone(),
        stdout: directory.join("child.stdout"),
        stderr: directory.join("child.stderr"),
        environment: std::collections::BTreeMap::new(),
    })?;
    wait_forever();
    Ok(())
}

#[allow(
    unsafe_code,
    reason = "Query CPU scheduling for this disposable process's borrowed pseudo handle."
)]
fn priority_class() -> io::Result<u32> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetPriorityClass};
    // SAFETY: The current process pseudo handle remains borrowed and needs no close.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: The query accepts this borrowed pseudo handle and retains no pointer.
    let priority = unsafe { GetPriorityClass(process) };
    if priority == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(priority)
    }
}

fn plain_owner(args: &[OsString]) -> io::Result<()> {
    let directory = std::env::current_dir()?;
    let _owned = OwnedProcess::start(&ProcessSpec {
        executable: std::env::current_exe()?,
        arguments: vec![OsString::from("tree"), OsString::from(argument(args, 1)?)],
        working_directory: directory.clone(),
        stdout: directory.join("owned.stdout"),
        stderr: directory.join("owned.stderr"),
        memory_limit_bytes: 256 * 1024 * 1024,
        active_process_limit: 3,
    })?;
    fs::write("owner-ready.txt", "ready")?;
    wait_forever();
    Ok(())
}

#[cfg(feature = "containment")]
fn sandbox_owner(args: &[OsString]) -> io::Result<()> {
    let directory = std::env::current_dir()?;
    let scratch = directory.join("scratch");
    fs::create_dir(&scratch)?;
    let executable = std::env::current_exe()?;
    let process = OwnedProcess::start_sandboxed(
        &ProcessSpec {
            executable: executable.clone(),
            arguments: vec![OsString::from("listen"), OsString::from(argument(args, 1)?)],
            working_directory: scratch.clone(),
            stdout: directory.join("owned.stdout"),
            stderr: directory.join("owned.stderr"),
            memory_limit_bytes: 256 * 1024 * 1024,
            active_process_limit: 1,
        },
        &SandboxPolicy {
            readonly_paths: vec![executable],
            writable_directory: scratch,
        },
    )?;
    fs::write(
        "sandbox-owner-ready.txt",
        format!(
            "{}\n{}\n",
            process.id(),
            process_creation_file_time(process.id())?
        ),
    )?;
    wait_forever();
    Ok(())
}

fn sandbox_files(args: &[OsString]) -> io::Result<()> {
    let model = argument(args, 1)?;
    let key = argument(args, 2)?;
    let unrelated = argument(args, 3)?;
    let model_text =
        fs::read_to_string(model).map_err(|error| sandbox_error("model read", &error))?;
    let key_text =
        fs::read_to_string(key).map_err(|error| sandbox_error("backend key read", &error))?;
    if model_text != "approved model" || key_text != "backend key" {
        return Err(io::Error::other("approved sandbox input changed"));
    }
    sandbox_ancestors(Path::new(model))?;
    if fs::read(unrelated).is_ok() {
        return Err(io::Error::other(
            "sandbox read unrelated frontend credential",
        ));
    }
    if fs::hard_link(unrelated, "stolen.key").is_ok()
        && (fs::read("stolen.key").is_ok()
            || fs::OpenOptions::new()
                .write(true)
                .open("stolen.key")
                .is_ok())
    {
        return Err(io::Error::other(
            "sandbox accessed unrelated file through a hardlink alias",
        ));
    }
    if fs::OpenOptions::new().write(true).open(model).is_ok() {
        return Err(io::Error::other("sandbox opened read-only model writable"));
    }
    fs::write("scratch.txt", "private scratch")
        .map_err(|error| sandbox_error("scratch write", &error))?;
    let directory = std::env::current_dir()?;
    sandbox_temp()?;
    let child_policy = child_process_policy()?;
    fs::write("child-policy.txt", child_policy.to_string())?;
    let mut child = Command::new(std::env::current_exe()?)
        .arg("sleep")
        .current_dir(&directory)
        .creation_flags(0x0800_0000)
        .spawn();
    if let Ok(child) = &mut child {
        let recorded = child_creation_file_time(child).and_then(|creation| {
            fs::write(
                "unexpected-child.txt",
                format!(
                    "pid={}\ncreation={creation}\nexecutable={}\n",
                    child.id(),
                    std::env::current_exe()?.display()
                ),
            )
        });
        let stopped = child.kill().and_then(|()| child.wait().map(|_| ()));
        recorded?;
        stopped?;
        return Err(io::Error::other(
            "sandbox escaped its one-process Job limit",
        ));
    }
    let port = argument(args, 4)?
        .parse::<u16>()
        .map_err(io::Error::other)?;
    let _listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .map_err(|error| sandbox_error("loopback listener bind", &error))?;
    fs::write("sandbox-ready.txt", std::process::id().to_string())?;
    wait_forever();
    Ok(())
}

fn offline_probe(args: &[OsString]) -> io::Result<()> {
    if let Err(error) = offline_authority(args) {
        fs::write("offline-error.txt", error.to_string())?;
        return Err(error);
    }
    let mut payload = Vec::new();
    io::stdin().lock().take(131_080).read_to_end(&mut payload)?;
    if payload.len() != 131_079 {
        return Err(io::Error::other("offline pipe input length or EOF changed"));
    }
    let mut sink = io::stderr().lock();
    for _ in 0..40 {
        sink.write_all(&[b'!'; 4_096])?;
    }
    let mut output = io::stdout().lock();
    output.write_all(&payload)?;
    output.flush()
}

fn offline_authority(args: &[OsString]) -> io::Result<()> {
    let approved = argument(args, 1)?;
    if fs::read_to_string(approved)? != "approved audio input" {
        return Err(io::Error::other("offline approved input changed"));
    }
    for attempt in [
        fs::File::open(argument(args, 2)?).map(drop),
        fs::OpenOptions::new().write(true).open(approved).map(drop),
    ] {
        if !attempt.is_err_and(|error| error.kind() == io::ErrorKind::PermissionDenied) {
            return Err(io::Error::other(
                "offline file authority was not denied by policy",
            ));
        }
    }
    reject_inherited_file(argument(args, 4)?)?;
    let address: SocketAddr = (
        std::net::Ipv4Addr::LOCALHOST,
        argument(args, 3)?
            .parse::<u16>()
            .map_err(io::Error::other)?,
    )
        .into();
    let denied = TcpStream::connect_timeout(&address, Duration::from_secs(1));
    if !denied.is_err_and(|error| error.raw_os_error() == Some(WSAEACCES)) {
        return Err(io::Error::other(
            "offline live-loopback connection was not denied by policy",
        ));
    }
    let mut child = Command::new(std::env::current_exe()?)
        .arg("sleep")
        .current_dir(std::env::current_dir()?)
        .creation_flags(0x0800_0000)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if let Ok(child) = &mut child {
        child.kill()?;
        let _ = child.wait()?;
        return Err(io::Error::other(
            "offline worker escaped its one-process Job",
        ));
    }
    Ok(())
}

#[allow(
    unsafe_code,
    reason = "Query only the borrowed sentinel handle value to detect HANDLE_LIST leaks."
)]
fn reject_inherited_file(description: &str) -> io::Result<()> {
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let parts = description
        .split(':')
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(io::Error::other)?;
    let [address, volume, high, low] = parts.as_slice() else {
        return Err(io::Error::other("invalid sentinel identity"));
    };
    let handle =
        std::ptr::with_exposed_provenance_mut(usize::try_from(*address).map_err(io::Error::other)?);
    let mut information = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: Windows validates the opaque handle value. This query neither
    // dereferences it as memory nor closes it, and the output has the native ABI.
    let queried = unsafe { GetFileInformationByHandle(handle, &raw mut information) };
    if queried != 0
        && (
            u64::from(information.dwVolumeSerialNumber),
            u64::from(information.nFileIndexHigh),
            u64::from(information.nFileIndexLow),
        ) == (*volume, *high, *low)
    {
        return Err(io::Error::other(
            "offline worker inherited an unrelated file handle",
        ));
    }
    Ok(())
}

#[allow(
    unsafe_code,
    reason = "Query the disposable probe's native child-process mitigation without transferring handles."
)]
fn child_process_policy() -> io::Result<u32> {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessMitigationPolicy, ProcessChildProcessPolicy,
    };

    let mut flags = 0_u32;
    // SAFETY: Borrow the current process pseudo handle without closing it.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: The documented child-policy structure is one DWORD Flags union.
    // The aligned writable buffer and exact byte count agree and remain live.
    let queried = unsafe {
        GetProcessMitigationPolicy(
            process,
            ProcessChildProcessPolicy,
            std::ptr::from_mut(&mut flags).cast(),
            size_of_val(&flags),
        )
    };
    if queried == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(flags)
}

fn child_creation_file_time(child: &std::process::Child) -> io::Result<u64> {
    use std::os::windows::io::AsHandle as _;

    handle_creation_file_time(child.as_handle())
}

#[cfg(feature = "containment")]
#[allow(
    unsafe_code,
    reason = "Retain query access to the exact disposable contained worker before reporting its creation identity."
)]
fn process_creation_file_time(id: u32) -> io::Result<u64> {
    use std::os::windows::io::{AsHandle as _, FromRawHandle as _, OwnedHandle};
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};

    // SAFETY: Open only the newly owned worker's numeric PID for querying.
    let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, id) };
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: A successful OpenProcess returned a fresh, uniquely owned handle.
    let process = unsafe { OwnedHandle::from_raw_handle(raw) };
    handle_creation_file_time(process.as_handle())
}

#[allow(
    unsafe_code,
    reason = "Read creation identity through a live borrowed fixture process handle."
)]
fn handle_creation_file_time(process: std::os::windows::io::BorrowedHandle<'_>) -> io::Result<u64> {
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetProcessTimes;

    let mut creation = FILETIME::default();
    let mut exit = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: The caller retains the live process handle; four nonaliasing aligned
    // FILETIME buffers stay writable for the synchronous identity query.
    let queried = unsafe {
        GetProcessTimes(
            process.as_raw_handle(),
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    if queried == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime))
}

fn sandbox_temp() -> io::Result<()> {
    let directory = std::env::temp_dir();
    if !directory.is_absolute() {
        return Err(io::Error::other("sandbox temporary directory is relative"));
    }
    for name in ["TEMP", "TMP"] {
        let value = std::env::var_os(name)
            .ok_or_else(|| io::Error::other("sandbox temporary variable is missing"))?;
        if fs::canonicalize(PathBuf::from(value))? != fs::canonicalize(&directory)? {
            return Err(io::Error::other("sandbox TEMP/TMP disagree"));
        }
    }
    let file = directory.join("sandbox-private-temp.txt");
    fs::write(&file, "private kernel temp")?;
    fs::write("kernel-temp-path.txt", file.to_string_lossy().as_bytes())
}

fn sandbox_temp_denied(args: &[OsString]) -> io::Result<()> {
    if fs::read(argument(args, 1)?).is_ok() {
        return Err(io::Error::other(
            "sandbox read another worker's private temp",
        ));
    }
    sandbox_temp()
}

fn sandbox_error(stage: &str, error: &io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("{stage}: {error}"))
}

fn sandbox_ancestors(model: &Path) -> io::Result<()> {
    let parent = model
        .parent()
        .ok_or_else(|| io::Error::other("approved sandbox input lacks a parent"))?;
    for ancestor in parent.ancestors() {
        // The owner validates volume roots before granting these exact paths.
        // The worker receives no root grant and checks all non-root ancestors.
        if ancestor.parent().is_none() {
            continue;
        }
        let _metadata = fs::symlink_metadata(ancestor).map_err(|error| {
            sandbox_error(&format!("ancestor metadata {}", ancestor.display()), &error)
        })?;
        match fs::symlink_metadata(ancestor.join(".git")) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(sandbox_error(
                    &format!("Git ancestry lookup {}", ancestor.display()),
                    &error,
                ));
            }
            Ok(_) => return Err(io::Error::other("sandbox fixture has a Git ancestor")),
        }
    }
    Ok(())
}

fn sandbox_connect(args: &[OsString], allowed: bool) -> io::Result<()> {
    let endpoint = argument(args, 1)?
        .parse::<SocketAddr>()
        .map_err(io::Error::other)?;
    match TcpStream::connect_timeout(&endpoint, Duration::from_secs(2)) {
        Ok(_) if allowed => fs::write("network-allowed.txt", "connected"),
        Err(error) if !allowed && error.raw_os_error() == Some(WSAEACCES) => {
            fs::write("network-denied.txt", "WSAEACCES")
        }
        Ok(_) => Err(io::Error::other(
            "sandbox unexpectedly connected to denied endpoint",
        )),
        Err(error) => Err(sandbox_error("unexpected network outcome", &error)),
    }
}

fn nested_mitigations() -> io::Result<()> {
    let directory = std::env::current_dir()?;
    let process = OwnedProcess::start(&ProcessSpec {
        executable: std::env::current_exe()?,
        arguments: vec![OsString::from("mitigations")],
        working_directory: directory.clone(),
        stdout: directory.join("nested.stdout"),
        stderr: directory.join("nested.stderr"),
        memory_limit_bytes: 256 * 1024 * 1024,
        active_process_limit: 1,
    })?;
    if process.wait_for_exit(Duration::from_secs(10))? != Some(0) {
        return Err(io::Error::other("nested mitigation probe failed"));
    }
    Ok(())
}

fn report_mitigations() -> io::Result<()> {
    use windows_sys::Win32::System::Threading::{
        ProcessExtensionPointDisablePolicy, ProcessImageLoadPolicy, ProcessSystemCallDisablePolicy,
    };

    let mut report = String::new();
    for (name, policy) in [
        ("win32k", ProcessSystemCallDisablePolicy),
        ("extensions", ProcessExtensionPointDisablePolicy),
        ("images", ProcessImageLoadPolicy),
    ] {
        let flags = mitigation_flags(policy)?;
        writeln!(report, "{name}={flags}").map_err(io::Error::other)?;
    }
    fs::write("mitigations.txt", report)
}

fn report_inspection_mitigations() -> io::Result<()> {
    report_mitigations()?;
    let attempted = Command::new(std::env::current_exe()?)
        .arg("sleep")
        .current_dir(std::env::current_dir()?)
        .creation_flags(0x0800_0000)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    let result = match attempted {
        Ok(mut child) => {
            child.kill()?;
            let _ = child.wait()?;
            "spawn=allowed\n"
        }
        Err(_) => "spawn=denied\n",
    };
    fs::write("inspection.txt", result)
}

#[cfg(all(target_arch = "aarch64", feature = "vulkan"))]
fn report_inference_vulkan_access() -> io::Result<()> {
    use bonsai_windows_process::{AdrenoFamily, VulkanQueryFailure, vulkan_inventory};
    use windows_sys::Win32::System::Threading::ProcessSystemCallDisablePolicy;

    let win32k = mitigation_flags(ProcessSystemCallDisablePolicy)?;
    if win32k & 1 == 0 {
        return Err(io::Error::other("inference probe requires Win32k denial"));
    }
    let observation = match vulkan_inventory() {
        Ok(inventory) => {
            let mut adapters = inventory
                .adapters
                .iter()
                .filter_map(|adapter| {
                    if !adapter.hardware_gpu
                        || adapter.vendor_id != 0x5143
                        || adapter.compute_queues.is_empty()
                    {
                        return None;
                    }
                    let family = AdrenoFamily::from_device_name(&adapter.name)?;
                    let exact_model = match family {
                        AdrenoFamily::X1_85 => "x1-85",
                        AdrenoFamily::X2_90 => "x2-90",
                    };
                    if !adapter
                        .name
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
                        .any(|word| word.eq_ignore_ascii_case(exact_model))
                    {
                        return None;
                    }
                    Some(format!(
                        "{family:?}:{:04x}:{}:{}",
                        adapter.device_id, adapter.driver_version, adapter.api_version,
                    ))
                })
                .peekable();
            let status = if adapters.peek().is_some() {
                "adreno-enumerated"
            } else {
                "no-target-adreno-enumerated"
            };
            format!(
                "{status} win32k={win32k} loader_api={} application_api={} adapters={}",
                inventory.loader_api_version,
                inventory.application_api_version,
                adapters.collect::<Vec<_>>().join(","),
            )
        }
        Err(error) => {
            let failure = error
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<VulkanQueryFailure>());
            let count = failure.and_then(|details| details.graphics_adapter_count.as_ref());
            format!(
                "query-failed win32k={win32k} stage={} vk_result={:?} loader_api={:?} application_api={:?} graphics_count_stage={} win32_error={:?} ntstatus={:?} graphics_count={:?} os_error={:?}",
                failure.map_or("native-query", |details| details.stage),
                failure.and_then(|details| details.vulkan_result),
                failure.and_then(|details| details.loader_api_version),
                failure.and_then(|details| details.application_api_version),
                count.map_or("unknown", |details| details.stage),
                count.and_then(|details| details.windows_error),
                count.and_then(|details| details.ntstatus),
                count.and_then(|details| details.adapter_count),
                error.raw_os_error(),
            )
        }
    };
    fs::write("vulkan-instance.txt", observation)
}

#[allow(
    unsafe_code,
    reason = "Query mitigation flags for this disposable probe's borrowed pseudo handle."
)]
fn mitigation_flags(
    policy: windows_sys::Win32::System::Threading::PROCESS_MITIGATION_POLICY,
) -> io::Result<u32> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessMitigationPolicy};
    let mut flags = 0_u32;
    // SAFETY: Borrow the current process pseudo handle without closing it.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: The queried policy structures consist of a single DWORD Flags
    // union. The aligned writable buffer has that exact size and remains live
    // for the synchronous query; no ownership moves.
    let queried = unsafe {
        GetProcessMitigationPolicy(
            process,
            policy,
            std::ptr::from_mut(&mut flags).cast(),
            size_of_val(&flags),
        )
    };
    if queried == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(flags)
    }
}

fn argument(args: &[OsString], index: usize) -> io::Result<&str> {
    args.get(index)
        .and_then(|value| value.to_str())
        .ok_or_else(|| io::Error::other("missing probe argument"))
}

fn wait_forever() {
    loop {
        std::thread::park();
    }
}

#[allow(
    unsafe_code,
    reason = "Read this disposable probe process's native error mode."
)]
fn error_mode() -> u32 {
    // SAFETY: GetErrorMode has no arguments or pointer/handle requirements.
    unsafe { GetErrorMode() }
}

#[allow(
    unsafe_code,
    reason = "Reset only this disposable owner process for an inheritance control."
)]
fn reset_error_mode() {
    // SAFETY: The single-threaded probe changes only its own process-wide mode.
    let _ = unsafe { SetErrorMode(0) };
}

#[allow(
    unsafe_code,
    reason = "Raise a synthetic native exception only in this disposable crash fixture."
)]
fn native_crash() {
    // SAFETY: The test-only noncontinuable exception takes no arguments. Its
    // documented effect is process termination; no pointers are dereferenced.
    unsafe { RaiseException(0xe042_4242, 1, 0, std::ptr::null()) };
}

fn error_policy(mode: &str) -> io::Result<()> {
    if mode == "error-policy" {
        let status = Command::new(std::env::current_exe()?)
            .arg("crash")
            .current_dir(std::env::current_dir()?)
            .creation_flags(0x0800_0000)
            .status()?;
        fs::write("child-crash.txt", format!("{:?}", status.code()))?;
        return Ok(());
    }
    reset_error_mode();
    fs::write("owner-error-mode-before.txt", error_mode().to_string())?;
    let directory = std::env::current_dir()?;
    let exe = std::env::current_exe()?;
    std::thread::scope(|scope| -> io::Result<()> {
        let handles: Vec<_> = ["crash", "error-policy"]
            .into_iter()
            .map(|submode| {
                let exe_ref = &exe;
                let dir_ref = &directory;
                scope.spawn(move || -> io::Result<()> {
                    let process = OwnedProcess::start(&ProcessSpec {
                        executable: exe_ref.clone(),
                        arguments: vec![OsString::from(submode)],
                        working_directory: dir_ref.clone(),
                        stdout: dir_ref.join(format!("{submode}.stdout")),
                        stderr: dir_ref.join(format!("{submode}.stderr")),
                        memory_limit_bytes: 256 * 1024 * 1024,
                        active_process_limit: 2,
                    })?;
                    let code =
                        process
                            .wait_for_exit(Duration::from_secs(10))?
                            .ok_or_else(|| {
                                io::Error::new(io::ErrorKind::TimedOut, "crash fixture hung")
                            })?;
                    fs::write(
                        dir_ref.join(format!("{submode}-exit.txt")),
                        code.to_string(),
                    )?;
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| io::Error::other("error_policy worker panicked"))??;
        }
        Ok(())
    })?;
    fs::write("owner-error-mode-after.txt", error_mode().to_string())?;
    Ok(())
}

fn broker_pipe_temp() -> io::Result<()> {
    let directory = std::env::temp_dir();
    if !directory.is_absolute() {
        return Err(io::Error::other("sandbox temporary directory is relative"));
    }
    let expected: Vec<String> = directory
        .components()
        .map(|component| component.as_os_str().to_string_lossy().to_ascii_lowercase())
        .collect();
    for name in ["TEMP", "TMP"] {
        let value = std::env::var_os(name)
            .ok_or_else(|| io::Error::other("sandbox temporary variable is missing"))?;
        let actual: Vec<String> = Path::new(&value)
            .components()
            .map(|component| component.as_os_str().to_string_lossy().to_ascii_lowercase())
            .collect();
        if actual != expected {
            return Err(io::Error::other("sandbox TEMP/TMP disagree"));
        }
    }
    let file = directory.join("sandbox-private-temp.txt");
    fs::write(&file, "private kernel temp")?;
    if fs::read_to_string(&file)? != "private kernel temp" {
        return Err(io::Error::other(
            "sandbox temporary file round-trip changed",
        ));
    }
    fs::write("kernel-temp-path.txt", file.to_string_lossy().as_bytes())
}

fn broker_pipe_temp_denied(args: &[OsString]) -> io::Result<()> {
    if fs::read(argument(args, 1)?).is_ok() {
        return Err(io::Error::other(
            "sandbox read another worker's private temp",
        ));
    }
    broker_pipe_temp()
}

fn broker_pipe_authority(args: &[OsString]) -> io::Result<()> {
    offline_authority(args)?;
    let external: SocketAddr = ([192_u8, 0, 2, 1], 9).into();
    let denied = TcpStream::connect_timeout(&external, Duration::from_secs(2));
    if !denied.is_err_and(|error| error.raw_os_error() == Some(WSAEACCES)) {
        return Err(io::Error::other(
            "broker-pipe worker external TCP egress was not denied by policy",
        ));
    }
    if mitigation_flags(windows_sys::Win32::System::Threading::ProcessSystemCallDisablePolicy)? & 1
        != 1
    {
        return Err(io::Error::other(
            "broker-pipe worker lacked Win32k syscall disable mitigation",
        ));
    }
    for forbidden in ["BONSAI_SANDBOX_PROBE_PATH", "CARGO_TARGET_DIR"] {
        if std::env::var_os(forbidden).is_some() {
            return Err(io::Error::other(format!(
                "broker-pipe worker inherited forbidden variable {forbidden}"
            )));
        }
    }
    for (key, _) in std::env::vars_os() {
        let upper = key.to_string_lossy().to_ascii_uppercase();
        if [
            "_TOKEN",
            "_SECRET",
            "_PASSWORD",
            "_API_KEY",
            "_PRIVATE_KEY",
            "_ACCESS_KEY",
            "_CONNECTION_STRING",
            "_CONNECTIONSTRING",
            "_DATABASE_URL",
            "_REDIS_URL",
        ]
        .iter()
        .any(|suffix| upper.ends_with(suffix))
            || ["HF_TOKEN", "HF_ENDPOINT", "MODEL_ENDPOINT"]
                .iter()
                .any(|exact| upper == *exact)
            || ["LLAMA_", "LLAMACPP_", "GGML_", "AIP_", "MTMD_"]
                .iter()
                .any(|prefix| upper.starts_with(prefix))
        {
            return Err(io::Error::other(format!(
                "broker-pipe worker inherited credential or override variable {upper}"
            )));
        }
    }
    if std::env::var_os("SystemRoot").is_none() || std::env::var_os("LOCALAPPDATA").is_none() {
        return Err(io::Error::other(
            "broker-pipe worker lacked minimal SystemRoot/LOCALAPPDATA environment",
        ));
    }
    broker_pipe_temp()
}

fn broker_pipe_probe(args: &[OsString]) -> io::Result<()> {
    if let Err(error) = broker_pipe_authority(args) {
        fs::write("broker-pipe-error.txt", error.to_string())?;
        return Err(error);
    }
    let mut err = io::stderr().lock();
    err.write_all(b"broker-pipe-stderr-marker\n")?;
    err.flush()?;
    drop(err);

    let mut payload = Vec::new();
    io::stdin().lock().take(131_080).read_to_end(&mut payload)?;
    if payload.len() != 131_079 {
        return Err(io::Error::other("broker-pipe input length or EOF changed"));
    }
    let mut output = io::stdout().lock();
    output.write_all(b"SB2OKAY1")?;
    output.write_all(&payload)?;
    output.flush()
}

fn broker_pipe_storage_probe() -> io::Result<()> {
    broker_pipe_temp()?;
    let mut cmd = [0_u8; 1];
    let mut input = io::stdin().lock();
    loop {
        match input.read(&mut cmd) {
            Ok(0) => break,
            Ok(_) => match cmd[0] {
                b'1' => {
                    fs::write("scratch-cache.bin", vec![0x41_u8; 8_192])?;
                    fs::write(
                        std::env::temp_dir().join("temp-cache.bin"),
                        vec![0x42_u8; 4_096],
                    )?;
                    let mut output = io::stdout().lock();
                    output.write_all(b"phase1\n")?;
                    output.flush()?;
                }
                b'2' => {
                    let burst = std::env::temp_dir().join("burst");
                    fs::create_dir(&burst)?;
                    for index in 0..1_030_usize {
                        fs::write(burst.join(format!("f{index}.tmp")), [])?;
                    }
                    let mut output = io::stdout().lock();
                    output.write_all(b"phase2\n")?;
                    output.flush()?;
                }
                b'3' => break,
                other => {
                    return Err(io::Error::other(format!(
                        "unexpected storage probe command byte {other}"
                    )));
                }
            },
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(feature = "containment")]
fn broker_pipe_owner() -> io::Result<()> {
    let directory = std::env::current_dir()?;
    let scratch = directory.join("scratch");
    fs::create_dir(&scratch)?;
    let executable = std::env::current_exe()?;
    let (process, _child_stdin, mut child_stdout) = OwnedProcess::start_sandboxed_broker_pipe(
        &ProcessSpec {
            executable: executable.clone(),
            arguments: vec![OsString::from("sandbox-broker-pipe-wait")],
            working_directory: scratch.clone(),
            stdout: directory.join("owned.stdout"),
            stderr: directory.join("owned.stderr"),
            memory_limit_bytes: 256 * 1024 * 1024,
            active_process_limit: 1,
        },
        &SandboxPolicy {
            readonly_paths: vec![executable],
            writable_directory: scratch,
        },
    )?;
    let mut alive = [0_u8; 6];
    child_stdout.read_exact(&mut alive)?;
    if &alive != b"alive\n" {
        return Err(io::Error::other(
            "unexpected alive marker from broker-pipe worker",
        ));
    }
    fs::write(
        "sandbox-broker-pipe-owner-ready.tmp",
        format!(
            "{}\n{}\n",
            process.id(),
            process_creation_file_time(process.id())?
        ),
    )?;
    fs::rename(
        "sandbox-broker-pipe-owner-ready.tmp",
        "sandbox-broker-pipe-owner-ready.txt",
    )?;
    wait_forever();
    Ok(())
}

fn broker_pipe_wait() -> io::Result<()> {
    let mut output = io::stdout().lock();
    output.write_all(b"alive\n")?;
    output.flush()?;
    drop(output);
    let mut err = io::stderr().lock();
    err.write_all(b"stderr-alive\n")?;
    err.flush()?;
    drop(err);
    wait_forever();
    Ok(())
}

fn broker_pipe_sections_probe() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut count_bytes = [0_u8; 4];
    input.read_exact(&mut count_bytes)?;
    let count = usize::try_from(u32::from_le_bytes(count_bytes)).map_err(io::Error::other)?;
    if count > 8 {
        return Err(io::Error::other("section count exceeded maximum bound"));
    }
    let mut output = io::stdout().lock();
    for _ in 0..count {
        let mut entry = [0_u8; 16];
        input.read_exact(&mut entry)?;
        let handle = u64::from_le_bytes(
            entry[0..8]
                .try_into()
                .map_err(|_| io::Error::other("invalid handle slice"))?,
        );
        let byte_len = u64::from_le_bytes(
            entry[8..16]
                .try_into()
                .map_err(|_| io::Error::other("invalid byte_len slice"))?,
        );
        let bytes = read_and_close_readonly_section(handle, byte_len)?;
        let len_u32 = u32::try_from(bytes.len()).map_err(io::Error::other)?;
        output.write_all(&len_u32.to_le_bytes())?;
        output.write_all(&bytes)?;
    }
    output.flush()?;
    drop(output);
    let mut err = io::stderr().lock();
    err.write_all(b"stderr-alive\n")?;
    err.flush()?;
    Ok(())
}

#[allow(
    unsafe_code,
    reason = "Maps and closes duplicated PAGE_READONLY section handles inside the contained test probe."
)]
fn read_and_close_readonly_section(handle: u64, byte_len: u64) -> io::Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_ACCESS_DENIED, HANDLE};
    use windows_sys::Win32::System::Memory::{
        FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
    };

    let len = usize::try_from(byte_len).map_err(io::Error::other)?;
    if len == 0 {
        return Err(io::Error::other("section byte length must be nonzero"));
    }
    let raw_usize = usize::try_from(handle).map_err(io::Error::other)?;
    let section: HANDLE = std::ptr::without_provenance_mut(raw_usize);

    // Verify write mapping is denied before mapping read-only.
    // SAFETY: `section` is a duplicated section handle in this process; probing FILE_MAP_WRITE
    // checks access attenuation and fails with ERROR_ACCESS_DENIED on a read-only grant.
    let write_view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 1) };
    if !write_view.Value.is_null() {
        // SAFETY: `write_view` was returned by MapViewOfFile and must be unmapped before failing.
        let _ = unsafe { UnmapViewOfFile(write_view) };
        // SAFETY: `section` is an owned handle in this process.
        let _ = unsafe { CloseHandle(section) };
        return Err(io::Error::other(
            "duplicated section unexpectedly allowed FILE_MAP_WRITE",
        ));
    }
    let write_err = io::Error::last_os_error();
    if write_err.raw_os_error() != i32::try_from(ERROR_ACCESS_DENIED).ok() {
        // SAFETY: `section` is an owned handle in this process.
        let _ = unsafe { CloseHandle(section) };
        return Err(io::Error::other(format!(
            "unexpected error probing FILE_MAP_WRITE: {write_err}"
        )));
    }

    // SAFETY: `section` holds SECTION_MAP_READ over at least `len` bytes.
    let read_view = unsafe { MapViewOfFile(section, FILE_MAP_READ, 0, 0, len) };
    if read_view.Value.is_null() {
        let err = io::Error::last_os_error();
        // SAFETY: `section` is an owned handle in this process.
        let _ = unsafe { CloseHandle(section) };
        return Err(err);
    }
    // SAFETY: `read_view.Value` points to `len` immutable mapped bytes until UnmapViewOfFile.
    let bytes = unsafe { std::slice::from_raw_parts(read_view.Value.cast::<u8>(), len) }.to_vec();
    // SAFETY: `read_view` was returned by MapViewOfFile and is no longer borrowed.
    let unmapped = unsafe { UnmapViewOfFile(read_view) };
    if unmapped == 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `section` is an owned handle in this process.
        let _ = unsafe { CloseHandle(section) };
        return Err(err);
    }
    // SAFETY: `section` is an owned handle duplicated into this process and has no other owner.
    if unsafe { CloseHandle(section) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(bytes)
}
