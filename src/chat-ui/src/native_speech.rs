//! Shared ownership and memory isolation for explicitly requested native speech.
#![forbid(unsafe_code)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "Only the native speech adapters and worker use this shared owner."
)]

use crate::canary::{Call, Failure};
use bonsai_windows_credentials::PrivateDirectory;
use bonsai_windows_process::{
    MAX_WORKER_PRIVATE_STORAGE_BYTES, MAX_WORKER_PRIVATE_STORAGE_ENTRIES, OwnedProcess,
    ProcessSpec, SandboxPolicy, available_memory_bytes, listener_process_id,
};
use std::{
    ffi::OsString,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

const GIB: u64 = 1024 * 1024 * 1024;
const START_AVAILABLE: u64 = 9 * GIB;
const RUNNING_RESERVE: u64 = 5 * GIB;
const SERVICE_COMMIT_LIMIT: usize = 16 * 1024 * 1024 * 1024;
const RESOURCE_POLL: Duration = Duration::from_millis(25);
const RESOURCE_STOP: Duration = Duration::from_secs(5);
const LOW_MEMORY: u8 = 1;
const MEMORY_UNAVAILABLE: u8 = 2;
const STORAGE_LIMIT: u8 = 3;
const STORAGE_CHECK_EVERY: u32 = 40;

fn sandbox_support_failure_for(kind: io::ErrorKind, reboot_pending: bool) -> Failure {
    if kind == io::ErrorKind::InvalidInput {
        Failure::Message(
            "The speech sandbox rejected inherited service credentials. Restart the app from a terminal or app session without service credentials in its parent environment. Text chat remains available.",
        )
    } else if reboot_pending {
        Failure::Message(
            "Windows Update has a pending restart required for the speech sandbox. Restart Windows, then reopen Bonsai. Text chat remains available.",
        )
    } else {
        Failure::Message(
            "The required native Windows sandbox is unavailable for speech. Update Windows to a build with process containment and container-hosted loopback support, then restart Windows. Text chat remains available.",
        )
    }
}

fn sandbox_start_failure_for(error: &io::Error, reboot_pending: bool) -> Failure {
    if !bonsai_windows_process::process_start_cleanup_unconfirmed(error)
        && error.kind() == io::ErrorKind::Unsupported
    {
        sandbox_support_failure_for(io::ErrorKind::Unsupported, reboot_pending)
    } else {
        Failure::Message(
            "Could not apply the native speech sandbox or start its executable. Check the retained service evidence; text chat remains available.",
        )
    }
}

#[cfg(test)]
fn sandbox_support_failure(kind: io::ErrorKind) -> Failure {
    sandbox_support_failure_for(kind, false)
}

#[cfg(test)]
fn sandbox_start_failure(kind: io::ErrorKind) -> Failure {
    sandbox_start_failure_for(&io::Error::from(kind), false)
}

/// Fixed native executable and local GGUF artifacts; no arbitrary arguments.
#[derive(Clone)]
pub(crate) struct Launch {
    pub(crate) executable: PathBuf,
    pub(crate) model: PathBuf,
    pub(crate) codec: Option<PathBuf>,
    pub(crate) voice_model: Option<PathBuf>,
    pub(crate) quantization: Option<String>,
    pub(crate) no_weight_edit: bool,
    pub(crate) threads: Option<usize>,
    pub(crate) evidence: PathBuf,
}

impl Launch {
    pub(crate) fn uses_voice_design_edit(&self) -> bool {
        self.voice_model.is_some()
            && !self.no_weight_edit
            && self.quantization.as_deref().unwrap_or("Q8_0") == "Q8_0"
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self
            .quantization
            .as_deref()
            .is_some_and(|value| !matches!(value, "Q8_0" | "Q4_K_M"))
            || self
                .threads
                .is_some_and(|value| !(1..=256).contains(&value))
            || (self.codec.is_none() && self.quantization.is_some())
            || self.codec.is_some() != self.voice_model.is_some()
        {
            return Err(
                "Native TTS needs both codec and Base voice models, a supported quantization and bounded thread count.",
            );
        }
        for path in [&self.executable, &self.model, &self.evidence]
            .into_iter()
            .chain(self.codec.iter())
            .chain(self.voice_model.iter())
        {
            bonsai_windows_credentials::validate_external_path(path)
                .map_err(|_| "Use existing expanded absolute native speech paths outside Git.")?;
        }
        if !self.executable.is_file()
            || !self
                .executable
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
            || !self.evidence.is_dir()
            || !self.model.is_file()
            || !self
                .model
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            || self
                .codec
                .iter()
                .chain(self.voice_model.iter())
                .any(|codec| {
                    !codec.is_file()
                        || !codec
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                })
        {
            return Err(
                "Native speech requires its executable, existing GGUF artifacts and evidence directory.",
            );
        }
        Ok(())
    }

    fn specification(
        &self,
        key_file: &Path,
        port: u16,
    ) -> Result<(ProcessSpec, SandboxPolicy, PrivateDirectory), Failure> {
        self.validate().map_err(Failure::Message)?;
        let directory = PrivateDirectory::create(&self.evidence).map_err(|_| {
            Failure::Message("Could not create the private native speech evidence lane.")
        })?;
        let working_directory = directory.path().join("worker");
        fs::create_dir(&working_directory).map_err(|_| {
            Failure::Message("Could not create the native speech worker directory.")
        })?;
        let mut arguments = vec![
            OsString::from("--model"),
            self.model.clone().into_os_string(),
        ];
        if let Some(codec) = &self.codec {
            arguments.extend([OsString::from("--codec"), codec.clone().into_os_string()]);
        }
        if let Some(voice_model) = &self.voice_model {
            arguments.extend([
                OsString::from("--voice-model"),
                voice_model.clone().into_os_string(),
            ]);
            if self.uses_voice_design_edit() {
                arguments.push("--voice-design-edit".into());
            }
        }
        if let Some(quantization) = &self.quantization {
            arguments.extend([
                OsString::from("--quantization"),
                OsString::from(quantization),
            ]);
        }
        if let Some(threads) = self.threads {
            arguments.extend([
                OsString::from("--threads"),
                OsString::from(threads.to_string()),
            ]);
        }
        arguments.extend([
            OsString::from("--token-file"),
            key_file.as_os_str().to_owned(),
            OsString::from("--port"),
            OsString::from(port.to_string()),
        ]);
        let specification = ProcessSpec {
            executable: self.executable.clone(),
            arguments,
            working_directory: working_directory.clone(),
            stdout: directory.path().join("service.stdout"),
            stderr: directory.path().join("service.stderr"),
            memory_limit_bytes: SERVICE_COMMIT_LIMIT,
            active_process_limit: 1,
        };
        let mut readonly_paths = vec![
            self.executable.clone(),
            self.model.clone(),
            key_file.to_owned(),
        ];
        readonly_paths.extend(self.codec.iter().cloned());
        readonly_paths.extend(self.voice_model.iter().cloned());
        readonly_paths.sort();
        readonly_paths.dedup();
        let policy = SandboxPolicy {
            readonly_paths,
            writable_directory: working_directory,
        };
        Ok((specification, policy, directory))
    }
}

/// A worker-owned channel for value-free service lifecycle diagnostics.
pub(crate) type DiagnosticSink = std::sync::mpsc::Sender<crate::speech::Event>;

fn service_diagnostic(directory: &Path, exit: Option<u32>) -> String {
    let status = exit.map_or_else(
        || "starting; exit status pending".to_owned(),
        |code| format!("stopped; exit code {code} (0x{code:08X})"),
    );
    format!(
        "Local speech service {status}. Retained evidence: {}. Logs: service.stdout and service.stderr. Credential files are not included.",
        directory.display()
    )
}

/// Retaining this owner bounds one speech process independently of text chat.
pub(crate) struct Service {
    process: Arc<OwnedProcess>,
    resource_status: Arc<AtomicU8>,
    stop_monitor: Sender<()>,
    monitor: Option<JoinHandle<()>>,
    // Retain the owner-only evidence directory until the Job and monitor stop.
    _sandbox_directory: Option<PrivateDirectory>,
    diagnostic_sink: Option<DiagnosticSink>,
    evidence_directory: Option<PathBuf>,
    exit_reported: AtomicBool,
}

impl Service {
    /// Cancellation precedes port checks, evidence creation and model loading.
    pub(crate) fn start(
        launch: &Launch,
        key_file: &Path,
        port: u16,
        generation: u64,
        current: &AtomicU64,
        ready: impl FnMut() -> Result<(), Failure>,
    ) -> Result<Self, Failure> {
        Self::start_observed(launch, key_file, port, generation, current, ready, None)
    }

    /// Start the service while retaining only lifecycle metadata in diagnostics.
    pub(crate) fn start_observed(
        launch: &Launch,
        key_file: &Path,
        port: u16,
        generation: u64,
        current: &AtomicU64,
        mut ready: impl FnMut() -> Result<(), Failure>,
        diagnostic_sink: Option<DiagnosticSink>,
    ) -> Result<Self, Failure> {
        let call = Call::new(generation, current, Duration::from_mins(15));
        call.check()?;
        if listener_process_id(port)
            .map_err(|_| Failure::Message("Could not check the local speech port."))?
            .is_some()
        {
            return Err(Failure::Message(
                "Speech could not start because another local process is using its connection. Close any other copies of Bonsai, then select the speaker button to try again. Text chat remains available.",
            ));
        }
        admit_memory(available_memory_bytes().map_err(|_| Failure::Message("Could not check available memory before loading speech. Text chat remains available."))?)?;
        call.check()?;
        let (specification, policy, directory) = launch.specification(key_file, port)?;
        let evidence_directory = directory.path().to_owned();
        if let Some(record) = &diagnostic_sink {
            let _sent = record.send(crate::speech::Event::Diagnostic(service_diagnostic(
                &evidence_directory,
                None,
            )));
        }
        let process =
            OwnedProcess::start_sandboxed_minimal(&specification, &policy).map_err(|error| {
                sandbox_start_failure_for(&error, bonsai_windows_process::windows_reboot_pending())
            })?;
        let mut service = Self::monitored_in(
            Arc::new(process),
            available_memory_bytes,
            |process| {
                process
                    .check_private_storage_budget(
                        MAX_WORKER_PRIVATE_STORAGE_BYTES,
                        MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
                    )
                    .map(|_| ())
            },
            Some(directory),
        )?;
        service.diagnostic_sink = diagnostic_sink;
        service.evidence_directory = Some(evidence_directory);
        loop {
            call.check()?;
            service.check()?;
            if matches!(listener_process_id(port), Ok(None)) {
                thread::sleep(Duration::from_millis(15));
                continue;
            }
            match ready() {
                Ok(()) => {
                    service.check_listener(port)?;
                    call.check()?;
                    service.check()?;
                    return Ok(service);
                }
                Err(Failure::Cancelled) => return Err(Failure::Cancelled),
                Err(Failure::Message(_)) => thread::sleep(Duration::from_millis(15)),
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn monitored(
        process: Arc<OwnedProcess>,
        available: impl FnMut() -> io::Result<u64> + Send + 'static,
    ) -> Result<Self, Failure> {
        Self::monitored_in(process, available, |_| Ok(()), None)
    }

    #[cfg(test)]
    pub(crate) fn monitored_with_storage(
        process: Arc<OwnedProcess>,
        available: impl FnMut() -> io::Result<u64> + Send + 'static,
        check_storage: impl FnMut(&OwnedProcess) -> io::Result<()> + Send + 'static,
    ) -> Result<Self, Failure> {
        Self::monitored_in(process, available, check_storage, None)
    }

    fn monitored_in(
        process: Arc<OwnedProcess>,
        available: impl FnMut() -> io::Result<u64> + Send + 'static,
        check_storage: impl FnMut(&OwnedProcess) -> io::Result<()> + Send + 'static,
        directory: Option<PrivateDirectory>,
    ) -> Result<Self, Failure> {
        let resource_status = Arc::new(AtomicU8::new(0));
        let (stop_monitor, stopped) = mpsc::channel();
        let monitored_process = Arc::clone(&process);
        let status = Arc::clone(&resource_status);
        let monitor = thread::Builder::new()
            .name("bonsai-speech-memory".to_owned())
            .spawn(move || {
                monitor_resources(
                    &monitored_process,
                    &status,
                    &stopped,
                    available,
                    check_storage,
                )
            })
            .map_err(|_| {
                let _stopped = process.stop(RESOURCE_STOP);
                Failure::Message(
                    "Could not start native speech memory monitoring. Text chat remains available.",
                )
            })?;
        Ok(Self {
            process,
            resource_status,
            stop_monitor,
            monitor: Some(monitor),
            _sandbox_directory: directory,
            diagnostic_sink: None,
            evidence_directory: None,
            exit_reported: AtomicBool::new(false),
        })
    }

    pub(crate) fn check_listener(&self, port: u16) -> Result<(), Failure> {
        self.check()?;
        if listener_process_id(port).ok().flatten() != Some(self.process.id()) {
            return Err(Failure::Message(
                "The authenticated speech listener does not belong to the owned native service.",
            ));
        }
        Ok(())
    }

    pub(crate) fn check(&self) -> Result<(), Failure> {
        match self.resource_status.load(Ordering::Acquire) {
            LOW_MEMORY => {
                return Err(Failure::Message(
                    "Speech stopped because it was using memory needed to keep text chat running. Close other apps and try again; completed answers are retained.",
                ));
            }
            MEMORY_UNAVAILABLE => {
                return Err(Failure::Message(
                    "Speech stopped because available memory could not be checked. Text chat remains available.",
                ));
            }
            STORAGE_LIMIT => {
                return Err(Failure::Message(
                    "Speech stopped after exceeding its private storage limit. Text chat and completed answers remain available.",
                ));
            }
            _ => {}
        }
        if let Some(exit_code) = self
            .process
            .try_wait()
            .map_err(|_| Failure::Message("Could not inspect the native speech process."))?
        {
            if !self.exit_reported.swap(true, Ordering::AcqRel)
                && let (Some(record), Some(directory)) =
                    (&self.diagnostic_sink, &self.evidence_directory)
            {
                let _sent = record.send(crate::speech::Event::Diagnostic(service_diagnostic(
                    directory,
                    Some(exit_code),
                )));
            }
            if self
                .process
                .peak_job_memory_bytes()
                .is_ok_and(|peak| peak >= SERVICE_COMMIT_LIMIT)
            {
                return Err(Failure::Message(
                    "Speech stopped after reaching its memory limit. Text chat and completed answers remain available.",
                ));
            }
            return Err(Failure::Message(
                "Speech stopped unexpectedly. Select the response's speaker button to try again. Text chat remains available; service details are kept in Settings > Application > Diagnostics.",
            ));
        }
        Ok(())
    }

    /// Confirm a warm service and its monitor stopped before a model change.
    pub(crate) fn shutdown(&mut self) -> io::Result<()> {
        let Some(monitor) = self.monitor.take() else {
            return Ok(());
        };
        let stopped = self.process.stop(RESOURCE_STOP);
        let _sent = self.stop_monitor.send(());
        let joined = monitor
            .join()
            .map_err(|_| io::Error::other("The speech monitor stopped unexpectedly."));
        stopped.and(joined)
    }
}

fn monitor_resources(
    process: &OwnedProcess,
    status: &AtomicU8,
    stopped: &Receiver<()>,
    mut available: impl FnMut() -> io::Result<u64>,
    mut check_storage: impl FnMut(&OwnedProcess) -> io::Result<()>,
) {
    let mut storage_tick = 0_u32;
    loop {
        let mut failure = match available() {
            Ok(bytes) if bytes >= RUNNING_RESERVE => 0,
            Ok(_) => LOW_MEMORY,
            Err(_) => MEMORY_UNAVAILABLE,
        };
        if failure == 0 && storage_tick == 0 && check_storage(process).is_err() {
            failure = STORAGE_LIMIT;
        }
        if failure != 0 {
            status.store(failure, Ordering::Release);
            let _stopped = process.stop(RESOURCE_STOP);
            return;
        }
        storage_tick = (storage_tick + 1) % STORAGE_CHECK_EVERY;
        match stopped.recv_timeout(RESOURCE_POLL) {
            Ok(()) | Err(RecvTimeoutError::Disconnected) => return,
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

const fn admit_memory(available: u64) -> Result<(), Failure> {
    if available < START_AVAILABLE {
        return Err(Failure::Message(
            "Speech needs 9 GiB of available memory before loading alongside Bonsai. Close other apps and try again; text chat and completed answers are retained.",
        ));
    }
    Ok(())
}

impl Drop for Service {
    fn drop(&mut self) {
        let _stopped = self.shutdown();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{Failure, GIB, RUNNING_RESERVE, START_AVAILABLE, Service, admit_memory};
    use bonsai_windows_process::{OwnedProcess, ProcessSpec, ToolProcessSpec};
    use std::{
        ffi::OsString,
        fs, io,
        io::Read as _,
        path::{Path, PathBuf},
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn retained_service_diagnostics_preserve_exit_status_and_fixed_log_selection() {
        let directory = Path::new("C:/Local data/Owner's speech evidence");
        let pending = super::service_diagnostic(directory, None);
        assert!(pending.contains("exit status pending"));
        let stopped = super::service_diagnostic(directory, Some(0xc000_0135));
        assert!(stopped.contains("0xC0000135"));
        assert!(stopped.contains("3221225781"));
        for value in [&pending, &stopped] {
            assert!(value.contains(&directory.display().to_string()));
            assert!(value.contains("service.stdout and service.stderr"));
            assert!(!value.contains("--token-file"));
            assert!(!value.contains("Start its service"));
        }
    }

    const RESOURCE_READY: &str = "BONSAI_RESOURCE_GUARD_READY";

    const RESOURCE_SOURCE: &str = r#"#![forbid(unsafe_code)]
fn main() -> std::io::Result<()> {
    use std::io::{Read as _, Write as _};
    if let Some(key_path) = std::env::args_os().nth(1) {
        let key = std::fs::read_to_string(key_path)?;
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
        println!("BONSAI_RESOURCE_GUARD_READY {}", listener.local_addr()?.port());
        std::io::stdout().flush()?;
        for stream in listener.incoming() {
            let mut stream = stream?;
            stream.set_read_timeout(Some(std::time::Duration::from_secs(5)))?;
            let mut header = Vec::new();
            while !header.ends_with(b"\r\n\r\n") && header.len() < 16 * 1024 {
                let mut byte = [0];
                stream.read_exact(&mut byte)?;
                header.push(byte[0]);
            }
            let header = String::from_utf8(header).map_err(std::io::Error::other)?;
            if !header.lines().any(|line| line == format!("Authorization: Bearer {key}")) {
                return Err(std::io::Error::other("Fixture authorization missing"));
            }
            let length = header.lines().find_map(|line| line.strip_prefix("Content-Length: "))
                .ok_or_else(|| std::io::Error::other("Fixture request length missing"))?
                .parse::<usize>().map_err(std::io::Error::other)?;
            if length > 1024 * 1024 {
                return Err(std::io::Error::other("Fixture request too large"));
            }
            let mut body = vec![0; length];
            stream.read_exact(&mut body)?;
            let response = if header.starts_with("GET /health HTTP/1.1\r\n") {
                "{\"model\":\"Qwen/Qwen3-ASR-1.7B\",\"ready\":true,\"sample_rate\":16000,\"max_clip_seconds\":30,\"input_format\":\"pcm_s16le_wav\",\"channels\":1}"
            } else if header.starts_with("POST /v1/audio/transcriptions HTTP/1.1\r\n")
                && body.windows(4).any(|bytes| bytes == b"RIFF") {
                "{\"model\":\"Qwen/Qwen3-ASR-1.7B\",\"text\":\"fresh request\"}"
            } else {
                return Err(std::io::Error::other("Unexpected fixture request"));
            };
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len())?;
            stream.flush()?;
        }
        return Ok(());
    }
    println!("BONSAI_RESOURCE_GUARD_READY");
    std::io::stdout().flush()?;
    std::thread::sleep(std::time::Duration::from_secs(30));
    Ok(())
}
"#;

    fn resource_guard_linker(compiler: &Path) -> io::Result<PathBuf> {
        let linker = compiler
            .parent()
            .and_then(Path::parent)
            .map(|sysroot| sysroot.join("lib/rustlib/aarch64-pc-windows-msvc/bin/rust-lld.exe"))
            .ok_or_else(|| io::Error::other("Resource fixture compiler has no toolchain root"))?;
        if !linker.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "Bundled resource fixture linker is missing: {}",
                    linker.display()
                ),
            ));
        }
        Ok(linker)
    }

    #[test]
    fn resource_guard_does_not_fall_back_when_bundled_lld_is_missing() -> io::Result<()> {
        let directory = crate::test_directory("ResourceGuard-MissingLinker")?;
        let result = resource_guard_linker(&directory.join("bin/rustc.exe"));
        fs::remove_dir(directory)?;
        assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::NotFound));
        Ok(())
    }

    fn build_resource_guard_template() -> io::Result<PathBuf> {
        // The GUI test executable imports Windows presentation DLLs and cannot
        // initialize under worker Win32k denial. Compile a std-only fixture with
        // the compiler beside the pinned Cargo that built this test instead.
        let compiler = Path::new(env!("CARGO")).with_file_name("rustc.exe");
        let lld = resource_guard_linker(&compiler)?;
        let template_dir = crate::test_directory("ResourceGuard-Template")?;
        let source = template_dir.join("resource_guard.rs");
        let executable = template_dir.join("resource_guard.exe");
        fs::write(&source, RESOURCE_SOURCE)?;
        let built = (|| {
            let arguments = vec![
                OsString::from("--edition=2024"),
                OsString::from("-C"),
                OsString::from("debuginfo=0"),
                OsString::from("-C"),
                OsString::from(format!("linker={}", lld.display())),
                OsString::from("-C"),
                OsString::from("linker-flavor=lld-link"),
                source.clone().into_os_string(),
                OsString::from("-o"),
                executable.clone().into_os_string(),
            ];
            let process = OwnedProcess::start_tool(&ToolProcessSpec {
                executable: compiler,
                arguments,
                working_directory: template_dir.clone(),
                stdout: template_dir.join("compiler.stdout"),
                stderr: template_dir.join("compiler.stderr"),
                environment: std::collections::BTreeMap::new(),
            })?;
            let exit = process.wait_for_exit(Duration::from_secs(30))?;
            if exit != Some(0) || !executable.is_file() {
                process.stop(Duration::from_secs(5))?;
                return Err(io::Error::other(format!(
                    "Headless resource fixture compilation failed with {exit:?}:\n{}",
                    resource_evidence(&template_dir, "compiler")
                )));
            }
            Ok(())
        })();
        let removed = fs::remove_file(source);
        let _ = fs::remove_file(template_dir.join("compiler.stdout"));
        let _ = fs::remove_file(template_dir.join("compiler.stderr"));
        if let Err(err) = built.and(removed) {
            let _ = fs::remove_dir_all(&template_dir);
            return Err(err);
        }
        Ok(executable)
    }

    pub(crate) fn resource_guard_executable(directory: &Path) -> io::Result<PathBuf> {
        static TEMPLATE: std::sync::OnceLock<Result<PathBuf, String>> = std::sync::OnceLock::new();
        let template = TEMPLATE
            .get_or_init(|| build_resource_guard_template().map_err(|error| error.to_string()));
        let template = match template {
            Ok(path) => path,
            Err(message) => return Err(io::Error::other(message.clone())),
        };
        let executable = directory.join("resource_guard.exe");
        if fs::hard_link(template, &executable).is_err() {
            fs::copy(template, &executable)?;
        }
        Ok(executable)
    }

    fn resource_evidence(directory: &Path, name: &str) -> String {
        ["stdout", "stderr"]
            .map(|stream| {
                let mut text = String::new();
                let read = fs::File::open(directory.join(format!("{name}.{stream}")))
                    .and_then(|file| file.take(8192).read_to_string(&mut text));
                format!(
                    "{stream}: {}",
                    read.map_or_else(|error| error.to_string(), |_| text)
                )
            })
            .join("\n")
    }

    pub(crate) fn await_resource_ready(
        process: &OwnedProcess,
        directory: &Path,
        name: &str,
    ) -> io::Result<()> {
        let started = Instant::now();
        let deadline = started + Duration::from_secs(5);
        let stdout_path = directory.join(format!("{name}.stdout"));
        let mut stdout_text = String::new();
        loop {
            if let Some(exit) = process.try_wait()? {
                return Err(io::Error::other(format!(
                    "Resource fixture {name} exited before readiness with 0x{exit:08x}:\n{}",
                    resource_evidence(directory, name)
                )));
            }
            stdout_text.clear();
            if fs::File::open(&stdout_path)
                .and_then(|file| file.take(8192).read_to_string(&mut stdout_text))
                .is_ok()
                && stdout_text.contains(RESOURCE_READY)
            {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(io::Error::other(format!(
                    "Resource fixture {name} did not become ready:\n{}",
                    resource_evidence(directory, name)
                )));
            }
            let elapsed = now.saturating_duration_since(started);
            let step = if elapsed < Duration::from_millis(25) {
                Duration::from_millis(1)
            } else if elapsed < Duration::from_millis(250) {
                Duration::from_millis(5)
            } else {
                Duration::from_millis(10)
            };
            thread::sleep(step);
        }
    }

    #[test]
    fn designed_voice_model_is_required_and_granted_to_the_owned_worker() -> io::Result<()> {
        let directory = crate::test_directory("TTS-VoiceLaunch")?;
        let executable = directory.join("tts.exe");
        let model = directory.join("design.gguf");
        let codec = directory.join("codec.gguf");
        let voice = directory.join("base.gguf");
        let key = directory.join("token.key");
        for path in [&executable, &model, &codec, &voice, &key] {
            fs::write(path, b"fixture")?;
        }
        let mut launch = super::Launch {
            executable,
            model,
            codec: Some(codec),
            voice_model: Some(voice.clone()),
            quantization: None,
            no_weight_edit: false,
            threads: None,
            evidence: directory,
        };
        let (specification, policy, _private) = launch
            .specification(&key, 8767)
            .map_err(|_| io::Error::other("Could not prepare the synthetic speech worker"))?;
        assert!(
            specification
                .arguments
                .array_windows()
                .any(|[flag, value]| flag == "--voice-model" && value == voice.as_os_str())
        );
        assert!(policy.readonly_paths.contains(&voice));
        assert!(
            specification
                .arguments
                .iter()
                .any(|arg| arg == "--voice-design-edit")
        );
        for (disabled, quantization) in [(true, "Q8_0"), (false, "Q4_K_M")] {
            launch.no_weight_edit = disabled;
            launch.quantization = Some(quantization.into());
            let (spec, _, _private) = launch
                .specification(&key, 8767)
                .map_err(|_| io::Error::other("Could not prepare TTS rollback"))?;
            assert!(
                !spec
                    .arguments
                    .iter()
                    .any(|arg| arg == "--voice-design-edit")
            );
        }
        launch.voice_model = None;
        assert!(launch.validate().is_err());
        Ok(())
    }

    #[test]
    fn speech_sandbox_guidance_distinguishes_parent_credentials_from_native_support() {
        assert!(
            matches!(super::sandbox_support_failure(io::ErrorKind::InvalidInput),
                Failure::Message(message) if message.contains("parent environment") && !message.contains("Update Windows"))
        );
        for kind in [io::ErrorKind::Unsupported, io::ErrorKind::Other] {
            assert!(matches!(super::sandbox_support_failure(kind),
                    Failure::Message(message) if message.contains("Update Windows") && message.contains("loopback")));
        }
        assert!(
            matches!(super::sandbox_start_failure(io::ErrorKind::Unsupported),
                Failure::Message(message) if message.contains("Update Windows") && message.contains("loopback"))
        );
        assert!(matches!(
            super::sandbox_start_failure_for(&io::Error::from(io::ErrorKind::Unsupported), true),
            Failure::Message(message) if message.contains("pending restart") && message.contains("Restart Windows")
        ));
        for kind in [io::ErrorKind::InvalidInput, io::ErrorKind::PermissionDenied] {
            assert!(matches!(super::sandbox_start_failure(kind),
                    Failure::Message(message) if message.contains("retained service evidence") && !message.contains("parent environment")));
        }
    }
    #[test]
    fn speech_memory_admission_preserves_room_for_the_running_chat_model() {
        assert!(admit_memory(START_AVAILABLE).is_ok());
        assert!(admit_memory(START_AVAILABLE - 1).is_err());
        assert!(admit_memory(RUNNING_RESERVE).is_err());
        assert!(admit_memory(4 * GIB).is_err());
    }

    #[test]
    fn speech_memory_monitor_stops_only_its_owned_service() -> io::Result<()> {
        let directory = crate::test_directory("TTS-Memory")?;
        let executable = resource_guard_executable(&directory)?;
        let start = |name: &str| {
            let process = OwnedProcess::start(&ProcessSpec {
                executable: executable.clone(),
                arguments: Vec::new(),
                working_directory: directory.clone(),
                stdout: directory.join(format!("{name}.stdout")),
                stderr: directory.join(format!("{name}.stderr")),
                memory_limit_bytes: 512 * 1024 * 1024,
                active_process_limit: 1,
            })?;
            await_resource_ready(&process, &directory, name)?;
            Ok::<_, io::Error>(process)
        };
        let unrelated = start("independent-chat-sentinel")?;
        let speech = Service::monitored(std::sync::Arc::new(start("speech")?), || {
            Ok(RUNNING_RESERVE - 1)
        })
        .map_err(|_| io::Error::other("Could not start the test memory monitor"))?;
        assert!(
            speech
                .process
                .wait_for_exit(Duration::from_secs(5))?
                .is_some(),
            "Speech memory pressure did not stop the ready owned child:\n{}",
            resource_evidence(&directory, "speech")
        );
        assert!(
            matches!(speech.check(), Err(Failure::Message(message)) if message.contains("memory") && message.contains("text chat"))
        );
        let independent_exit = unrelated.try_wait()?;
        assert!(
            independent_exit.is_none(),
            "Ready independent Job exited with {independent_exit:?} after speech pressure:\n{}",
            resource_evidence(&directory, "independent-chat-sentinel")
        );
        drop(speech);
        unrelated.stop(Duration::from_secs(5))?;
        Ok(())
    }

    #[test]
    fn speech_storage_monitor_stops_only_its_owned_service() -> io::Result<()> {
        let directory = crate::test_directory("TTS-Storage")?;
        let executable = resource_guard_executable(&directory)?;
        let start = |name: &str| {
            let process = OwnedProcess::start(&ProcessSpec {
                executable: executable.clone(),
                arguments: Vec::new(),
                working_directory: directory.clone(),
                stdout: directory.join(format!("{name}.stdout")),
                stderr: directory.join(format!("{name}.stderr")),
                memory_limit_bytes: 512 * 1024 * 1024,
                active_process_limit: 1,
            })?;
            await_resource_ready(&process, &directory, name)?;
            Ok::<_, io::Error>(process)
        };
        let unrelated = start("independent-chat-sentinel")?;
        let speech = Service::monitored_with_storage(
            std::sync::Arc::new(start("speech")?),
            || Ok(RUNNING_RESERVE),
            |_| Err(io::Error::new(io::ErrorKind::InvalidData, "storage limit")),
        )
        .map_err(|_| io::Error::other("Could not start the test storage monitor"))?;
        assert!(
            speech
                .process
                .wait_for_exit(Duration::from_secs(5))?
                .is_some(),
            "Speech storage budget failure did not stop the ready owned child:\n{}",
            resource_evidence(&directory, "speech")
        );
        assert!(
            matches!(speech.check(), Err(Failure::Message(message)) if message.contains("private storage"))
        );
        let independent_exit = unrelated.try_wait()?;
        assert!(
            independent_exit.is_none(),
            "Ready independent Job exited with {independent_exit:?} after speech storage limit:\n{}",
            resource_evidence(&directory, "independent-chat-sentinel")
        );
        drop(speech);
        unrelated.stop(Duration::from_secs(5))?;
        Ok(())
    }

    #[test]
    fn speech_storage_monitor_enforces_periodic_checks_and_memory_precedence() -> io::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicU32, Ordering},
        };
        let directory = crate::test_directory("TTS-StorageCadence")?;
        let executable = resource_guard_executable(&directory)?;
        let start = |name: &str| {
            let process = OwnedProcess::start(&ProcessSpec {
                executable: executable.clone(),
                arguments: Vec::new(),
                working_directory: directory.clone(),
                stdout: directory.join(format!("{name}.stdout")),
                stderr: directory.join(format!("{name}.stderr")),
                memory_limit_bytes: 512 * 1024 * 1024,
                active_process_limit: 1,
            })?;
            await_resource_ready(&process, &directory, name)?;
            Ok::<_, io::Error>(process)
        };

        // Case 1: first tick passes; periodic wrap-around after STORAGE_CHECK_EVERY ticks catches failure.
        let calls = Arc::new(AtomicU32::new(0));
        let calls_checker = Arc::clone(&calls);
        let delayed = Service::monitored_with_storage(
            Arc::new(start("delayed-storage")?),
            || Ok(RUNNING_RESERVE),
            move |_| {
                if calls_checker.fetch_add(1, Ordering::AcqRel) == 0 {
                    Ok(())
                } else {
                    Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "delayed storage limit",
                    ))
                }
            },
        )
        .map_err(|_| io::Error::other("Could not start delayed storage monitor"))?;
        assert!(delayed.check().is_ok());
        assert!(
            delayed
                .process
                .wait_for_exit(Duration::from_secs(5))?
                .is_some(),
            "Delayed storage limit failure did not stop the owned child:\n{}",
            resource_evidence(&directory, "delayed-storage")
        );
        assert!(calls.load(Ordering::Acquire) >= 2);
        assert!(
            matches!(delayed.check(), Err(Failure::Message(message)) if message.contains("private storage"))
        );
        drop(delayed);

        // Case 2: low-memory failure takes precedence and skips the storage budget check.
        let storage_calls = Arc::new(AtomicU32::new(0));
        let storage_calls_checker = Arc::clone(&storage_calls);
        let memory_first = Service::monitored_with_storage(
            Arc::new(start("memory-precedence")?),
            || Ok(RUNNING_RESERVE - 1),
            move |_| {
                storage_calls_checker.fetch_add(1, Ordering::AcqRel);
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "storage should not run",
                ))
            },
        )
        .map_err(|_| io::Error::other("Could not start memory precedence monitor"))?;
        assert!(
            memory_first
                .process
                .wait_for_exit(Duration::from_secs(5))?
                .is_some(),
            "Low memory check did not stop the owned child:\n{}",
            resource_evidence(&directory, "memory-precedence")
        );
        assert!(
            matches!(memory_first.check(), Err(Failure::Message(message)) if message.contains("memory") && !message.contains("private storage"))
        );
        assert_eq!(storage_calls.load(Ordering::Acquire), 0);
        drop(memory_first);
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }

    #[test]
    fn asr_launch_allows_bounded_threads_and_rejects_quantization_or_invalid_threads()
    -> io::Result<()> {
        let directory = crate::test_directory("ASR-Launch")?;
        let executable = directory.join("asr.exe");
        let model = directory.join("asr.gguf");
        let key = directory.join("token.key");
        for path in [&executable, &model, &key] {
            fs::write(path, b"fixture")?;
        }
        let mut launch = super::Launch {
            executable,
            model,
            codec: None,
            voice_model: None,
            quantization: None,
            threads: Some(8),
            no_weight_edit: false,
            evidence: directory.clone(),
        };
        let (specification, policy, _private) = launch
            .specification(&key, 8766)
            .map_err(|_| io::Error::other("Could not prepare synthetic ASR worker"))?;
        assert!(
            specification
                .arguments
                .array_windows()
                .any(|[flag, value]| flag == "--threads" && value == "8")
        );
        assert_eq!(policy.readonly_paths.len(), 3);
        for bad_threads in [Some(0), Some(257)] {
            launch.threads = bad_threads;
            assert!(launch.validate().is_err());
        }
        launch.threads = Some(8);
        launch.quantization = Some("Q8_0".to_owned());
        assert!(launch.validate().is_err());
        drop(_private);
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }
}
