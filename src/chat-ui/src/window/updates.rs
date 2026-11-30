//! Cancellable installed-app updates through the trusted native maintenance tool.

use bonsai_windows_credentials::PrivateDirectory;
use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};
use eframe::egui;
use std::{
    cell::Cell,
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const STARTUP_CHECK_DELAY: Duration = Duration::from_secs(10);
const CHECK_INTERVAL: Duration = Duration::from_mins(15);
const MAX_OUTPUT: u64 = 64 * 1024;
const MAX_PROGRESS: u64 = 4 * 1024;

#[derive(Clone)]
struct Installation {
    tool: PathBuf,
    root: PathBuf,
    handoff: PathBuf,
    portable: bool,
}

impl Installation {
    fn for_launch(
        tool: &Path,
        handoff: PathBuf,
        executable: &Path,
        portable: bool,
    ) -> Option<Self> {
        let bin = executable.parent()?;
        let versions = bin.parent()?.parent()?;
        let root = versions.parent()?;
        let installation = if portable {
            if !tool.is_absolute()
                || !handoff.is_absolute()
                || root.parent()?.file_name()? != "application-bundles"
            {
                return None;
            }
            Self {
                tool: tool.into(),
                root: root.into(),
                handoff,
                portable: true,
            }
        } else {
            Self::from_startup(tool, handoff)?
        };
        if executable.file_name()? != "bonsai-chat.exe"
            || bin.file_name()? != "bin"
            || versions.file_name()? != "versions"
            || root != installation.root
        {
            return None;
        }
        Some(installation)
    }

    fn from_startup(tool: &Path, handoff: PathBuf) -> Option<Self> {
        let maintenance = tool.parent()?;
        if !tool.is_absolute()
            || tool.file_name()? != "bonsai-tools.exe"
            || maintenance.file_name()? != "maintenance"
            || !handoff.is_absolute()
        {
            return None;
        }
        Some(Self {
            tool: tool.into(),
            root: maintenance.parent()?.into(),
            handoff,
            portable: false,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    Check,
    Download,
    Install,
}

impl Operation {
    const fn name(self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::Download => "download",
            Self::Install => "install",
        }
    }

    const fn deadline(self) -> Duration {
        match self {
            Self::Check | Self::Install => Duration::from_secs(90),
            Self::Download => Duration::from_secs(300),
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Response {
    status: String,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    release_identity: Option<String>,
}

fn release_identity(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn parse_version_part<T: std::str::FromStr>(part: &str) -> Option<T> {
    (!part.is_empty()
        && !(part.len() > 1 && part.starts_with('0'))
        && part.bytes().all(|byte| byte.is_ascii_digit()))
    .then(|| part.parse().ok())
    .flatten()
}

fn parse_version(text: &str) -> Option<(u8, u8, u16)> {
    if text.len() > 13 {
        return None;
    }
    let (major, rest) = text.split_once('.')?;
    let (minor, patch) = rest.split_once('.')?;
    Some((
        parse_version_part(major)?,
        parse_version_part(minor)?,
        parse_version_part(patch)?,
    ))
}

fn newer_version(text: &str) -> bool {
    matches!(
        (parse_version(text), parse_version(env!("CARGO_PKG_VERSION"))),
        (Some(candidate), Some(current)) if candidate > current
    )
}

fn response(text: &str, operation: Operation, expected: Option<&str>) -> io::Result<Response> {
    let response: Response = serde_json::from_str(text).map_err(io::Error::other)?;
    let valid = match operation {
        Operation::Check => match response.status.as_str() {
            "available" => response.version.as_deref().is_some_and(newer_version),
            "current" | "no-release" => true,
            _ => false,
        },
        Operation::Download | Operation::Install => {
            response.status
                == if operation == Operation::Download {
                    "downloaded"
                } else {
                    "queued"
                }
                && expected.is_some_and(newer_version)
                && response.version.as_deref() == expected
        }
    };
    if !valid {
        return Err(io::Error::other(
            "The update tool returned an unexpected result.",
        ));
    }
    Ok(response)
}

fn verified_response(
    text: &str,
    operation: Operation,
    expected: Option<&str>,
    portable: bool,
) -> io::Result<Response> {
    let result = response(text, operation, expected)?;
    if portable
        && matches!(result.status.as_str(), "available" | "downloaded")
        && !result
            .release_identity
            .as_deref()
            .is_some_and(release_identity)
    {
        return Err(io::Error::other(
            "The update tool did not identify the exact verified portable release. Check for updates again.",
        ));
    }
    Ok(result)
}

fn bounded_text(path: &Path) -> io::Result<String> {
    crate::bounded_file::text(path, MAX_OUTPUT, "Update tool output exceeded its limit.")
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct DownloadProgress {
    phase: String,
    #[serde(default)]
    downloaded_bytes: u64,
    #[serde(default)]
    total_bytes: u64,
}

fn bounded_progress(path: &Path) -> Option<DownloadProgress> {
    let text = crate::bounded_file::text(path, MAX_PROGRESS, "Progress exceeded limit.").ok()?;
    serde_json::from_str(&text).ok()
}

fn format_mib(bytes: u64) -> String {
    #[expect(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        reason = "Approximate display units only; update verification enforces exact byte counts."
    )]
    let mib = bytes as f64 / (1024.0 * 1024.0);
    format!("{mib:.1} MiB")
}

struct UpdateScratch {
    directory: Option<PrivateDirectory>,
    can_cleanup: Cell<bool>,
}

impl UpdateScratch {
    fn create() -> io::Result<Self> {
        Ok(Self {
            directory: Some(PrivateDirectory::create(&std::env::temp_dir())?),
            can_cleanup: Cell::new(true),
        })
    }

    fn path(&self) -> io::Result<&Path> {
        self.directory
            .as_ref()
            .map(PrivateDirectory::path)
            .ok_or_else(|| io::Error::other("Update scratch directory already released."))
    }

    fn set_cleanup_allowed(&self, allowed: bool) {
        self.can_cleanup.set(allowed);
    }

    fn cleanup(&mut self) {
        if !self.can_cleanup.get() {
            return;
        }
        let Some(directory) = self.directory.take() else {
            return;
        };
        let path = directory.path().to_owned();
        for name in ["request.json", "stdout.json", "stderr.txt", "progress.json"] {
            let entry = path.join(name);
            if entry.try_exists().unwrap_or(false) {
                let _removed = fs::remove_file(entry);
            }
        }
        drop(directory);
        let _removed = fs::remove_dir(path);
    }
}

impl Drop for UpdateScratch {
    fn drop(&mut self) {
        self.cleanup();
    }
}

#[derive(Debug)]
struct UnconfirmedCleanup(String);

impl std::fmt::Display for UnconfirmedCleanup {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "Application update process cleanup could not be confirmed. {}",
            self.0
        )
    }
}

impl std::error::Error for UnconfirmedCleanup {}

fn unconfirmed_cleanup(detail: impl Into<String>) -> io::Error {
    io::Error::other(UnconfirmedCleanup(detail.into()))
}

fn cleanup_unconfirmed(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|source| source.is::<UnconfirmedCleanup>())
}

struct Process<'a> {
    inner: Option<OwnedProcess>,
    scratch: &'a UpdateScratch,
}

impl<'a> Process<'a> {
    fn new(inner: OwnedProcess, scratch: &'a UpdateScratch) -> Self {
        scratch.set_cleanup_allowed(false);
        Self {
            inner: Some(inner),
            scratch,
        }
    }

    fn wait_for_exit(&self, timeout: Duration) -> io::Result<Option<u32>> {
        self.inner
            .as_ref()
            .ok_or_else(|| io::Error::other("Update process already stopped."))?
            .wait_for_exit(timeout)
    }

    fn stop(&mut self, timeout: Duration) -> io::Result<()> {
        let Some(process) = self.inner.take() else {
            return Ok(());
        };
        let result = process.stop(timeout);
        if result.is_ok() {
            self.scratch.set_cleanup_allowed(true);
        }
        result
    }
}

impl Drop for Process<'_> {
    fn drop(&mut self) {
        if let Some(process) = self.inner.take()
            && process.stop(Duration::from_secs(3)).is_ok()
        {
            self.scratch.set_cleanup_allowed(true);
        }
    }
}

fn update_request(
    installation: &Installation,
    operation: Operation,
    version: Option<&str>,
    identity: Option<&str>,
    restart: bool,
    manual: bool,
    progress_path: Option<&Path>,
) -> serde_json::Value {
    let mut request = if installation.portable {
        serde_json::json!({"operation": format!("portable-{}", operation.name())})
    } else {
        serde_json::json!({"operation": operation.name(), "installationDirectory": installation.root})
    };
    if operation == Operation::Check && manual {
        request["manual"] = true.into();
    }
    if operation == Operation::Download
        && let Some(progress) = progress_path
    {
        request["progressPath"] = serde_json::json!(progress);
    }
    if let Some(version) = version.filter(|_| operation != Operation::Check) {
        request["version"] = version.into();
    }
    if operation == Operation::Install {
        request["handoffPath"] = serde_json::json!(installation.handoff);
        if installation.portable
            && let Some(identity) = identity
        {
            request["releaseIdentity"] = identity.into();
            request["restart"] = restart.into();
        }
    }
    request
}

#[expect(
    clippy::too_many_arguments,
    reason = "Update worker entry binds installation, operation, cancellation, progress, and repaint wakeup."
)]
fn execute(
    installation: &Installation,
    operation: Operation,
    version: Option<&str>,
    identity: Option<&str>,
    restart: bool,
    manual: bool,
    background: bool,
    progress: &Arc<Mutex<Option<DownloadProgress>>>,
    repaint: Option<&egui::Context>,
    cancelled: &AtomicBool,
) -> io::Result<Response> {
    let scratch = UpdateScratch::create()?;
    let directory_path = scratch.path()?.to_owned();
    let progress_path =
        (operation == Operation::Download).then(|| directory_path.join("progress.json"));
    let request = update_request(
        installation,
        operation,
        version,
        identity,
        restart,
        manual,
        progress_path.as_deref(),
    );
    let path = directory_path.join("request.json");
    fs::write(
        &path,
        serde_json::to_vec(&request).map_err(io::Error::other)?,
    )?;
    let spec = ToolProcessSpec {
        executable: installation.tool.clone(),
        arguments: vec![
            "app-update".into(),
            "--request".into(),
            path.into_os_string(),
        ],
        working_directory: directory_path.clone(),
        stdout: directory_path.join("stdout.json"),
        stderr: directory_path.join("stderr.txt"),
        environment: BTreeMap::new(),
    };
    if cancelled.load(Ordering::Acquire) {
        return Err(io::Error::other("Update operation cancelled."));
    }
    let started_process = match if background {
        OwnedProcess::start_background_tool(&spec)
    } else {
        OwnedProcess::start_tool(&spec)
    } {
        Ok(process) => process,
        Err(error) => {
            if bonsai_windows_process::process_start_cleanup_unconfirmed(&error) {
                scratch.set_cleanup_allowed(false);
                return Err(unconfirmed_cleanup(format!(
                    "Close Swift before trying another update. {error}"
                )));
            }
            return Err(error);
        }
    };
    let mut child = Process::new(started_process, &scratch);
    let started = Instant::now();
    let outcome = (|| loop {
        if cancelled.load(Ordering::Acquire) {
            return Err(io::Error::other("Update operation cancelled."));
        }
        let Some(remaining) = operation.deadline().checked_sub(started.elapsed()) else {
            return Err(io::Error::other("The update operation timed out."));
        };
        if remaining.is_zero() {
            return Err(io::Error::other("The update operation timed out."));
        }
        if fs::metadata(&spec.stdout)?.len() > MAX_OUTPUT
            || fs::metadata(&spec.stderr)?.len() > MAX_OUTPUT
        {
            return Err(io::Error::other("Update tool output exceeded its limit."));
        }
        if let Some(progress_file) = &progress_path
            && let Some(latest) = bounded_progress(progress_file)
            && let Ok(mut guard) = progress.lock()
            && guard.as_ref() != Some(&latest)
        {
            *guard = Some(latest);
            if let Some(ctx) = repaint {
                ctx.request_repaint();
            }
        }
        if let Some(code) = child.wait_for_exit(remaining.min(Duration::from_millis(250)))? {
            break Ok(code);
        }
    })();
    child.stop(Duration::from_secs(3)).map_err(|error| {
        unconfirmed_cleanup(format!("Close Swift before trying another update. {error}"))
    })?;
    let code = outcome?;
    if code != 0 {
        return Err(io::Error::other(bounded_text(&spec.stderr)?));
    }
    verified_response(
        &bounded_text(&spec.stdout)?,
        operation,
        version,
        installation.portable,
    )
}

struct Task {
    operation: Operation,
    incoming: Receiver<io::Result<Response>>,
    cancelled: Arc<AtomicBool>,
    progress: Arc<Mutex<Option<DownloadProgress>>>,
    worker: Option<JoinHandle<()>>,
}

impl Task {
    #[expect(
        clippy::too_many_arguments,
        reason = "Task launch carries installation, mode, identity, restart policy, and repaint context."
    )]
    fn start(
        installation: Installation,
        operation: Operation,
        version: Option<String>,
        identity: Option<String>,
        restart: bool,
        manual: bool,
        background: bool,
        repaint: Option<egui::Context>,
    ) -> io::Result<Self> {
        let (outgoing, incoming) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Mutex::new(None));
        let cancellation = Arc::clone(&cancelled);
        let worker_progress = Arc::clone(&progress);
        let worker = thread::Builder::new()
            .name("swift-app-update".into())
            .spawn(move || {
                let result = execute(
                    &installation,
                    operation,
                    version.as_deref(),
                    identity.as_deref(),
                    restart,
                    manual,
                    background,
                    &worker_progress,
                    repaint.as_ref(),
                    &cancellation,
                );
                let _sent = outgoing.send(result);
                if let Some(ctx) = repaint {
                    ctx.request_repaint();
                }
            })?;
        Ok(Self {
            operation,
            incoming,
            cancelled,
            progress,
            worker: Some(worker),
        })
    }

    fn cancel_for_close(&mut self) -> io::Result<()> {
        self.cancelled.store(true, Ordering::Release);
        if self
            .worker
            .take()
            .is_some_and(|worker| worker.join().is_err())
        {
            return Err(unconfirmed_cleanup(
                "The update worker panicked during cancellation.",
            ));
        }
        match self.incoming.try_recv() {
            Ok(Err(error)) if cleanup_unconfirmed(&error) => Err(error),
            Ok(_) => Ok(()),
            Err(_) => Err(unconfirmed_cleanup(
                "The cancelled update worker returned no result.",
            )),
        }
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _joined = worker.join();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InstallReadiness {
    /// Ready to initiate update installation now.
    Ready,
    /// Temporarily waiting for background setup, model loading/teardown, or active generation.
    Waiting,
    /// Blocked until Swift is closed (for example, after an unrecoverable model or cleanup failure).
    Blocked,
}

impl InstallReadiness {
    pub(super) const fn can_install(self) -> bool {
        matches!(self, Self::Ready)
    }

    pub(super) const fn is_waiting(self) -> bool {
        matches!(self, Self::Waiting)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Approval {
    Idle,
    Confirming,
    Approved,
    WaitingForStop,
    Queued,
}

#[cfg(test)]
impl Approval {
    fn is_approved(self) -> bool {
        matches!(self, Self::Approved | Self::WaitingForStop | Self::Queued)
    }

    fn is_waiting_for_stop(self) -> bool {
        self == Self::WaitingForStop
    }
}

pub(super) struct Updates {
    installation: Installation,
    task: Option<Task>,
    repaint_ctx: Option<egui::Context>,
    version: Option<String>,
    release_identity: Option<String>,
    downloaded: bool,
    approval: Approval,
    cleanup_unconfirmed: bool,
    notified: bool,
    deferred: bool,
    close_requested: bool,
    next_check: Instant,
    status: String,
    error: Option<String>,
    error_offline: bool,
}

impl Updates {
    pub(super) fn for_startup(request: &crate::startup::Request) -> Option<Self> {
        let executable = std::env::current_exe().ok()?;
        let installation = Installation::for_launch(
            request.update_tool(),
            request.update_handoff_path(),
            &executable,
            request.portable_update,
        )?;
        Some(Self {
            installation,
            task: None,
            repaint_ctx: None,
            version: None,
            release_identity: None,
            downloaded: false,
            approval: Approval::Idle,
            cleanup_unconfirmed: false,
            notified: false,
            deferred: false,
            close_requested: false,
            next_check: Instant::now() + STARTUP_CHECK_DELAY,
            status: "Checking for updates shortly…".into(),
            error: None,
            error_offline: false,
        })
    }

    pub(super) fn set_repaint_ctx(&mut self, ctx: &egui::Context) {
        if self.repaint_ctx.is_none() {
            self.repaint_ctx = Some(ctx.clone());
        }
    }

    pub(super) fn available(&self) -> bool {
        self.verified_download()
    }

    pub(super) fn installing(&self) -> bool {
        matches!(self.approval, Approval::WaitingForStop | Approval::Queued)
            || self
                .task
                .as_ref()
                .is_some_and(|task| task.operation == Operation::Install)
    }

    fn verified_download(&self) -> bool {
        self.downloaded
            && self.version.as_deref().is_some_and(newer_version)
            && (!self.installation.portable
                || self
                    .release_identity
                    .as_deref()
                    .is_some_and(release_identity))
    }

    fn select_candidate(&mut self, result: Response) -> bool {
        let same = self.version == result.version
            && (!self.installation.portable || self.release_identity == result.release_identity);
        self.downloaded = self.downloaded && same;
        if !same {
            self.approval = Approval::Idle;
            self.notified = false;
            self.deferred = false;
        }
        if !self.downloaded {
            self.release_identity = None;
        }
        self.version = result.version;
        self.status = if self.downloaded {
            "Update ready to install.".into()
        } else {
            self.version.as_ref().map_or_else(String::new, |version| {
                format!("Version {version} is available.")
            })
        };
        self.installation.portable && !self.downloaded
    }

    fn start(&mut self, operation: Operation) {
        self.start_operation(operation, false, operation != Operation::Install);
    }

    fn start_operation(&mut self, operation: Operation, manual: bool, background: bool) {
        if self.task.is_some() || self.approval == Approval::Queued || self.cleanup_unconfirmed {
            return;
        }
        self.error = None;
        self.error_offline = false;
        if operation != Operation::Install {
            self.approval = Approval::Idle;
        }
        if operation == Operation::Check {
            self.next_check = Instant::now() + CHECK_INTERVAL;
        }
        match Task::start(
            self.installation.clone(),
            operation,
            self.version.clone(),
            self.release_identity.clone(),
            !self.close_requested,
            manual,
            background,
            self.repaint_ctx.clone(),
        ) {
            Ok(task) => {
                self.task = Some(task);
                self.status = match operation {
                    Operation::Check => "Checking for updates…",
                    Operation::Download => "Downloading update…",
                    Operation::Install => "Preparing update…",
                }
                .into();
            }
            Err(error) => {
                self.approval = Approval::Idle;
                self.status = "Could not start the update check. Try again.".into();
                self.error = Some(error.to_string());
                self.error_offline = false;
            }
        }
    }

    fn download_progress(&self) -> Option<DownloadProgress> {
        self.task
            .as_ref()
            .filter(|task| task.operation == Operation::Download)
            .and_then(|task| task.progress.lock().ok().and_then(|guard| guard.clone()))
    }

    /// Polls one finite worker result and schedules at most one periodic check.
    pub(super) fn poll(&mut self) -> Option<String> {
        if self.task.is_none()
            && !self.installing()
            && !self.confirmation_pending()
            && !self.cleanup_unconfirmed
            && !self.close_requested
            && Instant::now() >= self.next_check
        {
            self.start(Operation::Check);
        }
        let task = self.task.as_ref()?;
        let result = match task.incoming.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err(unconfirmed_cleanup(
                "The update worker stopped unexpectedly. Close Swift before trying another update.",
            )),
        };
        let operation = task.operation;
        self.task.take();
        match result {
            Ok(result) => self.operation_finished(operation, result),
            Err(error) => Some(self.operation_failed(operation, &error)),
        }
    }

    fn operation_finished(&mut self, operation: Operation, result: Response) -> Option<String> {
        self.error = None;
        self.error_offline = false;
        match result.status.as_str() {
            "available" => {
                if self.select_candidate(result) {
                    self.start(Operation::Download);
                }
            }
            "current" | "no-release" => {
                self.version = None;
                self.release_identity = None;
                self.downloaded = false;
                self.approval = Approval::Idle;
                self.deferred = false;
                self.status = if result.status == "current" {
                    "Swift is up to date."
                } else {
                    "No published releases yet."
                }
                .into();
            }
            "downloaded" => {
                self.release_identity = result.release_identity;
                self.downloaded = true;
                self.status = "Update ready to install.".into();
            }
            "queued" => {
                if operation != Operation::Install
                    || self.approval != Approval::Approved
                    || !self.verified_download()
                {
                    self.approval = Approval::Idle;
                    self.status = "The update was not approved for this verified download. Check for updates and confirm again.".into();
                    self.error = Some(self.status.clone());
                    self.error_offline = false;
                    return Some("Application update: rejected a queued result without current confirmation and a verified download.".into());
                }
                self.approval = Approval::Queued;
                self.status = if self.close_requested {
                    "Closing Swift to replace the executable..."
                } else if self.installation.portable {
                    "Closing Swift to replace the executable and reopen..."
                } else {
                    "Closing Swift to open the Windows installer..."
                }
                .into();
            }
            _ => {}
        }
        None
    }

    fn operation_failed(&mut self, operation: Operation, error: &io::Error) -> String {
        let message = error.to_string();
        self.cleanup_unconfirmed = cleanup_unconfirmed(error);
        let offline = !self.cleanup_unconfirmed && is_offline_error(&message);
        self.error = Some(message);
        self.error_offline = offline;
        if operation == Operation::Install {
            // Failed queue preparation never carries an old approval or
            // a potentially changed publication into another attempt.
            self.approval = Approval::Idle;
            self.downloaded = false;
            self.release_identity = None;
            if !self.cleanup_unconfirmed {
                self.next_check = if offline {
                    Instant::now() + CHECK_INTERVAL
                } else {
                    Instant::now()
                };
            }
        }
        self.status = if self.cleanup_unconfirmed {
            "Update cleanup could not be confirmed. Close Swift before trying another update."
        } else if offline {
            match operation {
                Operation::Check => "No internet connection. Couldn't check for updates.",
                Operation::Download => "No internet connection. Couldn't download the update.",
                Operation::Install => {
                    "No internet connection. Couldn't verify the update before installing."
                }
            }
        } else if operation == Operation::Check {
            "Could not check for updates. Try again or open diagnostics for details."
        } else {
            "The update did not complete. Try again or open diagnostics for details."
        }
        .into();
        format!("Application update: {error}")
    }

    pub(super) const fn should_close(&self) -> bool {
        matches!(self.approval, Approval::Queued)
    }

    pub(super) const fn closing(&self) -> bool {
        self.close_requested
    }

    #[cfg(test)]
    pub(super) fn fixture_ready_to_close() -> Self {
        let root = std::env::temp_dir().join("Bonsai-updates-close-fixture");
        Self {
            installation: Installation {
                tool: root.join("maintenance/bonsai-tools.exe"),
                root: root.clone(),
                handoff: root.join("session.update.json"),
                portable: false,
            },
            task: None,
            repaint_ctx: None,
            version: None,
            release_identity: None,
            downloaded: false,
            approval: Approval::Queued,
            cleanup_unconfirmed: false,
            notified: false,
            deferred: false,
            close_requested: true,
            next_check: Instant::now() + CHECK_INTERVAL,
            status: String::new(),
            error: None,
            error_offline: false,
        }
    }

    /// Normal close authorizes only the exact portable update previously
    /// deferred with Later. An unfinished download never delays app shutdown.
    pub(super) fn approve_on_close(&mut self) -> bool {
        if !self.installation.portable
            || !self.deferred
            || self.cleanup_unconfirmed
            || !self.verified_download()
            || self.approval == Approval::Queued
            || self
                .task
                .as_ref()
                .is_some_and(|task| task.operation != Operation::Check)
        {
            return false;
        }
        // A redundant metadata check may be cancelled just as on ordinary
        // shutdown. Queueing still freshly validates publication and staging.
        if let Some(mut task) = self.task.take()
            && let Err(error) = task.cancel_for_close()
        {
            self.operation_failed(Operation::Check, &error);
            return false;
        }
        self.approval = Approval::Approved;
        self.close_requested = true;
        self.wait_for_stop();
        self.approval == Approval::WaitingForStop
    }

    fn defer(&mut self) {
        self.notified = true;
        self.deferred = self.installation.portable && self.verified_download();
        self.approval = Approval::Idle;
    }

    pub(super) fn notification_pending(&self) -> bool {
        self.installation.portable
            && self.verified_download()
            && !self.notified
            && !self.installing()
            && self.task.is_none()
            && !self.cleanup_unconfirmed
    }

    /// Background availability never opens a modal or takes keyboard focus.
    pub(super) fn nudge(&mut self, ui: &mut egui::Ui, readiness: InstallReadiness) {
        if self.installing() {
            super::controls::notice_frame(ui)
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let (dot, _) =
                            ui.allocate_exact_size(egui::Vec2::splat(8.0), egui::Sense::hover());
                        ui.painter().circle_stroke(
                            dot.center(),
                            3.5,
                            egui::Stroke::new(1.5, super::appearance::accent_color(ui.visuals())),
                        );
                        let title = if let Some(version) = &self.version {
                            format!("Updating to v{version}")
                        } else {
                            "Updating Swift".to_owned()
                        };
                        ui.label(super::controls::strong_text(ui, title, 14.0));
                        ui.label(egui::RichText::new(&self.status).small().weak());
                    });
                });
            ui.add_space(8.0);
            return;
        }
        if !self.notification_pending() || self.confirmation_pending() {
            return;
        }
        super::controls::notice_frame(ui)
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let (dot, _) =
                        ui.allocate_exact_size(egui::Vec2::splat(8.0), egui::Sense::hover());
                    ui.painter().circle_filled(
                        dot.center(),
                        3.5,
                        super::appearance::accent_color(ui.visuals()),
                    );
                    ui.label(super::controls::strong_text(ui, "Update ready", 14.0));
                    if let Some(version) = &self.version {
                        ui.label(egui::RichText::new(format!("v{version}")).small().weak());
                    }
                    let hover_text = if readiness == InstallReadiness::Blocked {
                        "Close Swift before updating the application."
                    } else {
                        "Finish the response and wait for setup or shutdown before restarting."
                    };
                    if add_update_button(
                        ui,
                        readiness.can_install(),
                        "Restart to update",
                        true,
                        readiness.is_waiting(),
                    )
                    .on_disabled_hover_text(hover_text)
                    .clicked()
                    {
                        self.approval = Approval::Confirming;
                    }
                    if add_update_button(ui, true, "Later", false, false)
                        .on_hover_text(
                            "Install this update when you close Swift, without reopening it.",
                        )
                        .clicked()
                    {
                        self.defer();
                    }
                });
            });
        ui.add_space(8.0);
    }

    pub(super) const fn confirmation_pending(&self) -> bool {
        matches!(self.approval, Approval::Confirming)
    }

    pub(super) fn confirmation(
        &mut self,
        ctx: &egui::Context,
        readiness: InstallReadiness,
    ) -> bool {
        let mut install = false;
        let mut cancel = false;
        let width = (ctx.content_rect().width() - 64.0).clamp(240.0, 420.0);
        let idle = self.task.is_none() && !self.installing() && !self.cleanup_unconfirmed;
        let modal = egui::Modal::new(egui::Id::unique("application-update-prompt"))
            .frame(super::controls::dialog_frame(ctx))
            .backdrop_color(super::controls::MODAL_BACKDROP)
            .show(ctx, |ui| {
            ui.set_width(width);
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
            ui.heading(if self.installation.portable { "Restart to update?" } else { "Close and install update?" });
            ui.label(format!("Version {} is ready.", self.version.as_deref().unwrap_or_default()));
            ui.label(if self.installation.portable {
                "Swift will restart to finish updating. Your data and settings will be kept. Unsaved conversations follow your saving setting."
            } else {
                "Swift will close and open the Windows installer. Unsaved conversations follow your saving setting. Windows may ask for administrator approval. Reopen Swift after installation."
            });
            match readiness {
                InstallReadiness::Ready => {}
                InstallReadiness::Waiting => {
                    ui.label("Finish the response and wait for setup or shutdown before updating.");
                }
                InstallReadiness::Blocked => {
                    ui.label("Close Swift before updating the application.");
                }
            }
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(8.0);
            ui.with_layout(
                egui::Layout::right_to_left(egui::Align::Center).with_main_wrap(true),
                |ui| {
                    let label = if self.installation.portable {
                        "Restart and update"
                    } else {
                        "Close and install"
                    };
                    let can_confirm = readiness.can_install() && idle && self.verified_download();
                    let waiting = readiness.is_waiting() && idle && self.verified_download();
                    install = add_update_button(ui, can_confirm, label, true, waiting).clicked();
                    cancel = add_update_button(ui, true, "Cancel", false, false).clicked();
                },
            );
        });
        if install {
            self.notified = true;
            self.approval = Approval::Approved;
        } else if cancel || modal.should_close() {
            self.approval = Approval::Idle;
        }
        install
    }

    pub(super) fn wait_for_stop(&mut self) {
        if self.task.is_some()
            || self.cleanup_unconfirmed
            || self.approval != Approval::Approved
            || !self.verified_download()
        {
            return;
        }
        self.approval = Approval::WaitingForStop;
        self.status = "Stopping the local model before installation...".into();
    }

    pub(super) fn finish_stop(&mut self, stopped: bool) {
        if self.approval != Approval::WaitingForStop {
            return;
        }
        if stopped {
            self.approval = Approval::Approved;
            self.start(Operation::Install);
        } else {
            self.approval = Approval::Idle;
            self.status =
                "The model could not stop safely. Close Swift before updating manually.".into();
            self.error = Some(self.status.clone());
            self.error_offline = false;
        }
    }

    pub(super) fn error_notice(&self) -> Option<(&str, &str)> {
        if self.error_offline {
            return None;
        }
        self.error
            .as_deref()
            .map(|error| (self.status.as_str(), error))
    }

    pub(super) fn dismiss_error(&mut self) {
        self.error = None;
        self.error_offline = false;
    }

    #[cfg(test)]
    pub(super) fn test_fixture_with_error(error: &str) -> io::Result<Self> {
        let mut updates = tests::update_fixture()?;
        updates.status = error.to_owned();
        updates.error = Some(error.to_owned());
        updates.error_offline = false;
        Ok(updates)
    }

    pub(super) fn controls(&mut self, ui: &mut egui::Ui, readiness: InstallReadiness) {
        update_header(ui);
        let idle = self.task.is_none() && !self.installing() && !self.cleanup_unconfirmed;
        let downloading = self
            .task
            .as_ref()
            .is_some_and(|task| task.operation == Operation::Download);
        if self.error_offline && self.task.is_none() && !self.installing() {
            offline_alert(ui, &self.status);
        } else if downloading {
            let progress = self.download_progress();
            let phase_text = match progress.as_ref().map(|item| item.phase.as_str()) {
                Some("checking") => self.version.as_ref().map_or_else(
                    || "Checking update details…".to_owned(),
                    |version| format!("Checking version {version}…"),
                ),
                Some("verifying") => self.version.as_ref().map_or_else(
                    || "Verifying download…".to_owned(),
                    |version| format!("Verifying version {version}…"),
                ),
                Some("preparing") => self.version.as_ref().map_or_else(
                    || "Preparing update…".to_owned(),
                    |version| format!("Preparing version {version}…"),
                ),
                _ => self.version.as_ref().map_or_else(
                    || "Downloading update…".to_owned(),
                    |version| format!("Downloading version {version}…"),
                ),
            };
            ui.horizontal_top(|ui| {
                ui.add(super::controls::ThrottledSpinner::new());
                super::error_ui::summary(ui, &phase_text);
            });
            if let Some(progress) = progress
                && progress.phase == "downloading"
                && progress.total_bytes > 0
            {
                let downloaded = progress.downloaded_bytes.min(progress.total_bytes);
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::as_conversions,
                    reason = "Approximate display only; update verification enforces exact byte counts."
                )]
                let fraction = downloaded as f32 / progress.total_bytes as f32;
                ui.add_space(4.0);
                let label = ui.label(
                    egui::RichText::new(format!(
                        "{:.0}% · {} / {}",
                        fraction * 100.0,
                        format_mib(downloaded),
                        format_mib(progress.total_bytes)
                    ))
                    .small()
                    .weak(),
                );
                ui.add(
                    egui::ProgressBar::new(fraction)
                        .desired_height(6.0)
                        .animate(false),
                )
                .labelled_by(label.id);
            }
        } else {
            let status_text = if idle
                && self.verified_download()
                && self.deferred
                && let Some(version) = &self.version
            {
                format!("Version {version} is ready — will install when you close Swift.")
            } else {
                self.status.clone()
            };
            ui.horizontal_top(|ui| {
                if self.task.is_some() || self.installing() {
                    ui.add(super::controls::ThrottledSpinner::new());
                }
                super::error_ui::summary(ui, &status_text);
            });
        }
        if !idle {
            return;
        }
        ui.add_space(6.0);
        let ready = self.verified_download();
        let label = if ready {
            if self.installation.portable {
                "Restart to update"
            } else {
                "Install update"
            }
        } else if self.version.is_some() {
            "Download update"
        } else {
            "Check for updates"
        };
        let enabled = !ready || readiness.can_install();
        let waiting = ready && readiness.is_waiting();
        let hover_text = if readiness == InstallReadiness::Blocked {
            "Close Swift before updating the application."
        } else {
            "Finish the response and wait for setup or shutdown before updating."
        };
        if add_update_button(ui, enabled, label, ready, waiting)
            .on_disabled_hover_text(hover_text)
            .clicked()
        {
            if ready {
                self.approval = Approval::Confirming;
            } else if self.version.is_some() {
                self.start_operation(Operation::Download, false, true);
            } else {
                self.start_operation(Operation::Check, true, false);
            }
        }
    }
}

fn is_offline_error(message: &str) -> bool {
    if message.contains("No internet connection:")
        || message.contains("Native HTTPS operation exceeded its aggregate allowance.")
        || message.contains("The update operation timed out.")
    {
        return true;
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("github update check failed (http ") {
        return false;
    }
    [
        "host not found",
        "connection failed",
        "timeout:",
        "connect proxy failed",
        "network unreachable",
        "host unreachable",
        "network down",
        "no such host",
        "os error 11001",
        "os error 11002",
        "os error 11003",
        "os error 11004",
        "os error 10050",
        "os error 10051",
        "os error 10052",
        "os error 10060",
        "os error 10064",
        "os error 10065",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

fn offline_alert(ui: &mut egui::Ui, message: &str) {
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
        .corner_radius(8)
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    super::controls::strong_text(ui, "Offline", 12.0)
                        .color(ui.visuals().warn_fg_color),
                );
                ui.label(egui::RichText::new(message).small());
            });
        });
}

fn update_header(ui: &mut egui::Ui) {
    ui.label(super::controls::strong_text(
        ui,
        concat!("Swift · Version ", env!("CARGO_PKG_VERSION")),
        15.0,
    ));
    ui.add_space(4.0);
}

fn add_update_button(
    ui: &mut egui::Ui,
    enabled: bool,
    label: &str,
    primary: bool,
    loading: bool,
) -> egui::Response {
    if primary {
        let button = if loading {
            super::controls::primary_loading_button(ui, label)
        } else {
            super::controls::primary_button(ui, label)
        };
        ui.add_enabled(enabled, button.min_size(egui::vec2(0.0, 36.0)))
    } else {
        ui.add_enabled(enabled, super::controls::action_button(label))
    }
}

/// Presents manual update guidance when no installed-app updater is attached.
pub(super) fn manual_controls(ui: &mut egui::Ui) {
    update_header(ui);
    ui.label("Automatic updates are unavailable for this launch.");
    ui.hyperlink_to(
        "Open GitHub releases",
        "https://github.com/symbiogenesis/SnapdragonBonsaiRunner/releases",
    )
    .on_hover_text("Close Swift, verify the new Windows ARM64 executable against its published SHA-256, then replace your copy. Keep the same data directory to preserve models and conversations.");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_version(text: &str) -> io::Result<String> {
        let (major, minor, patch) =
            parse_version(text).ok_or_else(|| io::Error::other("Invalid fixture version."))?;
        let next = if let Some(patch) = patch.checked_add(1) {
            (major, minor, patch)
        } else if let Some(minor) = minor.checked_add(1) {
            (major, minor, 0)
        } else if let Some(major) = major.checked_add(1) {
            (major, 0, 0)
        } else {
            return Err(io::Error::other("No newer fixture version is available."));
        };
        Ok(format!("{}.{}.{}", next.0, next.1, next.2))
    }

    pub(super) fn update_fixture() -> io::Result<Updates> {
        let root = std::env::temp_dir().join("Bonsai model-free update controls");
        Ok(Updates {
            installation: Installation {
                tool: root.join("Swift.exe"),
                root: root.clone(),
                handoff: root.join("chat-startup-fixture.update.json"),
                portable: true,
            },
            task: None,
            repaint_ctx: None,
            version: Some(next_version(env!("CARGO_PKG_VERSION"))?),
            release_identity: Some("a".repeat(64)),
            downloaded: true,

            approval: Approval::Idle,
            cleanup_unconfirmed: false,
            notified: false,
            deferred: false,
            close_requested: false,
            next_check: Instant::now() + CHECK_INTERVAL,
            status: "Verified fixture update".into(),
            error: None,
            error_offline: false,
        })
    }

    fn completed_task(operation: Operation, result: Option<io::Result<Response>>) -> Task {
        let (outgoing, incoming) = mpsc::sync_channel(1);
        if let Some(result) = result {
            let _sent = outgoing.send(result);
        }
        Task {
            operation,
            incoming,
            cancelled: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(Mutex::new(None)),
            worker: None,
        }
    }

    fn update_state() -> io::Result<(super::super::State, Receiver<crate::client::Command>)> {
        let (commands, incoming) = mpsc::channel();
        let (_events, events) = crate::client::event_channel();
        let mut state = super::super::State::create(commands, events, None, None);
        state.preview = false;
        state.model = super::super::ModelLifecycle::Ready;
        state.input = "Keep this draft".into();
        state.updates = Some(update_fixture()?);
        Ok((state, incoming))
    }

    #[test]
    fn background_update_nudge_preserves_shortcuts_and_later_keeps_settings_badge() -> io::Result<()>
    {
        use egui_kittest::{Harness, kittest::Queryable as _};
        let (state, commands) = update_state()?;
        let original = state.active_conversation;
        let mut harness = Harness::builder()
            .with_size([1180.0, 860.0])
            .with_context_setup(super::super::configure_test_context)
            .build_ui_state(
                |ui, state: &mut super::super::State| {
                    state.handle_input_shortcuts(ui.ctx());
                    state.draw(ui);
                },
                state,
            );
        assert!(harness.query_by_label("Update ready").is_some());
        assert!(harness.query_by_label("Restart to update?").is_none());
        harness.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        harness.run();
        assert!(harness.state().transcript.find_open());
        assert_eq!(harness.state().input, "Keep this draft");
        assert!(commands.try_recv().is_err());
        harness.key_press(egui::Key::Escape);
        harness.run();
        assert!(!harness.state().transcript.find_open());
        assert!(harness.query_by_label("Update ready").is_some());
        harness.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
        harness.run();
        assert_ne!(harness.state().active_conversation, original);
        assert!(matches!(
            commands.try_recv(),
            Ok(crate::client::Command::NewChat)
        ));
        assert!(commands.try_recv().is_err());
        harness
            .get_by_role_and_label(egui::Role::Button, "Later")
            .click();
        harness.run();
        assert!(harness.query_by_label("Update ready").is_none());
        let updates = harness
            .state()
            .updates
            .as_ref()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        assert!(updates.deferred && updates.downloaded);
        assert!(!updates.notification_pending());
        assert!(!updates.approval.is_approved() && !updates.should_close());
        assert!(
            harness
                .query_by_role_and_label(egui::Role::Button, "Settings, update pending")
                .is_some()
        );
        assert!(commands.try_recv().is_err());
        harness.run_steps(2);
        assert!(harness.query_by_label("Update ready").is_none());
        Ok(())
    }

    #[test]
    fn collapsed_rail_keeps_settings_update_pending_badge_and_opens_application_page()
    -> io::Result<()> {
        use egui_kittest::{Harness, kittest::Queryable as _};
        let (mut state, _commands) = update_state()?;
        state.appearance.sidebar_visible = false;
        let mut harness = Harness::builder()
            .with_size([1180.0, 860.0])
            .with_context_setup(super::super::configure_test_context)
            .build_ui_state(
                |ui, state: &mut super::super::State| {
                    state.handle_input_shortcuts(ui.ctx());
                    state.draw(ui);
                },
                state,
            );
        harness
            .get_by_role_and_label(egui::Role::Button, "Settings, update pending")
            .click();
        harness.run();
        assert!(harness.state().show_settings);
        assert!(harness.query_by_label("Runtime").is_some());
        Ok(())
    }

    #[test]
    fn nudge_opens_one_confirmation_and_cancel_never_approves_installation() -> io::Result<()> {
        use egui_kittest::{Harness, kittest::Queryable as _};
        let (state, commands) = update_state()?;
        let original = state.active_conversation;
        let mut harness = Harness::builder()
            .with_size([1180.0, 860.0])
            .with_context_setup(super::super::configure_test_context)
            .build_ui_state(
                |ui, state: &mut super::super::State| {
                    state.handle_input_shortcuts(ui.ctx());
                    state.draw(ui);
                },
                state,
            );
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart to update")
            .click();
        harness.run();
        assert!(harness.query_by_label("Restart to update?").is_some());
        harness.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::N);
        harness.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::F);
        harness.key_press(egui::Key::Enter);
        harness.run();
        assert_eq!(harness.state().active_conversation, original);
        assert!(!harness.state().transcript.find_open());
        assert_eq!(harness.state().input, "Keep this draft");
        assert!(commands.try_recv().is_err());
        harness.key_press(egui::Key::Escape);
        harness.run();
        let updates = harness
            .state()
            .updates
            .as_ref()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        assert!(
            !updates.confirmation_pending() && !updates.approval.is_approved() && !updates.deferred
        );
        assert!(harness.query_by_label("Restart to update?").is_none());
        assert!(commands.try_recv().is_err());
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart to update")
            .click();
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart and update")
            .click();
        harness.run();
        assert!(matches!(
            commands.try_recv(),
            Ok(crate::client::Command::StopModel)
        ));
        assert!(commands.try_recv().is_err());
        assert_eq!(
            harness.state().model,
            super::super::ModelLifecycle::StoppingModel
        );
        assert!(harness.state().updates.as_ref().is_some_and(|updates| {
            updates.approval.is_waiting_for_stop() && updates.approval.is_approved()
        }));
        assert!(harness.query_by_label("Restart to update?").is_none());
        assert!(harness.query_by_label("Model needs attention").is_none());
        Ok(())
    }

    #[test]
    fn later_is_bound_to_exact_publication_and_close_never_waits_for_download() -> io::Result<()> {
        let mut updates = update_fixture()?;
        updates.defer();
        let same = Response {
            status: "available".into(),
            version: updates.version.clone(),
            release_identity: updates.release_identity.clone(),
        };
        assert!(!updates.select_candidate(same));
        assert!(updates.deferred && !updates.notification_pending());
        updates.task = Some(completed_task(Operation::Download, None));
        assert!(!updates.approve_on_close());
        assert!(!updates.closing() && !updates.approval.is_approved());
        updates.task.take();
        let changed = Response {
            status: "available".into(),
            version: updates.version.clone(),
            release_identity: Some("b".repeat(64)),
        };
        assert!(updates.select_candidate(changed));
        assert!(!updates.deferred && !updates.notified && !updates.downloaded);
        assert!(!updates.approve_on_close());
        updates.release_identity = Some("b".repeat(64));
        updates.downloaded = true;
        assert!(updates.notification_pending());
        updates.installation.portable = false;
        updates.defer();
        assert!(
            !updates.approve_on_close(),
            "MSI still requires explicit installation"
        );
        Ok(())
    }

    #[test]
    fn deferred_close_cancels_check_and_requires_acknowledged_generation_teardown() -> io::Result<()>
    {
        let (mut state, commands) = update_state()?;
        state.model = super::super::ModelLifecycle::Generating;
        let updates = state
            .updates
            .as_mut()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        updates.defer();
        updates.task = Some(completed_task(
            Operation::Check,
            Some(Err(io::Error::other("Update operation cancelled."))),
        ));
        assert!(state.prepare_update_on_close());
        assert!(matches!(
            commands.try_recv(),
            Ok(crate::client::Command::StopModel)
        ));
        assert_eq!(state.model, super::super::ModelLifecycle::StoppingModel);
        assert!(state.prepare_update_on_close());
        assert!(
            commands.try_recv().is_err(),
            "Repeated close cannot send another StopModel"
        );
        let updates = state
            .updates
            .as_ref()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        assert!(
            updates.approval.is_waiting_for_stop()
                && updates.approval.is_approved()
                && updates.closing()
        );
        assert!(updates.task.is_none() && !updates.should_close());
        let request = update_request(
            &updates.installation,
            Operation::Install,
            updates.version.as_deref(),
            updates.release_identity.as_deref(),
            !updates.closing(),
            false,
            None,
        );
        assert_eq!(request["restart"], false);
        state.fail("Synthetic unknown owned-model teardown");
        let approved = Arc::new(AtomicBool::new(false));
        state.update_exit = Some(Arc::clone(&approved));
        state.poll_updates(&egui::Context::default());
        assert!(!approved.load(Ordering::Acquire));
        assert!(!state.prepare_update_on_close());
        assert!(!state.updates.as_ref().is_some_and(Updates::should_close));
        Ok(())
    }

    #[test]
    fn pending_close_requires_deferral_verified_bytes_and_known_ownership() -> io::Result<()> {
        let (mut state, commands) = update_state()?;
        assert!(!state.prepare_update_on_close());
        state
            .updates
            .as_mut()
            .ok_or_else(|| io::Error::other("Missing updates"))?
            .defer();
        state.model = super::super::ModelLifecycle::Unavailable;
        assert!(!state.prepare_update_on_close());
        state.model = super::super::ModelLifecycle::Ready;
        let updates = state
            .updates
            .as_mut()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        updates.cleanup_unconfirmed = true;
        assert!(!state.prepare_update_on_close());
        let updates = state
            .updates
            .as_mut()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        updates.cleanup_unconfirmed = false;
        updates.downloaded = false;
        assert!(!state.prepare_update_on_close());
        assert!(commands.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn cancelled_check_with_unknown_cleanup_never_authorizes_close_update() -> io::Result<()> {
        for result in [
            None,
            Some(Err(unconfirmed_cleanup("Synthetic cancellation failure."))),
        ] {
            let mut updates = update_fixture()?;
            updates.defer();
            updates.task = Some(completed_task(Operation::Check, result));
            assert!(!updates.approve_on_close());
            assert!(updates.cleanup_unconfirmed);
            assert!(
                !updates.approval.is_approved()
                    && !updates.approval.is_waiting_for_stop()
                    && !updates.closing()
            );
            assert!(updates.task.is_none());
        }
        Ok(())
    }

    #[test]
    fn failed_deferred_install_never_starts_another_check_while_closing() -> io::Result<()> {
        let mut updates = update_fixture()?;
        updates.close_requested = true;
        updates.approval = Approval::Approved;
        updates.task = Some(completed_task(
            Operation::Install,
            Some(Err(io::Error::other(
                "Publication changed before installation",
            ))),
        ));
        assert!(updates.poll().is_some());
        assert!(updates.closing() && !updates.installing() && !updates.should_close());
        assert!(updates.next_check <= Instant::now());
        assert!(updates.poll().is_none());
        assert!(
            updates.task.is_none(),
            "Failed closing must not start another metadata worker"
        );
        Ok(())
    }

    #[test]
    fn error_reporting_update_preserves_full_failure_and_clears_it_after_success() -> io::Result<()>
    {
        let mut updates = update_fixture()?;
        let message = format!(
            "{}Final cause: denied. 日本語",
            "nested cause\n".repeat(1_000)
        );
        let diagnostic =
            updates.operation_failed(Operation::Check, &io::Error::other(message.clone()));
        assert_eq!(updates.error.as_deref(), Some(message.as_str()));
        assert!(diagnostic.ends_with(&message));
        updates.operation_finished(
            Operation::Check,
            Response {
                status: "current".into(),
                version: None,
                release_identity: None,
            },
        );
        assert!(updates.error.is_none());
        Ok(())
    }

    #[test]
    fn compact_settings_use_one_action_and_confirmation_rechecks_install_admission()
    -> io::Result<()> {
        use egui_kittest::{
            Harness,
            kittest::{NodeT as _, Queryable as _},
        };
        let mut harness = Harness::builder().with_size([640.0, 640.0]).build_ui_state(
            |ui, state: &mut (Updates, InstallReadiness, usize)| {
                let readiness = state.1;
                if state.0.confirmation_pending() {
                    if state.0.confirmation(ui.ctx(), readiness) {
                        state.2 += 1;
                    }
                } else {
                    state.0.controls(ui, readiness);
                }
            },
            (update_fixture()?, InstallReadiness::Ready, 0),
        );
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart to update")
            .click();
        harness.run();
        assert_eq!(harness.state().2, 0);
        assert!(harness.state().0.confirmation_pending());
        assert!(!harness.state().0.approval.is_approved());
        assert!(!harness.state().0.should_close());
        assert!(
            harness
                .query_by_label("Ready to close and install?")
                .is_none()
        );
        harness.state_mut().1 = InstallReadiness::Waiting;
        harness.run_steps(2);
        assert!(
            harness
                .get_by_role_and_label(egui::Role::Button, "Restart and update")
                .accesskit_node()
                .is_disabled()
        );
        harness
            .get_by_role_and_label(egui::Role::Button, "Cancel")
            .click();
        harness.run();
        assert!(!harness.state().0.confirmation_pending());
        assert!(!harness.state().0.approval.is_approved());
        assert!(!harness.state().0.deferred);
        assert_eq!(harness.state().2, 0);
        harness.state_mut().1 = InstallReadiness::Ready;
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart to update")
            .click();
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart and update")
            .click();
        harness.run();
        assert_eq!(harness.state().2, 1);
        assert!(!harness.state().0.confirmation_pending());
        assert!(harness.state().0.approval.is_approved());
        assert!(harness.state().0.task.is_none());
        assert!(!harness.state().0.should_close());
        Ok(())
    }

    #[test]
    fn settings_confirmation_returns_to_settings_and_msi_stays_explicit() -> io::Result<()> {
        use egui_kittest::{Harness, kittest::Queryable as _};
        let (mut state, commands) = update_state()?;
        state.open_settings(super::super::settings::Page::Application);
        let mut harness = Harness::builder()
            .with_size([760.0, 640.0])
            .with_context_setup(super::super::configure_test_context)
            .build_ui_state(
                |ui, state: &mut super::super::State| {
                    state.handle_input_shortcuts(ui.ctx());
                    state.draw(ui);
                },
                state,
            );
        assert!(
            harness
                .query_by_role_and_label(egui::Role::Button, "Check for updates")
                .is_none()
        );
        assert!(
            harness
                .query_by_role_and_label(egui::Role::Button, "Download update")
                .is_none()
        );
        harness
            .get_by_role_and_label(egui::Role::Button, "Restart to update")
            .click();
        harness.run();
        assert!(harness.query_by_label("Restart to update?").is_some());
        harness
            .get_by_role_and_label(egui::Role::Button, "Cancel")
            .click();
        harness.run();
        assert!(harness.state().show_settings);
        assert!(
            harness
                .query_by_role_and_label(egui::Role::Button, "Restart to update")
                .is_some()
        );
        let updates = harness
            .state_mut()
            .updates
            .as_mut()
            .ok_or_else(|| io::Error::other("Missing updates"))?;
        updates.installation.portable = false;
        assert!(!updates.notification_pending());
        harness.run();
        harness
            .get_by_role_and_label(egui::Role::Button, "Install update")
            .click();
        harness.run();
        assert!(
            harness
                .query_by_label("Close and install update?")
                .is_some()
        );
        harness.key_press(egui::Key::Escape);
        harness.run();
        assert!(!harness.state_mut().prepare_update_on_close());
        assert!(commands.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn periodic_check_waits_for_confirmation_without_losing_ready_status() -> io::Result<()> {
        let mut updates = update_fixture()?;
        updates.approval = Approval::Confirming;
        updates.next_check = Instant::now();
        assert!(updates.poll().is_none());
        assert!(updates.confirmation_pending() && updates.task.is_none());
        let same = Response {
            status: "available".into(),
            version: updates.version.clone(),
            release_identity: updates.release_identity.clone(),
        };
        assert!(!updates.select_candidate(same));
        assert!(updates.confirmation_pending() && updates.verified_download());
        assert_eq!(updates.status, "Update ready to install.");
        Ok(())
    }

    #[test]
    fn unsafe_teardown_or_unverified_download_never_queues_an_update() -> io::Result<()> {
        let mut updates = update_fixture()?;
        updates.wait_for_stop();
        assert!(
            !updates.approval.is_waiting_for_stop(),
            "A direct call cannot replace user confirmation"
        );
        updates.approval = Approval::Approved;
        updates.wait_for_stop();
        assert!(updates.approval.is_waiting_for_stop());
        updates.finish_stop(false);
        assert!(!updates.approval.is_waiting_for_stop());
        assert!(updates.task.is_none());
        assert!(!updates.should_close());
        assert!(updates.status.contains("could not stop safely"));
        assert!(!updates.approval.is_approved());
        updates.downloaded = false;
        updates.approval = Approval::Approved;
        updates.wait_for_stop();
        assert!(!updates.approval.is_waiting_for_stop());
        assert!(updates.task.is_none());
        updates.downloaded = true;
        updates.version = Some(env!("CARGO_PKG_VERSION").into());
        updates.wait_for_stop();
        assert!(!updates.approval.is_waiting_for_stop());
        assert!(updates.task.is_none());
        Ok(())
    }

    #[test]
    fn unknown_update_cleanup_blocks_further_tasks_and_never_closes() -> io::Result<()> {
        for result in [
            None,
            Some(Err(unconfirmed_cleanup("Synthetic native failure."))),
        ] {
            let mut updates = update_fixture()?;
            updates.task = Some(completed_task(Operation::Install, result));
            let diagnostic = updates
                .poll()
                .ok_or_else(|| io::Error::other("Missing cleanup diagnostic"))?;
            assert!(diagnostic.contains("cleanup could not be confirmed"));
            assert!(updates.cleanup_unconfirmed);
            assert!(updates.task.is_none());
            assert!(!updates.should_close());
            for operation in [Operation::Check, Operation::Download, Operation::Install] {
                updates.start(operation);
                assert!(
                    updates.task.is_none(),
                    "Unconfirmed cleanup must never overlap a new update task"
                );
            }
            updates.wait_for_stop();
            assert!(!updates.approval.is_waiting_for_stop());
            updates.next_check = Instant::now();
            assert!(updates.poll().is_none());
            assert!(updates.task.is_none());
        }
        Ok(())
    }

    #[test]
    fn failed_queue_is_retryable_but_only_verified_queue_success_requests_close() -> io::Result<()>
    {
        let mut updates = update_fixture()?;
        updates.approval = Approval::Approved;
        updates.task = Some(completed_task(
            Operation::Install,
            Some(Err(io::Error::other("Publication changed; confirm again"))),
        ));
        assert!(updates.poll().is_some());
        assert!(!updates.cleanup_unconfirmed);
        assert!(!updates.confirmation_pending());
        assert!(!updates.approval.is_approved());
        assert!(!updates.should_close());
        assert!(updates.task.is_none());
        assert!(!updates.downloaded);
        assert!(updates.release_identity.is_none());
        let selected = updates
            .version
            .clone()
            .ok_or_else(|| io::Error::other("Missing selected version"))?;
        let queued = response(
            &serde_json::json!({"Status":"queued","Version":selected}).to_string(),
            Operation::Install,
            Some(&selected),
        )?;
        updates.task = Some(completed_task(Operation::Install, Some(Ok(queued))));
        assert!(
            updates.poll().is_some(),
            "A stale queued result cannot replace a fresh approval"
        );
        assert!(!updates.should_close());
        updates.downloaded = true;
        updates.release_identity = Some("b".repeat(64));
        updates.approval = Approval::Approved;
        let queued = response(
            &serde_json::json!({"Status":"queued","Version":selected}).to_string(),
            Operation::Install,
            Some(&selected),
        )?;
        updates.task = Some(completed_task(Operation::Install, Some(Ok(queued))));
        assert!(updates.poll().is_none());
        assert!(updates.should_close());
        assert!(updates.installing());
        assert!(updates.task.is_none());
        Ok(())
    }

    #[test]
    fn confirmed_update_blocks_setup_and_speech_retries_through_queue_completion() -> io::Result<()>
    {
        use std::ffi::OsString;
        let directory = std::env::temp_dir().join(format!(
            "Bonsai-UpdateSetupOwnership-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(io::Error::other)?
                .as_nanos(),
        ));
        fs::create_dir(&directory)?;
        let tool = directory.join("fixture-tool.exe");
        let payload = directory.join("fixture-startup.json");
        fs::write(&tool, [])?;
        fs::write(&payload, r#"{"PreparationStage":"all"}"#)?;
        let request = crate::startup::Request::parse(&[
            OsString::from("--startup-tool"),
            tool.into_os_string(),
            OsString::from("--startup-request"),
            payload.into_os_string(),
            OsString::from("--startup-data-directory"),
            directory.clone().into_os_string(),
        ])?;
        for phase in 0..3 {
            let (commands, incoming) = mpsc::channel();
            let (_events, notifications) = crate::client::event_channel();
            let mut state =
                super::super::State::pending_startup(commands, notifications, request.clone());
            state.startup_request.take();
            state.fail_startup(&io::Error::other("Synthetic resumable setup failure"));
            state.setup.broker = Some(directory.join("broker.exe"));
            state.setup.speech_error = Some("Synthetic resumable speech failure".into());
            state.input = "Keep this draft through update confirmation".into();
            let mut updates = update_fixture()?;
            updates.approval = Approval::Approved;
            match phase {
                0 => updates.wait_for_stop(),
                1 => updates.task = Some(completed_task(Operation::Install, None)),
                _ => updates.approval = Approval::Queued,
            }
            assert!(updates.installing());
            state.updates = Some(updates);
            state.retry_setup();
            state.retry_speech_setup();
            assert!(
                state.startup_request.is_none(),
                "Text setup restarted during update phase {phase}"
            );
            assert!(
                state.startup.is_none(),
                "Speech setup restarted during update phase {phase}"
            );
            assert!(state.setup.error.is_some() && state.setup.speech_error.is_some());
            assert_eq!(state.model, super::super::ModelLifecycle::Unavailable);
            assert_eq!(state.input, "Keep this draft through update confirmation");
            assert!(
                incoming.try_recv().is_err(),
                "An update must never replay a draft or restart the model"
            );
            drop(state);
        }
        fs::remove_dir_all(directory)
    }

    #[test]
    fn portable_update_requires_exact_release_fingerprint_and_changed_publication_cancels_approval()
    -> io::Result<()> {
        let mut updates = update_fixture()?;
        let version = updates
            .version
            .clone()
            .ok_or_else(|| io::Error::other("Missing version"))?;
        for identity in [
            None,
            Some(String::new()),
            Some("a".repeat(63)),
            Some("A".repeat(64)),
            Some("z".repeat(64)),
        ] {
            for (status, operation) in [
                ("available", Operation::Check),
                ("downloaded", Operation::Download),
            ] {
                let payload = serde_json::json!({"Status":status,"Version":version,"ReleaseIdentity":identity}).to_string();
                assert!(verified_response(&payload, operation, Some(&version), true).is_err());
                assert!(
                    verified_response(&payload, operation, Some(&version), false).is_ok(),
                    "Legacy MSI responses retain their existing protocol"
                );
            }
        }
        updates.approval = Approval::Confirming;
        let same = verified_response(&serde_json::json!({"Status":"available","Version":version,"ReleaseIdentity":"a".repeat(64)}).to_string(), Operation::Check, None, true)?;
        assert!(!updates.select_candidate(same));
        assert!(updates.downloaded && updates.confirmation_pending());
        assert!(updates.verified_download());
        let changed = verified_response(&serde_json::json!({"Status":"available","Version":version,"ReleaseIdentity":"b".repeat(64)}).to_string(), Operation::Check, None, true)?;
        assert!(updates.select_candidate(changed));
        assert!(!updates.downloaded);
        assert!(!updates.confirmation_pending());
        assert!(updates.release_identity.is_none());
        assert!(!updates.verified_download());
        assert!(!updates.should_close());
        updates.wait_for_stop();
        assert!(!updates.approval.is_waiting_for_stop());
        Ok(())
    }

    #[test]
    fn update_results_reject_noncanonical_out_of_bounds_and_nonnewer_versions() {
        assert_eq!(parse_version("255.255.65535"), Some((255, 255, 65535)));
        for invalid in [
            "",
            "0.01.1",
            "00.2.0",
            "0.2",
            "0.2.0.0",
            "0.2.0-beta",
            "256.0.0",
            "0.256.0",
            "0.0.65536",
            "0.2.+1",
            "0.0.0",
            env!("CARGO_PKG_VERSION"),
        ] {
            for (status, operation) in [
                ("available", Operation::Check),
                ("downloaded", Operation::Download),
                ("queued", Operation::Install),
            ] {
                let text = serde_json::json!({"Status": status, "Version": invalid}).to_string();
                assert!(response(&text, operation, Some(invalid)).is_err());
            }
        }
    }

    #[test]
    fn update_results_bind_download_and_install_to_the_selected_version() -> io::Result<()> {
        let candidate = next_version(env!("CARGO_PKG_VERSION"))?;
        let mismatched = next_version(&candidate)?;
        assert!(response(r#"{"Status":"no-release"}"#, Operation::Check, None).is_ok());
        assert!(
            response(
                &serde_json::json!({"Status": "available", "Version": &candidate}).to_string(),
                Operation::Check,
                None
            )
            .is_ok()
        );
        assert!(
            response(
                r#"{"Status":"available","Version":"../other"}"#,
                Operation::Check,
                None
            )
            .is_err()
        );
        assert!(
            response(
                &serde_json::json!({"Status": "downloaded", "Version": &candidate}).to_string(),
                Operation::Download,
                Some(&candidate)
            )
            .is_ok()
        );
        assert!(
            response(
                &serde_json::json!({"Status": "queued", "Version": mismatched}).to_string(),
                Operation::Install,
                Some(&candidate)
            )
            .is_err()
        );
        let selected = response(
            &serde_json::json!({"Status": "queued", "Version": &candidate}).to_string(),
            Operation::Install,
            Some(&candidate),
        )?;
        assert_eq!(selected.status, "queued");
        assert_eq!(selected.version.as_deref(), Some(candidate.as_str()));
        Ok(())
    }

    #[test]
    fn repeat_checks_omit_selected_version_and_portable_requests_never_select_msi() {
        let root = std::env::temp_dir().join("Bonsai portable request fixture");
        let mut installation = Installation {
            tool: root.join("Swift.exe"),
            root: root.clone(),
            handoff: root.join("chat-startup-fixture.update.json"),
            portable: true,
        };
        for portable in [true, false] {
            installation.portable = portable;
            let check = update_request(
                &installation,
                Operation::Check,
                Some("0.9.0"),
                Some(&"a".repeat(64)),
                true,
                false,
                None,
            );
            assert!(check.get("version").is_none());
            assert!(check.get("manual").is_none());
            assert_eq!(
                check["operation"],
                if portable { "portable-check" } else { "check" }
            );
            let manual_check = update_request(
                &installation,
                Operation::Check,
                Some("0.9.0"),
                Some(&"a".repeat(64)),
                true,
                true,
                None,
            );
            assert_eq!(manual_check["manual"], true);
            let progress_file = root.join("progress.json");
            let download = update_request(
                &installation,
                Operation::Download,
                Some("0.9.0"),
                Some(&"a".repeat(64)),
                true,
                false,
                Some(&progress_file),
            );
            assert_eq!(download["version"], "0.9.0");
            assert_eq!(download["progressPath"], serde_json::json!(progress_file));
            assert_eq!(
                download["operation"],
                if portable {
                    "portable-download"
                } else {
                    "download"
                }
            );
            assert_eq!(download.get("installationDirectory").is_none(), portable);
            assert!(check.get("releaseIdentity").is_none());
            assert!(download.get("releaseIdentity").is_none());
            let install = update_request(
                &installation,
                Operation::Install,
                Some("0.9.0"),
                Some(&"a".repeat(64)),
                true,
                false,
                None,
            );
            assert_eq!(install.get("releaseIdentity").is_some(), portable);
            if portable {
                assert_eq!(install["releaseIdentity"], "a".repeat(64));
                assert_eq!(install["restart"], true);
            }
        }
    }

    #[test]
    fn only_maintenance_layout_enables_legacy_installer_updates() {
        let root = std::env::temp_dir().join("Bonsai update fixture");
        let handoff = root.join("session.update.json");
        assert!(
            Installation::from_startup(&root.join("bin/bonsai-tools.exe"), handoff.clone())
                .is_none()
        );
        assert!(
            Installation::from_startup(&root.join("maintenance/bonsai-tools.exe"), handoff)
                .is_some()
        );
    }

    #[test]
    fn portable_updates_require_explicit_bundle_launch_and_accept_renamed_executables()
    -> io::Result<()> {
        let root = std::env::temp_dir().join("Bonsai portable update fixture");
        let tool = root.join("My Swift.exe");
        let handoff = root.join("chat-startup-fixture.update.json");
        let chat = root.join("application-bundles/digest/versions/package/bin/bonsai-chat.exe");
        assert!(Installation::for_launch(&tool, handoff.clone(), &chat, false).is_none());
        let selected = Installation::for_launch(&tool, handoff.clone(), &chat, true)
            .ok_or_else(|| io::Error::other("Rejected a renamed portable launch."))?;
        assert!(selected.portable);
        assert_eq!(selected.tool, tool);
        assert!(
            Installation::for_launch(&tool, handoff, &root.join("bin/bonsai-chat.exe"), true)
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn offline_update_failures_stay_out_of_chat_area_and_show_compact_alert_in_settings()
    -> io::Result<()> {
        use egui_kittest::{Harness, kittest::Queryable as _};

        for (operation, raw_error, expected_status) in [
            (
                Operation::Check,
                "No internet connection: Native HTTPS request failed: host not found",
                "No internet connection. Couldn't check for updates.",
            ),
            (
                Operation::Check,
                "No internet connection: GitHub update requests are paused until Unix time 9999999999 after a network failure. Your installed app is unchanged.",
                "No internet connection. Couldn't check for updates.",
            ),
            (
                Operation::Check,
                "Native HTTPS request failed: io: No such host is known. (os error 11001)",
                "No internet connection. Couldn't check for updates.",
            ),
            (
                Operation::Download,
                "The update operation timed out.",
                "No internet connection. Couldn't download the update.",
            ),
            (
                Operation::Install,
                "No internet connection: Native HTTPS request failed: connection failed",
                "No internet connection. Couldn't verify the update before installing.",
            ),
        ] {
            let mut updates = update_fixture()?;
            updates.version = None;
            updates.downloaded = false;
            updates.release_identity = None;
            let diagnostic = updates.operation_failed(operation, &io::Error::other(raw_error));
            assert!(diagnostic.contains(raw_error));
            assert!(updates.error_offline);
            assert!(updates.error_notice().is_none());
            assert_eq!(updates.status, expected_status);
        }

        // Non-offline failures must continue surfacing in the shared chat alert panel.
        for non_offline in [
            "GitHub update check failed (HTTP 403). Your installed app is unchanged.",
            "Update signature invalid",
            "Application update process cleanup could not be confirmed. Synthetic failure.",
        ] {
            let mut updates = update_fixture()?;
            updates.operation_failed(Operation::Check, &io::Error::other(non_offline));
            assert!(!updates.error_offline);
            assert!(updates.error_notice().is_some());
        }

        // Offline failure never renders an alert in the chat area, and shows only the
        // compact inline notice inside Settings -> Application.
        for (size, theme) in [
            ([480.0, 480.0], egui::ThemePreference::Light),
            ([1180.0, 860.0], egui::ThemePreference::Dark),
        ] {
            let (mut state, _commands) = update_state()?;
            let mut updates = state
                .updates
                .take()
                .ok_or_else(|| io::Error::other("Missing updates"))?;
            updates.version = None;
            updates.downloaded = false;
            updates.release_identity = None;
            updates.operation_failed(
                Operation::Check,
                &io::Error::other(
                    "No internet connection: Native HTTPS request failed: host not found",
                ),
            );
            state.updates = Some(updates);

            let mut harness = Harness::builder()
                .with_size(size)
                .with_context_setup(super::super::configure_test_context)
                .build_ui_state(
                    |ui, state: &mut super::super::State| {
                        state.handle_input_shortcuts(ui.ctx());
                        state.draw(ui);
                    },
                    state,
                );
            harness.ctx.set_theme(theme);
            harness.run();
            assert!(harness.state().active_alerts().is_empty());
            assert!(harness.query_by_label("Update needs attention").is_none());
            assert!(harness.query_by_label("1 alert").is_none());
            assert!(harness.query_by_label("Offline").is_none());

            harness
                .state_mut()
                .open_settings(super::super::settings::Page::Application);
            harness.run();
            let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
            let offline_badge = harness.get_by_label("Offline").rect();
            let offline_text = harness
                .get_by_label("No internet connection. Couldn't check for updates.")
                .rect();
            let check_button = harness
                .get_by_role_and_label(egui::Role::Button, "Check for updates")
                .rect();
            assert!(bounds.contains_rect(offline_badge));
            assert!(bounds.contains_rect(offline_text));
            assert!(bounds.contains_rect(check_button));
            assert!(harness.query_by_label("Update needs attention").is_none());

            // A subsequent current response clears the offline state and its Settings alert.
            harness
                .state_mut()
                .updates
                .as_mut()
                .ok_or_else(|| io::Error::other("Missing updates"))?
                .operation_finished(
                    Operation::Check,
                    Response {
                        status: "current".into(),
                        version: None,
                        release_identity: None,
                    },
                );
            harness.run();
            assert!(harness.query_by_label("Offline").is_none());
            assert!(harness.query_by_label("Swift is up to date.").is_some());
        }
        Ok(())
    }

    #[test]
    fn update_scratch_guard_cleans_up_only_when_process_stop_is_confirmed() -> io::Result<()> {
        let scratch = UpdateScratch::create()?;
        let path = scratch.path()?.to_owned();
        for name in ["request.json", "stdout.json", "stderr.txt"] {
            fs::write(path.join(name), b"{}")?;
        }
        drop(scratch);
        assert!(!path.exists());

        let retained = UpdateScratch::create()?;
        let retained_path = retained.path()?.to_owned();
        fs::write(retained_path.join("request.json"), b"{}")?;
        retained.set_cleanup_allowed(false);
        drop(retained);
        assert!(retained_path.exists());
        fs::remove_file(retained_path.join("request.json"))?;
        fs::remove_dir(retained_path)?;

        // Idempotent UpdateScratch::cleanup and partial file set (request.json only).
        let mut partial_only = UpdateScratch::create()?;
        let partial_path = partial_only.path()?.to_owned();
        fs::write(partial_path.join("request.json"), b"{}")?;
        partial_only.cleanup();
        assert!(!partial_path.exists());
        assert!(partial_only.path().is_err());
        partial_only.cleanup();

        // Process::stop idempotency and wait_for_exit rejection after stop.
        let tool_spec = ToolProcessSpec {
            executable: PathBuf::from(r"C:\Windows\System32\where.exe"),
            arguments: vec!["where.exe".into()],
            working_directory: std::env::temp_dir(),
            stdout: std::env::temp_dir().join(format!("BonsaiUpdOut-{}.txt", std::process::id())),
            stderr: std::env::temp_dir().join(format!("BonsaiUpdErr-{}.txt", std::process::id())),
            environment: BTreeMap::new(),
        };
        if let Ok(owned) = OwnedProcess::start_tool(&tool_spec) {
            let owned_scratch = UpdateScratch::create()?;
            let owned_path = owned_scratch.path()?.to_owned();
            let mut proc_guard = Process::new(owned, &owned_scratch);
            proc_guard.stop(Duration::from_secs(2))?;
            proc_guard.stop(Duration::from_secs(2))?;
            assert!(proc_guard.wait_for_exit(Duration::from_millis(10)).is_err());
            drop(proc_guard);
            drop(owned_scratch);
            assert!(!owned_path.exists());
        }
        let _ = fs::remove_file(tool_spec.stdout);
        let _ = fs::remove_file(tool_spec.stderr);

        // Pre-cancelled execute() returns error cleanly and cleans its UpdateScratch.
        let installation = Installation {
            tool: PathBuf::from(r"C:\Windows\System32\where.exe"),
            root: std::env::temp_dir(),
            handoff: std::env::temp_dir().join("handoff.json"),
            portable: true,
        };
        let cancelled = AtomicBool::new(true);
        let progress = Arc::new(Mutex::new(None));
        let cancel_err = execute(
            &installation,
            Operation::Check,
            None,
            None,
            false,
            false,
            true,
            &progress,
            None,
            &cancelled,
        );
        assert!(cancel_err.is_err());
        Ok(())
    }

    #[test]
    fn download_progress_deferred_status_and_installing_strip_render_cleanly() -> io::Result<()> {
        use egui_kittest::{Harness, kittest::Queryable as _};

        let mut updates = update_fixture()?;
        let version = updates
            .version
            .clone()
            .ok_or_else(|| io::Error::other("Missing fixture version"))?;
        updates.downloaded = false;
        updates.release_identity = None;
        let task = completed_task(Operation::Download, None);
        if let Ok(mut guard) = task.progress.lock() {
            *guard = Some(DownloadProgress {
                phase: "downloading".into(),
                downloaded_bytes: 25 * 1024 * 1024,
                total_bytes: 50 * 1024 * 1024,
            });
        }
        updates.task = Some(task);
        let progress_harness = Harness::builder().with_size([640.0, 240.0]).build_ui_state(
            |ui, updates: &mut Updates| updates.controls(ui, InstallReadiness::Ready),
            updates,
        );
        assert!(
            progress_harness
                .query_by_label(&format!("Downloading version {version}…"))
                .is_some()
        );
        assert!(
            progress_harness
                .query_by_label("50% · 25.0 MiB / 50.0 MiB")
                .is_some()
        );

        let mut deferred_updates = update_fixture()?;
        deferred_updates.defer();
        let deferred_harness = Harness::builder().with_size([640.0, 240.0]).build_ui_state(
            |ui, updates: &mut Updates| updates.controls(ui, InstallReadiness::Ready),
            deferred_updates,
        );
        assert!(
            deferred_harness
                .query_by_label(&format!(
                    "Version {version} is ready — will install when you close Swift."
                ))
                .is_some()
        );

        let mut installing_updates = update_fixture()?;
        installing_updates.approval = Approval::Approved;
        installing_updates.wait_for_stop();
        let strip_harness = Harness::builder().with_size([640.0, 240.0]).build_ui_state(
            |ui, updates: &mut Updates| updates.nudge(ui, InstallReadiness::Ready),
            installing_updates,
        );
        assert!(
            strip_harness
                .query_by_label(&format!("Updating to v{version}"))
                .is_some()
        );
        Ok(())
    }

    #[test]
    fn settings_restart_button_shows_loading_indicator_while_waiting_and_clears_when_ready()
    -> io::Result<()> {
        use egui_kittest::{
            Harness,
            kittest::{NodeT as _, Queryable as _},
        };

        let (mut state, _commands) = update_state()?;
        state.open_settings(super::super::settings::Page::Application);

        let delays = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&delays);
        let mut harness = Harness::builder()
            .with_size([760.0, 640.0])
            .with_context_setup(move |ctx| {
                super::super::configure_test_context(ctx);
                let recorded = Arc::clone(&recorded);
                ctx.set_request_repaint_callback(move |info| {
                    if let Ok(mut list) = recorded.lock() {
                        list.push(info.delay);
                    }
                });
            })
            .build_ui_state(
                |ui, state: &mut super::super::State| {
                    state.handle_input_shortcuts(ui.ctx());
                    state.draw(ui);
                },
                state,
            );

        // Baseline Ready state: enabled button without a loading indicator.
        let ready_btn = harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(!ready_btn.accesskit_node().is_disabled());
        let ready_width = ready_btn.rect().width();

        // Background startup (for example, speech preparation after model is Ready).
        let (session, _progress) = crate::startup::Session::fixture();
        harness.state_mut().startup = Some(session);
        harness.run_steps(6);
        if let Ok(mut list) = delays.lock() {
            list.clear();
        }
        harness.step();
        let waiting_btn = harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(waiting_btn.accesskit_node().is_disabled());
        assert!(waiting_btn.rect().width() > ready_width);
        let waiting_delays = delays.lock().map(|list| list.clone()).unwrap_or_default();
        assert!(
            waiting_delays
                .iter()
                .any(|delay| *delay >= Duration::from_millis(50)),
            "expected throttled spinner repaint delay while waiting on startup, got {waiting_delays:?}"
        );
        assert!(
            waiting_delays
                .iter()
                .all(|delay| *delay >= Duration::from_millis(50)),
            "spinner must not request immediate 0ms repaints: {waiting_delays:?}"
        );

        // Preparing and Generating model lifecycle phases also show the loading indicator.
        harness.state_mut().startup.take();
        for phase in [
            super::super::ModelLifecycle::Preparing,
            super::super::ModelLifecycle::Generating,
        ] {
            harness.state_mut().model = phase;
            harness.run_steps(6);
            if let Ok(mut list) = delays.lock() {
                list.clear();
            }
            harness.step();
            let btn = harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
            assert!(btn.accesskit_node().is_disabled());
            assert!(btn.rect().width() > ready_width);
            let phase_delays = delays.lock().map(|list| list.clone()).unwrap_or_default();
            assert!(
                phase_delays
                    .iter()
                    .any(|delay| *delay >= Duration::from_millis(50)),
                "expected throttled spinner repaint delay for {phase:?}, got {phase_delays:?}"
            );
        }

        // Returning to Ready clears the loading indicator and restores enabled width.
        harness.state_mut().model = super::super::ModelLifecycle::Ready;
        harness.run_steps(6);
        if let Ok(mut list) = delays.lock() {
            list.clear();
        }
        harness.step();
        let restored_btn = harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(!restored_btn.accesskit_node().is_disabled());
        assert!((restored_btn.rect().width() - ready_width).abs() < 0.5);
        let idle_delays = delays.lock().map(|list| list.clone()).unwrap_or_default();
        assert!(
            !idle_delays
                .iter()
                .any(|delay| *delay >= Duration::from_millis(50)),
            "unexpected spinner repaint when Ready: {idle_delays:?}"
        );

        // Blocked (Unavailable without resumable setup stop) stays disabled without spinner.
        harness.state_mut().model = super::super::ModelLifecycle::Unavailable;
        harness.run_steps(6);
        if let Ok(mut list) = delays.lock() {
            list.clear();
        }
        harness.step();
        let blocked_btn = harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(blocked_btn.accesskit_node().is_disabled());
        assert!((blocked_btn.rect().width() - ready_width).abs() < 0.5);
        assert!(
            harness
                .query_by_label(
                    "If model preparation failed, close Swift before updating the application."
                )
                .is_some()
        );
        let blocked_delays = delays.lock().map(|list| list.clone()).unwrap_or_default();
        assert!(
            !blocked_delays
                .iter()
                .any(|delay| *delay >= Duration::from_millis(50)),
            "unexpected spinner repaint when Blocked: {blocked_delays:?}"
        );

        // MSI mode ("Install update") also shows the loading indicator while Waiting and clears when Ready.
        harness.state_mut().model = super::super::ModelLifecycle::Ready;
        if let Some(updates) = harness.state_mut().updates.as_mut() {
            updates.installation.portable = false;
        }
        harness.run_steps(2);
        let msi_ready_btn = harness.get_by_role_and_label(egui::Role::Button, "Install update");
        assert!(!msi_ready_btn.accesskit_node().is_disabled());
        let msi_ready_width = msi_ready_btn.rect().width();

        harness.state_mut().model = super::super::ModelLifecycle::Generating;
        harness.run_steps(2);
        let msi_waiting_btn = harness.get_by_role_and_label(egui::Role::Button, "Install update");
        assert!(msi_waiting_btn.accesskit_node().is_disabled());
        assert!(msi_waiting_btn.rect().width() > msi_ready_width);

        // Nudge "Restart to update" shows the loading indicator while Waiting and clears when Ready.
        harness.state_mut().show_settings = false;
        if let Some(updates) = harness.state_mut().updates.as_mut() {
            updates.installation.portable = true;
        }
        harness.state_mut().model = super::super::ModelLifecycle::Ready;
        harness.run_steps(2);
        let nudge_ready_btn =
            harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(!nudge_ready_btn.accesskit_node().is_disabled());
        let nudge_ready_width = nudge_ready_btn.rect().width();

        harness.state_mut().model = super::super::ModelLifecycle::Generating;
        harness.run_steps(2);
        let nudge_waiting_btn =
            harness.get_by_role_and_label(egui::Role::Button, "Restart to update");
        assert!(nudge_waiting_btn.accesskit_node().is_disabled());
        assert!(nudge_waiting_btn.rect().width() > nudge_ready_width);
        Ok(())
    }
}
