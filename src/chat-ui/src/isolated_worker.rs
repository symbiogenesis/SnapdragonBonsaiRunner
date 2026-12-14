//! Shared path locking, private scratch, quarantine slots, and piped launch supervision for isolated workers.
#![forbid(unsafe_code)]

use std::{
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io,
    os::windows::fs::{MetadataExt as _, OpenOptionsExt as _},
    path::{Component, Path, PathBuf, Prefix},
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, RecvTimeoutError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use bonsai_windows_credentials::PrivateDirectory;
use bonsai_windows_process::{
    MAX_WORKER_PRIVATE_STORAGE_BYTES, MAX_WORKER_PRIVATE_STORAGE_ENTRIES, OwnedProcess,
    ProcessSpec, SandboxNetwork, SandboxPolicy, check_private_storage_roots,
};

/// Opened directory ancestors plus leaf handle preventing path rebinding through worker teardown.
pub(crate) struct PathLock {
    _ancestors: Vec<File>,
    file: File,
    len: u64,
}

impl PathLock {
    /// Opens ancestor directories from drive root down and locks a local regular file for reading.
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        if !path.is_absolute()
            || !matches!(
                path.components().next(),
                Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_))
            )
            || path
                .components()
                .any(|part| matches!(part, Component::CurDir | Component::ParentDir))
        {
            return Err(io::Error::other("Invalid local file path"));
        }
        bonsai_windows_process::require_local_data_drive(path)?;
        let mut ancestors = Vec::new();
        for ancestor in path
            .ancestors()
            .skip(1)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            // FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES blocks ancestor rename/rebind.
            let directory = OpenOptions::new()
                .read(true)
                .access_mode(0x81)
                .share_mode(3)
                .custom_flags(0x0220_0000)
                .open(ancestor)?;
            let metadata = directory.metadata()?;
            if !metadata.is_dir() || metadata.file_attributes() & 0x400 != 0 {
                return Err(io::Error::other("Redirected file ancestry"));
            }
            ancestors.push(directory);
        }
        let file = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .custom_flags(0x0020_0000)
            .open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("Invalid regular file"));
        }
        Ok(Self {
            _ancestors: ancestors,
            file,
            len: metadata.len(),
        })
    }

    /// Locks a nonempty local regular file within an optional byte cap.
    pub(crate) fn open_nonempty(path: &Path, max_bytes: Option<u64>) -> io::Result<Self> {
        let lock = Self::open(path)?;
        if lock.len == 0 || max_bytes.is_some_and(|cap| lock.len > cap) {
            return Err(io::Error::other("Invalid file size"));
        }
        Ok(lock)
    }

    pub(crate) const fn len(&self) -> u64 {
        self.len
    }

    pub(crate) const fn file(&self) -> &File {
        &self.file
    }
}

/// Private per-launch temporary directory with known fixed child entries.
pub(crate) struct WorkerScratch {
    directory: Option<PrivateDirectory>,
    stderr_file: Option<&'static str>,
}

impl WorkerScratch {
    /// Creates a private scratch directory containing a `worker` writable subdirectory.
    pub(crate) fn create(stderr_file: Option<&'static str>) -> io::Result<Self> {
        let directory = PrivateDirectory::create(&std::env::temp_dir())?;
        if let Err(error) = fs::create_dir(directory.path().join("worker")) {
            let path = directory.path().to_owned();
            drop(directory);
            let _removed = fs::remove_dir(path);
            return Err(error);
        }
        Ok(Self {
            directory: Some(directory),
            stderr_file,
        })
    }

    pub(crate) fn path(&self) -> io::Result<&Path> {
        self.directory
            .as_ref()
            .map(PrivateDirectory::path)
            .ok_or_else(|| io::Error::other("Worker scratch already released"))
    }

    pub(crate) fn worker_dir(&self) -> io::Result<PathBuf> {
        self.path().map(|path| path.join("worker"))
    }

    /// Removes known scratch entries and the private directory without traversing unknown files.
    pub(crate) fn cleanup(&mut self) -> io::Result<()> {
        let Some(directory) = self.directory.take() else {
            return Ok(());
        };
        let path = directory.path().to_owned();
        let entry_result = (|| -> io::Result<()> {
            if let Some(name) = self.stderr_file {
                let stderr = path.join(name);
                if stderr.try_exists()? {
                    fs::remove_file(stderr)?;
                }
            }
            let worker = path.join("worker");
            if self.stderr_file.is_none() || worker.try_exists()? {
                fs::remove_dir(worker)?;
            }
            Ok(())
        })();
        drop(directory);
        entry_result?;
        fs::remove_dir(path)
    }
}

impl Drop for WorkerScratch {
    fn drop(&mut self) {
        let _removed = self.cleanup();
    }
}

/// Verifies a [`WorkerScratch`] tree stays within the 64 MiB and 1,024-entry private storage caps.
pub(crate) fn check_scratch_private_storage(scratch: &WorkerScratch) -> io::Result<(u64, usize)> {
    let root = scratch.path()?.to_path_buf();
    check_private_storage_roots(
        std::slice::from_ref(&root),
        MAX_WORKER_PRIVATE_STORAGE_BYTES,
        MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
    )
}

/// Enforces the 64 MiB and 1,024-entry private storage caps across the worker's
/// contained storage roots and private scratch directory.
pub(crate) fn check_worker_private_storage(
    process: &OwnedProcess,
    scratch: &WorkerScratch,
) -> io::Result<(u64, usize)> {
    let budget = process.check_private_storage_budget(
        MAX_WORKER_PRIVATE_STORAGE_BYTES,
        MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
    )?;
    let _scratch_budget = check_scratch_private_storage(scratch)?;
    Ok(budget)
}

/// Live storage-budget verifier bound to an active sandboxed worker and its scratch tree.
pub(crate) struct WorkerStorage<'a> {
    process: &'a OwnedProcess,
    scratch: &'a WorkerScratch,
    error: &'static str,
}

impl WorkerStorage<'_> {
    /// Fails closed when private scratch or AppContainer storage exceeds 64 MiB or 1,024 entries.
    pub(crate) fn check<E>(&self) -> Result<(), E>
    where
        E: From<&'static str>,
    {
        check_worker_private_storage(self.process, self.scratch)
            .map(|_| ())
            .map_err(|_| E::from(self.error))
    }
}

struct Quarantined {
    _source: Option<PathLock>,
    _executable: PathLock,
    _scratch: WorkerScratch,
    _reader: Option<JoinHandle<()>>,
}

/// Per-subsystem single-active admission gate and permanent post-failure quarantine.
pub(crate) struct WorkerSlot {
    active: AtomicBool,
    admission_closed: AtomicBool,
    quarantine: OnceLock<Quarantined>,
}

/// Admission rejection reason for a [`WorkerSlot`].
#[derive(Clone, Copy)]
pub(crate) enum SlotError {
    Active,
    Closed,
}

/// Releases active-slot ownership when dropped.
pub(crate) struct WorkerGuard<'a>(&'a WorkerSlot);

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        self.0.active.store(false, Ordering::Release);
    }
}

impl WorkerSlot {
    pub(crate) const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            admission_closed: AtomicBool::new(false),
            quarantine: OnceLock::new(),
        }
    }

    pub(crate) fn acquire(&self) -> Result<WorkerGuard<'_>, SlotError> {
        self.active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| SlotError::Active)?;
        let guard = WorkerGuard(self);
        if self.is_closed() {
            return Err(SlotError::Closed);
        }
        Ok(guard)
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.admission_closed.load(Ordering::Acquire)
    }

    pub(crate) fn close_admission(&self) {
        self.admission_closed.store(true, Ordering::Release);
    }

    pub(crate) fn quarantine(
        &self,
        source: Option<PathLock>,
        executable: PathLock,
        scratch: WorkerScratch,
        reader: Option<JoinHandle<()>>,
    ) {
        self.close_admission();
        self.quarantine.get_or_init(|| Quarantined {
            _source: source,
            _executable: executable,
            _scratch: scratch,
            _reader: reader,
        });
    }
}

/// Locked source/executable handles, private scratch, and process spec for an offline worker launch.
pub(crate) struct SandboxedLaunch {
    source: PathLock,
    executable: PathLock,
    scratch: WorkerScratch,
    specification: ProcessSpec,
    policy: SandboxPolicy,
}

impl SandboxedLaunch {
    #[expect(
        clippy::too_many_arguments,
        reason = "Captures the exact per-importer path caps, scratch filenames, memory limit, arguments, and error texts."
    )]
    pub(crate) fn prepare(
        path: &Path,
        max_source_bytes: Option<u64>,
        stdout_file: &'static str,
        stderr_file: &'static str,
        memory_limit_bytes: usize,
        arguments: Vec<OsString>,
        source_error: &'static str,
        isolation_error: &'static str,
    ) -> Result<Self, &'static str> {
        let source = PathLock::open_nonempty(path, max_source_bytes).map_err(|_| source_error)?;
        let executable_path = std::env::current_exe().map_err(|_| isolation_error)?;
        let executable =
            PathLock::open_nonempty(&executable_path, None).map_err(|_| isolation_error)?;
        let scratch = WorkerScratch::create(Some(stderr_file)).map_err(|_| isolation_error)?;
        let directory = scratch.path().map_err(|_| isolation_error)?;
        let working_directory = scratch.worker_dir().map_err(|_| isolation_error)?;
        let specification = ProcessSpec {
            executable: executable_path.clone(),
            arguments,
            working_directory: working_directory.clone(),
            stdout: directory.join(stdout_file),
            stderr: directory.join(stderr_file),
            memory_limit_bytes,
            active_process_limit: 1,
        };
        let policy = SandboxPolicy {
            readonly_paths: vec![executable_path, path.to_owned()],
            writable_directory: working_directory,
        };
        Ok(Self {
            source,
            executable,
            scratch,
            specification,
            policy,
        })
    }
}

/// Diagnostic error strings mapped during [`run_sandboxed_piped`].
#[derive(Clone, Copy)]
pub(crate) struct WorkerErrors {
    pub(crate) isolation: &'static str,
    pub(crate) reboot_pending: &'static str,
    pub(crate) unavailable: &'static str,
    pub(crate) protocol: &'static str,
    pub(crate) storage: &'static str,
    pub(crate) cleanup: &'static str,
}

/// Launches an offline piped worker, coordinates host IPC, and quarantines on unconfirmed cleanup.
pub(crate) fn run_sandboxed_piped<R, E, H>(
    slot: &'static WorkerSlot,
    mut launch: SandboxedLaunch,
    cleanup_limit: Duration,
    errors: WorkerErrors,
    start_reader: impl FnOnce(File, File) -> io::Result<(JoinHandle<()>, H)>,
    relay: impl FnOnce(H, &WorkerStorage<'_>) -> Result<R, E>,
) -> Result<R, E>
where
    E: From<&'static str>,
{
    let (process, input, output) = match OwnedProcess::start_sandboxed_piped(
        &launch.specification,
        &launch.policy,
        SandboxNetwork::Offline,
    ) {
        Ok(started) => started,
        Err(error) if !bonsai_windows_process::process_start_cleanup_unconfirmed(&error) => {
            if error.kind() == io::ErrorKind::Unsupported {
                return Err(E::from(
                    if bonsai_windows_process::windows_reboot_pending() {
                        errors.reboot_pending
                    } else {
                        errors.unavailable
                    },
                ));
            }
            return Err(E::from(errors.isolation));
        }
        Err(_) => {
            slot.quarantine(Some(launch.source), launch.executable, launch.scratch, None);
            return Err(E::from(errors.cleanup));
        }
    };
    let Ok((reader, host_state)) = start_reader(input, output) else {
        if process.stop(cleanup_limit).is_err() {
            slot.quarantine(Some(launch.source), launch.executable, launch.scratch, None);
            drop(process);
            return Err(E::from(errors.cleanup));
        }
        drop(process);
        if launch.scratch.cleanup().is_err() {
            slot.close_admission();
            return Err(E::from(errors.cleanup));
        }
        return Err(E::from(errors.isolation));
    };
    let mut result = {
        let storage = WorkerStorage {
            process: &process,
            scratch: &launch.scratch,
            error: errors.storage,
        };
        let mut relay_result = match storage.check::<E>() {
            Ok(()) => relay(host_state, &storage),
            Err(storage_err) => {
                drop(host_state);
                Err(storage_err)
            }
        };
        if relay_result.is_ok()
            && let Err(storage_err) = storage.check::<E>()
        {
            relay_result = Err(storage_err);
        }
        relay_result
    };
    // `host_state` (channel endpoints) is dropped before exit/stop so the reader wakes cleanly.
    let teardown = finish_worker_teardown(&result, &process, cleanup_limit);
    if matches!(teardown, TeardownOutcome::QuarantineNeeded) {
        slot.quarantine(
            Some(launch.source),
            launch.executable,
            launch.scratch,
            Some(reader),
        );
        drop(process);
        return Err(E::from(errors.cleanup));
    }
    if reader.join().is_err() && result.is_ok() {
        result = Err(E::from(errors.protocol));
    }
    drop(process);
    if launch.scratch.cleanup().is_err() {
        slot.close_admission();
        return Err(E::from(errors.cleanup));
    }
    match teardown {
        TeardownOutcome::Confirmed => result,
        TeardownOutcome::FailedExit => Err(E::from(errors.protocol)),
        TeardownOutcome::QuarantineNeeded => Err(E::from(errors.cleanup)),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TeardownOutcome {
    Confirmed,
    FailedExit,
    QuarantineNeeded,
}

fn decide_teardown(
    relay_ok: bool,
    wait_clean: bool,
    stop_process: impl FnOnce() -> bool,
) -> TeardownOutcome {
    if !relay_ok {
        return if stop_process() {
            TeardownOutcome::Confirmed
        } else {
            TeardownOutcome::QuarantineNeeded
        };
    }
    if wait_clean {
        return TeardownOutcome::Confirmed;
    }
    if stop_process() {
        TeardownOutcome::FailedExit
    } else {
        TeardownOutcome::QuarantineNeeded
    }
}

fn finish_worker_teardown<R, E>(
    result: &Result<R, E>,
    process: &OwnedProcess,
    cleanup_limit: Duration,
) -> TeardownOutcome {
    let relay_ok = result.is_ok();
    let wait_clean = relay_ok
        && matches!(
            process.wait_for_exit(cleanup_limit),
            Ok(Some(0)) if matches!(process.active_processes(), Ok(0))
        );
    decide_teardown(relay_ok, wait_clean, || process.stop(cleanup_limit).is_ok())
}

const STORAGE_CHECK_INTERVAL_POLLS: u32 = 10;

/// Polls a bounded worker channel until an item arrives, `deadline` expires, `cancelled` is set, or storage exceeds bounds.
#[expect(
    clippy::too_many_arguments,
    reason = "Carries explicit channel, cancellation, deadline, poll cadence, storage check, and failure mappers."
)]
pub(crate) fn recv_until<T, E>(
    receiver: &Receiver<Result<T, E>>,
    cancelled: &AtomicBool,
    deadline: Instant,
    poll: Duration,
    mut check_storage: impl FnMut() -> Result<(), E>,
    on_cancel: impl FnOnce() -> E,
    on_timeout: impl FnOnce() -> E,
    on_disconnect: impl FnOnce() -> E,
) -> Result<T, E> {
    let mut poll_tick = 0_u32;
    loop {
        if cancelled.load(Ordering::Acquire) {
            return Err(on_cancel());
        }
        if poll_tick == 0 {
            check_storage()?;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(on_timeout());
        }
        match receiver.recv_timeout(poll.min(remaining)) {
            Ok(result) => {
                if cancelled.load(Ordering::Acquire) {
                    return Err(on_cancel());
                }
                if result.is_ok() {
                    check_storage()?;
                }
                return result;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(on_disconnect()),
        }
        poll_tick = (poll_tick + 1) % STORAGE_CHECK_INTERVAL_POLLS;
    }
}

pub(crate) fn le_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    offset
        .checked_add(4)
        .and_then(|end| bytes.get(offset..end))
        .and_then(|slice| slice.try_into().ok())
        .map(u32::from_le_bytes)
}

pub(crate) fn le_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    offset
        .checked_add(8)
        .and_then(|end| bytes.get(offset..end))
        .and_then(|slice| slice.try_into().ok())
        .map(u64::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_WORKER_PRIVATE_STORAGE_BYTES, MAX_WORKER_PRIVATE_STORAGE_ENTRIES, PathLock,
        TeardownOutcome, WorkerScratch, check_private_storage_roots, check_scratch_private_storage,
        decide_teardown,
    };
    use std::{
        fs::{self, File},
        io,
        path::PathBuf,
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct TempDirCleanup(PathBuf);

    impl Drop for TempDirCleanup {
        fn drop(&mut self) {
            let _removed = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn teardown_stops_worker_before_deciding_quarantine_on_unclean_exit() {
        let mut stop_calls = 0_usize;
        assert_eq!(
            decide_teardown(true, true, || {
                stop_calls += 1;
                true
            }),
            TeardownOutcome::Confirmed
        );
        assert_eq!(stop_calls, 0);

        assert_eq!(
            decide_teardown(true, false, || {
                stop_calls += 1;
                true
            }),
            TeardownOutcome::FailedExit
        );
        assert_eq!(stop_calls, 1);

        assert_eq!(
            decide_teardown(true, false, || {
                stop_calls += 1;
                false
            }),
            TeardownOutcome::QuarantineNeeded
        );
        assert_eq!(stop_calls, 2);

        assert_eq!(
            decide_teardown(false, false, || {
                stop_calls += 1;
                true
            }),
            TeardownOutcome::Confirmed
        );
        assert_eq!(stop_calls, 3);

        assert_eq!(
            decide_teardown(false, false, || {
                stop_calls += 1;
                false
            }),
            TeardownOutcome::QuarantineNeeded
        );
        assert_eq!(stop_calls, 4);

        // Failed relay with wait_clean = true still invokes stop_process before deciding.
        assert_eq!(
            decide_teardown(false, true, || {
                stop_calls += 1;
                true
            }),
            TeardownOutcome::Confirmed
        );
        assert_eq!(stop_calls, 5);
    }

    #[test]
    fn worker_scratch_budget_rejects_byte_and_entry_exhaustion_and_cleans_up_on_drop()
    -> io::Result<()> {
        let scratch = WorkerScratch::create(Some("worker.stderr"))?;
        let scratch_path = scratch.path()?.to_path_buf();
        let worker_dir = scratch.worker_dir()?;
        assert_eq!(check_scratch_private_storage(&scratch)?, (0, 1));
        assert_eq!(
            check_private_storage_roots(
                std::slice::from_ref(&worker_dir),
                MAX_WORKER_PRIVATE_STORAGE_BYTES,
                MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
            )?,
            (0, 0)
        );

        let stderr_path = scratch_path.join("worker.stderr");
        fs::write(&stderr_path, b"diagnostic tail\n")?;
        assert_eq!(check_scratch_private_storage(&scratch)?, (16, 2));

        // Byte exhaustion (> 64 MiB) rejects via both the scratch helper and direct root check.
        let oversized = worker_dir.join("oversized.bin");
        let file = File::create(&oversized)?;
        file.set_len(MAX_WORKER_PRIVATE_STORAGE_BYTES + 1)?;
        drop(file);
        assert_eq!(
            check_scratch_private_storage(&scratch)
                .err()
                .map(|err| err.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        assert_eq!(
            check_private_storage_roots(
                std::slice::from_ref(&worker_dir),
                MAX_WORKER_PRIVATE_STORAGE_BYTES,
                MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
            )
            .err()
            .map(|err| err.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        fs::remove_file(&oversized)?;
        assert_eq!(check_scratch_private_storage(&scratch)?, (16, 2));

        // Entry exhaustion (> 1,024 entries) rejects via both checks.
        for idx in 0..=MAX_WORKER_PRIVATE_STORAGE_ENTRIES {
            File::create(worker_dir.join(format!("e{idx}.tmp")))?;
        }
        assert_eq!(
            check_scratch_private_storage(&scratch)
                .err()
                .map(|err| err.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        assert_eq!(
            check_private_storage_roots(
                std::slice::from_ref(&worker_dir),
                MAX_WORKER_PRIVATE_STORAGE_BYTES,
                MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
            )
            .err()
            .map(|err| err.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        for idx in 0..=MAX_WORKER_PRIVATE_STORAGE_ENTRIES {
            fs::remove_file(worker_dir.join(format!("e{idx}.tmp")))?;
        }
        assert_eq!(check_scratch_private_storage(&scratch)?, (16, 2));

        // Dropping WorkerScratch removes stderr, worker, and private root cleanly.
        drop(scratch);
        assert!(!scratch_path.exists());

        // Explicit cleanup is also complete and idempotent.
        let mut explicit = WorkerScratch::create(Some("worker.stderr"))?;
        let explicit_path = explicit.path()?.to_path_buf();
        fs::write(explicit_path.join("worker.stderr"), b"tail")?;
        explicit.cleanup()?;
        assert!(!explicit_path.exists());
        explicit.cleanup()?;

        // Unexpected files left inside worker fail cleanup closed without recursive traversal.
        let mut dirty = WorkerScratch::create(None)?;
        let dirty_path = dirty.path()?.to_path_buf();
        let _guard = TempDirCleanup(dirty_path.clone());
        fs::write(dirty.worker_dir()?.join("unexpected.bin"), b"stray")?;
        assert!(dirty.cleanup().is_err());
        assert!(dirty_path.exists());
        Ok(())
    }

    #[test]
    fn path_lock_blocks_nested_rename_deletion_and_reparse_while_allowing_sibling_publication()
    -> io::Result<()> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?;
        let root = std::env::temp_dir().join(format!(
            "Bonsai-PathLock-{}-{}",
            std::process::id(),
            stamp.as_nanos()
        ));
        fs::create_dir(&root)?;
        let _cleanup = TempDirCleanup(root.clone());

        let outer = root.join("outer");
        let inner = outer.join("inner");
        fs::create_dir_all(&inner)?;
        let locked_file = inner.join("locked.bin");
        fs::write(&locked_file, b"locked-payload")?;

        let target_dir = root.join("junction-target");
        fs::create_dir(&target_dir)?;
        let target_leaf = target_dir.join("leaf.bin");
        fs::write(&target_leaf, b"target-data")?;
        let junction_dir = root.join("junction-link");
        let comspec =
            std::env::var_os("ComSpec").ok_or_else(|| io::Error::other("Missing ComSpec"))?;
        let mklink = Command::new(comspec)
            .args(["/d", "/c", "mklink", "/J"])
            .arg(&junction_dir)
            .arg(&target_dir)
            .output()?;
        if !mklink.status.success() {
            return Err(io::Error::other("mklink /J failed in test fixture"));
        }

        let lock = PathLock::open_nonempty(&locked_file, Some(64))?;
        assert_eq!(lock.len(), 14);

        // Locked leaf cannot be written, renamed, or deleted while PathLock is held.
        assert!(fs::write(&locked_file, b"tamper").is_err());
        assert!(fs::rename(&locked_file, inner.join("renamed.bin")).is_err());
        assert!(fs::remove_file(&locked_file).is_err());

        // Immediate parent and nested ancestor directories cannot be renamed or deleted.
        assert!(fs::rename(&inner, outer.join("inner-moved")).is_err());
        assert!(fs::remove_dir(&inner).is_err());
        assert!(fs::rename(&outer, root.join("outer-moved")).is_err());
        assert!(fs::remove_dir(&outer).is_err());
        assert!(fs::remove_dir_all(&outer).is_err());

        // Reparse/junction ancestors and leaves are rejected by PathLock.
        assert!(PathLock::open(&junction_dir.join("leaf.bin")).is_err());
        assert!(PathLock::open(&junction_dir).is_err());

        // Sibling publication in the same parent directory remains allowed.
        let sibling_tmp = inner.join("sibling.tmp");
        let sibling_pub = inner.join("sibling.pub");
        fs::write(&sibling_tmp, b"sibling-v1")?;
        fs::rename(&sibling_tmp, &sibling_pub)?;
        assert_eq!(fs::read(&sibling_pub)?, b"sibling-v1");
        fs::remove_file(&sibling_pub)?;
        assert_eq!(fs::read(&locked_file)?, b"locked-payload");

        // After dropping PathLock, renaming, deleting, and full directory cleanup succeed.
        drop(lock);
        let unlocked_file = inner.join("unlocked.bin");
        fs::rename(&locked_file, &unlocked_file)?;
        fs::remove_file(&unlocked_file)?;
        let inner_moved = outer.join("inner-moved");
        fs::rename(&inner, &inner_moved)?;
        let outer_moved = root.join("outer-moved");
        fs::rename(&outer, &outer_moved)?;
        fs::remove_dir(&junction_dir)?;
        fs::remove_dir_all(&root)?;
        assert!(!root.exists());
        Ok(())
    }
}
