//! Encrypted recovery. Disk and DPAPI work run on a dedicated worker.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep the private persistence worker visible only within the native application."
)]
use std::{
    cell::Cell,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek as _, Write},
    os::windows::fs::{MetadataExt as _, OpenOptionsExt as _},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError},
    },
    thread::JoinHandle,
};

mod envelope;

use envelope::MAX_SEALED;

/// Maximum encoded plaintext for a single recovery workspace.
pub(crate) const MAX_BYTES: usize = envelope::MAX_BYTES;

enum Command {
    Save(u64, crate::scrub::ScrubbingBytes, SnapshotSlot, bool),
    SaveBg(
        u64,
        Box<dyn FnOnce() -> io::Result<Vec<u8>> + Send>,
        SnapshotSlot,
        bool,
    ),
    Erase(u64),
    Fence(SyncSender<()>),
    Shutdown,
}

// Own the plaintext budget from before serialization until the worker has
// finished encryption and replacement. Dropping a rejected command also frees it.
struct SnapshotSlot(Arc<AtomicBool>);

impl SnapshotSlot {
    fn reserve(occupied: &Arc<AtomicBool>) -> Option<Self> {
        occupied
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self(Arc::clone(occupied)))
    }
}

impl Drop for SnapshotSlot {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(crate) enum Event {
    Saved(u64),
    Erased(u64),
    Failed(u64, Failure),
}

/// Result of attempting a non-blocking recovery command dispatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DispatchStatus {
    /// Command was queued on the recovery worker.
    Queued,
    /// Worker is busy or payload was empty/oversized; caller may retry later.
    Busy,
    /// Recovery worker channel disconnected and cannot accept further commands.
    Disconnected,
}

pub(crate) struct Failure {
    stage: &'static str,
    kind: io::ErrorKind,
    windows_code: Option<i32>,
}

impl Failure {
    fn at(stage: &'static str, error: &io::Error) -> Self {
        Self {
            stage,
            kind: error.kind(),
            windows_code: error.raw_os_error(),
        }
    }

    pub(crate) fn workspace_too_large(&self) -> bool {
        self.kind == io::ErrorKind::FileTooLarge
            && matches!(
                self.stage,
                "checking the saved-state limit" | "encoding the workspace"
            )
    }

    pub(crate) fn notice(&self) -> String {
        if self.workspace_too_large() {
            return "The saved workspace would exceed 64 MiB. Unsaved work remains in this window. Saving will retry after the workspace is reduced.".to_owned();
        }
        let advice = match self.windows_code {
            Some(32 | 33) => {
                "Another program is holding the saved file open. The update will retry automatically."
            }
            Some(39 | 112) => "The drive is full. Free disk space so saving can continue.",
            _ if self.kind == io::ErrorKind::PermissionDenied => {
                "Windows denied access. Check folder permissions and security software."
            }
            _ => {
                "The update will retry automatically. Check folder access and available disk space."
            }
        };
        let code = self
            .windows_code
            .map_or_else(String::new, |code| format!(" (Windows error {code})"));
        format!(
            "Could not update saved conversations while {}{code}. {advice} Unsaved work remains in this window.",
            self.stage
        )
    }
}

pub(crate) struct Recovery {
    commands: SyncSender<Command>,
    pub(crate) events: Receiver<Event>,
    worker: Option<JoinHandle<()>>,
    operation: Cell<u64>,
    snapshot_occupied: Arc<AtomicBool>,
    backup_path: Option<PathBuf>,
    preserved_recovery_path: Option<PathBuf>,
}

pub(crate) struct Opened {
    pub(crate) store: Recovery,
    pub(crate) saved: Option<crate::scrub::ScrubbingBytes>,
    pub(crate) load_failed: bool,
    pub(crate) saving_disabled: bool,
}

struct SaveState {
    enabled_persisted: bool,
    erase_pending: bool,
    quarantine_complete: bool,
}

impl SaveState {
    fn disable_and_erase(
        &mut self,
        lock: &mut File,
        path: &Path,
        backup_path: &Path,
        preserved_path: &Path,
    ) -> Result<(), Failure> {
        self.enabled_persisted = false;
        self.erase_pending = true;
        set_saving_disabled(lock, true)
            .map_err(|error| Failure::at("remembering the saving preference", &error))?;
        // Try every copy even when one is locked, retaining the first failure.
        erase(path)
            .and(erase(backup_path))
            .and(erase(preserved_path))
            .map_err(|error| Failure::at("removing the saved workspace", &error))?;
        self.erase_pending = false;
        Ok(())
    }
}

impl Recovery {
    /// Opens one recovery store before starting the native event loop. A file
    /// lock prevents concurrent windows from overwriting each other's recovery.
    pub(crate) fn open(data: &Path) -> io::Result<Opened> {
        Self::open_with_sleep(data, std::thread::sleep)
    }

    #[cfg(test)]
    fn open_without_retry_sleep(data: &Path) -> io::Result<Opened> {
        Self::open_with_sleep(data, |_| {})
    }

    fn open_with_sleep(
        data: &Path,
        mut retry_sleep: impl FnMut(std::time::Duration) + Send + 'static,
    ) -> io::Result<Opened> {
        let path = data.join("chat-recovery.dpapi");
        let backup_path = data.join("chat-recovery.backup.dpapi");
        let preserved_path = data.join("chat-recovery.preserved.dpapi");
        let lock_path = data.join("chat-recovery.lock");
        for candidate in [
            data,
            path.as_path(),
            backup_path.as_path(),
            preserved_path.as_path(),
            lock_path.as_path(),
        ] {
            bonsai_windows_credentials::validate_external_path(candidate)?;
        }
        let mut lock = open_lock(&lock_path)?;
        let (saving_disabled, enabled_persisted) = lock_preference(&mut lock)?;
        let mut save_state = SaveState {
            enabled_persisted,
            erase_pending: saving_disabled,
            quarantine_complete: false,
        };
        let loaded = if saving_disabled {
            Ok(None)
        } else {
            read(&path)
        };
        // A crash or external deletion may leave a secondary copy as the
        // only usable workspace. Keep it eligible for startup recovery.
        let primary_missing = !saving_disabled && loaded.as_ref().is_ok_and(Option::is_none);
        let load_failed = loaded.is_err()
            || (primary_missing
                && (backup_path.try_exists().unwrap_or(true)
                    || preserved_path.try_exists().unwrap_or(true)));
        let preserved_recovery_path = primary_missing.then(|| preserved_path.clone());
        let saved = loaded.unwrap_or_default();
        let (commands, incoming) = mpsc::sync_channel(1);
        let (events, outgoing) = mpsc::channel();
        let worker_backup = backup_path.clone();
        let worker = std::thread::Builder::new()
            .name("bonsai-chat-recovery".to_owned())
            .spawn(move || {
                while let Ok(command) = incoming.recv() {
                    let event = match command {
                        Command::Save(operation, bytes, slot, quarantine_existing) => {
                            let saved = finish_save_bytes(
                                &path,
                                &worker_backup,
                                &preserved_path,
                                quarantine_existing,
                                &bytes,
                                &mut retry_sleep,
                                &mut lock,
                                &mut save_state,
                            );
                            drop(bytes);
                            drop(slot);
                            match saved {
                                Ok(()) => Event::Saved(operation),
                                Err(error) => Event::Failed(operation, error),
                            }
                        }
                        Command::SaveBg(operation, encode, slot, quarantine_existing) => {
                            let saved = match encode() {
                                Ok(raw) => {
                                    let bytes = crate::scrub::ScrubbingBytes::new(raw);
                                    let result = finish_save_bytes(
                                        &path,
                                        &worker_backup,
                                        &preserved_path,
                                        quarantine_existing,
                                        &bytes,
                                        &mut retry_sleep,
                                        &mut lock,
                                        &mut save_state,
                                    );
                                    drop(bytes);
                                    result
                                }
                                Err(error) => Err(Failure::at("encoding the workspace", &error)),
                            };
                            drop(slot);
                            match saved {
                                Ok(()) => Event::Saved(operation),
                                Err(error) => Event::Failed(operation, error),
                            }
                        }
                        Command::Erase(operation) => {
                            match save_state.disable_and_erase(
                                &mut lock,
                                &path,
                                &worker_backup,
                                &preserved_path,
                            ) {
                                Ok(()) => Event::Erased(operation),
                                Err(error) => Event::Failed(operation, error),
                            }
                        }
                        Command::Fence(complete) => {
                            let _sent = complete.send(());
                            continue;
                        }
                        Command::Shutdown => break,
                    };
                    if events.send(event).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Opened {
            store: Self {
                commands,
                events: outgoing,
                worker: Some(worker),
                operation: Cell::new(0),
                snapshot_occupied: Arc::new(AtomicBool::new(false)),
                backup_path: Some(backup_path),
                preserved_recovery_path,
            },
            saved,
            load_failed,
            saving_disabled,
        })
    }

    pub(crate) fn read_backup(&self) -> io::Result<Option<crate::scrub::ScrubbingBytes>> {
        let Some(path) = self.backup_path.as_deref() else {
            return Ok(None);
        };
        read(path)
    }

    /// The preserved copy can stand in for a missing primary. Its admission
    /// is independent of backup readability and respects saving opt-out.
    pub(crate) fn read_preserved(&self) -> io::Result<Option<crate::scrub::ScrubbingBytes>> {
        let Some(path) = self.preserved_recovery_path.as_deref() else {
            return Ok(None);
        };
        read(path)
    }

    /// Reserve the only plaintext snapshot before encoding. An occupied worker
    /// skips encoding entirely; retain dirty state and retry the latest state.
    #[cfg(test)]
    pub(crate) fn save_with(
        &self,
        encode: impl FnOnce() -> io::Result<Vec<u8>>,
    ) -> io::Result<DispatchStatus> {
        self.save_with_quarantine(false, encode)
    }

    pub(crate) fn save_with_quarantine(
        &self,
        quarantine_existing: bool,
        encode: impl FnOnce() -> io::Result<Vec<u8>>,
    ) -> io::Result<DispatchStatus> {
        let Some(slot) = SnapshotSlot::reserve(&self.snapshot_occupied) else {
            return Ok(DispatchStatus::Busy);
        };
        let bytes = crate::scrub::ScrubbingBytes::new(encode()?);
        if bytes.is_empty() || bytes.len() > MAX_BYTES {
            return Ok(DispatchStatus::Busy);
        }
        let operation = self.operation.get().saturating_add(1);
        match self
            .commands
            .try_send(Command::Save(operation, bytes, slot, quarantine_existing))
        {
            Ok(()) => {
                self.operation.set(operation);
                Ok(DispatchStatus::Queued)
            }
            Err(TrySendError::Full(_)) => Ok(DispatchStatus::Busy),
            Err(TrySendError::Disconnected(_)) => Ok(DispatchStatus::Disconnected),
        }
    }

    /// Reserves the single plaintext snapshot slot, prepares a lightweight `Send`
    /// job synchronously, and runs JSON encoding on the recovery worker thread.
    pub(crate) fn save_with_quarantine_bg<J>(
        &self,
        quarantine_existing: bool,
        prepare: impl FnOnce() -> io::Result<J>,
    ) -> io::Result<DispatchStatus>
    where
        J: FnOnce() -> io::Result<Vec<u8>> + Send + 'static,
    {
        let Some(slot) = SnapshotSlot::reserve(&self.snapshot_occupied) else {
            return Ok(DispatchStatus::Busy);
        };
        let encode = prepare()?;
        let operation = self.operation.get().saturating_add(1);
        match self.commands.try_send(Command::SaveBg(
            operation,
            Box::new(encode),
            slot,
            quarantine_existing,
        )) {
            Ok(()) => {
                self.operation.set(operation);
                Ok(DispatchStatus::Queued)
            }
            Err(TrySendError::Full(_)) => Ok(DispatchStatus::Busy),
            Err(TrySendError::Disconnected(_)) => Ok(DispatchStatus::Disconnected),
        }
    }

    pub(crate) fn erase(&self) -> DispatchStatus {
        let operation = self.operation.get().saturating_add(1);
        match self.commands.try_send(Command::Erase(operation)) {
            Ok(()) => {
                self.operation.set(operation);
                DispatchStatus::Queued
            }
            Err(TrySendError::Full(_)) => DispatchStatus::Busy,
            Err(TrySendError::Disconnected(_)) => DispatchStatus::Disconnected,
        }
    }

    /// Stale acknowledgments cannot clear a newer save/erase intention.
    pub(crate) const fn is_current(&self, event: &Event) -> bool {
        let operation = match event {
            Event::Saved(operation) | Event::Erased(operation) | Event::Failed(operation, _) => {
                *operation
            }
        };
        operation == self.operation.get()
    }

    /// Flushes the last snapshot during window shutdown, preserving ordering
    /// with an erase or save that is already in progress.
    #[cfg(test)]
    pub(crate) fn finish_with(&self, encode: impl FnOnce() -> Option<Vec<u8>>) {
        self.finish_with_quarantine(false, encode);
    }

    pub(crate) fn finish_with_quarantine(
        &self,
        quarantine_existing: bool,
        encode: impl FnOnce() -> Option<Vec<u8>>,
    ) {
        // Shutdown already waits for the worker. Wait before encoding its final
        // state as well, so a slow save never overlaps a second plaintext copy.
        let (complete, finished) = mpsc::sync_channel(0);
        if self.commands.send(Command::Fence(complete)).is_ok() && finished.recv().is_ok() {
            let _saved =
                self.save_with_quarantine(quarantine_existing, || Ok(encode().unwrap_or_default()));
        }
    }

    pub(crate) fn finish_erase(&self) {
        let operation = self.operation.get().saturating_add(1);
        if self.commands.send(Command::Erase(operation)).is_ok() {
            self.operation.set(operation);
        }
    }
}

#[cfg(test)]
pub(crate) struct ControlledRecovery {
    incoming: Receiver<Command>,
    events: mpsc::Sender<Event>,
}

#[cfg(test)]
impl ControlledRecovery {
    pub(crate) fn next_completion(&self) -> io::Result<Event> {
        match self
            .incoming
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?
        {
            Command::Save(operation, _, _slot, _) | Command::SaveBg(operation, _, _slot, _) => {
                Ok(Event::Saved(operation))
            }
            Command::Erase(operation) => Ok(Event::Erased(operation)),
            Command::Fence(_) => Err(io::Error::other("Unexpected recovery fence.")),
            Command::Shutdown => Err(io::Error::other("No recovery operation.")),
        }
    }

    pub(crate) fn complete(&self, event: Event) -> io::Result<()> {
        self.events.send(event).map_err(io::Error::other)
    }
}

#[cfg(test)]
impl Recovery {
    pub(crate) fn controlled() -> (Self, ControlledRecovery) {
        let (commands, incoming) = mpsc::sync_channel(1);
        let (events, outgoing) = mpsc::channel();
        (
            Self {
                commands,
                events: outgoing,
                worker: None,
                operation: Cell::new(0),
                snapshot_occupied: Arc::new(AtomicBool::new(false)),
                backup_path: None,
                preserved_recovery_path: None,
            },
            ControlledRecovery { incoming, events },
        )
    }
}

impl Drop for Recovery {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _sent = self.commands.send(Command::Shutdown);
            let _joined = worker.join();
        }
    }
}

fn open_lock(path: &Path) -> io::Result<File> {
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        // FILE_SHARE_READ | FILE_SHARE_WRITE: contenders can open and test
        // the byte-range lock, but cannot delete/replace its pathname.
        .share_mode(3)
        // FILE_FLAG_OPEN_REPARSE_POINT: examine the leaf actually opened if it
        // was replaced after the caller's path validation.
        .custom_flags(0x0020_0000)
        .open(path)?;
    let metadata = lock.metadata()?;
    if !metadata.is_file() || metadata.file_attributes() & 0x400 != 0 {
        return Err(io::Error::other(
            "Conversation recovery locks must be ordinary files.",
        ));
    }
    lock.try_lock().map_err(io::Error::other)?;
    Ok(lock)
}

// The already locked sentinel retains only the saving preference, never chat
// content. Legacy empty sentinels select automatic saving. Record opt-out before
// deletion so even an interrupted/failed erase cannot restore an unwanted chat;
// clear it only after a new encrypted snapshot has been published successfully.
fn lock_preference(lock: &mut File) -> io::Result<(bool, bool)> {
    match lock.metadata()?.len() {
        0 => Ok((false, false)),
        1 => {
            let mut preference = [0];
            lock.read_exact(&mut preference)?;
            match preference[0] {
                b'0' => Ok((true, false)),
                b'1' => Ok((false, true)),
                _ => Err(io::Error::other("Invalid conversation saving preference.")),
            }
        }
        _ => Err(io::Error::other("Invalid conversation saving preference.")),
    }
}

fn set_saving_disabled(lock: &mut File, disabled: bool) -> io::Result<()> {
    lock.rewind()?;
    lock.write_all(if disabled { b"0" } else { b"1" })?;
    lock.sync_all()
}

fn read(path: &Path) -> io::Result<Option<crate::scrub::ScrubbingBytes>> {
    let Some(file) = crate::bounded_file::open_regular_optional(path)? else {
        return Ok(None);
    };
    let len = file.metadata()?.len();
    envelope::read(file, len).map(Some)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Worker save transaction coordinates rotation paths, retry hook, and lock preference state."
)]
fn finish_save_bytes(
    path: &Path,
    backup_path: &Path,
    preserved_path: &Path,
    quarantine_existing: bool,
    bytes: &[u8],
    retry_sleep: impl FnMut(std::time::Duration),
    lock: &mut File,
    state: &mut SaveState,
) -> Result<(), Failure> {
    // A failed or interrupted opt-out can leave old ciphertext behind. Do
    // not rotate it into a restorable backup when saving resumes.
    if state.erase_pending {
        state.disable_and_erase(lock, path, backup_path, preserved_path)?;
    }
    save_with_rotation_with_sleep(
        path,
        backup_path,
        preserved_path,
        quarantine_existing && !state.quarantine_complete,
        bytes,
        retry_sleep,
    )?;
    // A subsequent save can already have captured a stale quarantine flag.
    // The worker is the authority on when this primary was replaced.
    state.quarantine_complete |= quarantine_existing;
    if !state.enabled_persisted {
        set_saving_disabled(lock, false)
            .map(|()| {
                state.enabled_persisted = true;
            })
            .map_err(|error| Failure::at("remembering the saving preference", &error))?;
    }
    Ok(())
}

fn save_with_rotation_with_sleep(
    path: &Path,
    backup_path: &Path,
    preserved_path: &Path,
    quarantine_existing: bool,
    bytes: &[u8],
    retry_sleep: impl FnMut(std::time::Duration),
) -> Result<(), Failure> {
    save_with_rotation_limits(
        path,
        backup_path,
        preserved_path,
        quarantine_existing,
        bytes,
        u64::try_from(MAX_SEALED).map_err(|error| {
            Failure::at("checking the saved-state limit", &io::Error::other(error))
        })?,
        retry_sleep,
    )
}

fn save_with_rotation_limits(
    path: &Path,
    backup_path: &Path,
    preserved_path: &Path,
    quarantine_existing: bool,
    bytes: &[u8],
    max_sealed: u64,
    mut retry_sleep: impl FnMut(std::time::Duration),
) -> Result<(), Failure> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES {
        return Err(Failure::at(
            "checking the saved-state limit",
            &io::Error::from(io::ErrorKind::FileTooLarge),
        ));
    }
    bonsai_windows_credentials::validate_external_path(path)
        .map_err(|error| Failure::at("checking the storage path", &error))?;
    if quarantine_existing {
        match fs::symlink_metadata(path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(Failure::at(
                    "preserving the previous encrypted snapshot",
                    &error,
                ));
            }
            Ok(metadata) => {
                if !metadata.is_file() || metadata.file_attributes() & 0x400 != 0 {
                    return Err(Failure::at(
                        "preserving the previous encrypted snapshot",
                        &io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Previous encrypted snapshot is not an ordinary file.",
                        ),
                    ));
                }
                if metadata.len() > 0 {
                    if metadata.len() <= max_sealed {
                        copy_snapshot(path, preserved_path, max_sealed, &mut retry_sleep).map_err(
                            |error| {
                                Failure::at("preserving the previous encrypted snapshot", &error)
                            },
                        )?;
                    } else {
                        bonsai_windows_credentials::validate_external_path(preserved_path)
                            .map_err(|error| {
                                Failure::at("preserving the previous encrypted snapshot", &error)
                            })?;
                        let mut attempt = 0_usize;
                        let backoff_ms = [10_u64, 25, 50];
                        loop {
                            match fs::rename(path, preserved_path) {
                                Ok(()) => break,
                                Err(error)
                                    if matches!(error.raw_os_error(), Some(5 | 32 | 33))
                                        && attempt < backoff_ms.len() =>
                                {
                                    retry_sleep(std::time::Duration::from_millis(
                                        backoff_ms[attempt],
                                    ));
                                    attempt += 1;
                                }
                                Err(error) => {
                                    return Err(Failure::at(
                                        "preserving the previous encrypted snapshot",
                                        &error,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        let _rotated = copy_snapshot(path, backup_path, max_sealed, &mut retry_sleep);
    }
    // A unique create-new sibling receives ciphertext only; atomic replacement
    // preserves the prior snapshot on any write/sync/revalidation failure.
    let replaced = crate::window::atomic_file::replace_staged_with_writer(
        path,
        |file| envelope::write(file, bytes),
        retry_sleep,
    );
    replaced.map_err(|failure| {
        use crate::window::atomic_file::Stage;
        let stage = match failure.stage {
            Stage::ValidatePath | Stage::RevalidatePath => "checking the storage path",
            Stage::ValidateTemporary => "checking the temporary storage path",
            Stage::CreateTemporary => "creating the encrypted snapshot",
            Stage::WriteTemporary => "writing the encrypted snapshot",
            Stage::Replace => "replacing the encrypted snapshot",
        };
        Failure::at(stage, &failure.error)
    })
}

fn copy_snapshot(
    source: &Path,
    target: &Path,
    limit: u64,
    retry_sleep: impl FnMut(std::time::Duration),
) -> io::Result<()> {
    let input =
        crate::bounded_file::open_regular_optional(source)?.ok_or(io::ErrorKind::NotFound)?;
    let len = input.metadata()?.len();
    if len == 0 || len > limit {
        return Err(io::ErrorKind::InvalidData.into());
    }
    crate::window::atomic_file::replace_staged_with_writer(
        target,
        |output| {
            if io::copy(&mut input.take(len + 1), output)? != len {
                return Err(io::ErrorKind::InvalidData.into());
            }
            Ok(())
        },
        retry_sleep,
    )
    .map_err(|failure| failure.error)
}

fn erase(path: &Path) -> io::Result<()> {
    bonsai_windows_credentials::validate_external_path(path)?;
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_recovery_reports_replace_failure_and_preserves_previous_snapshot() -> io::Result<()>
    {
        let directory = crate::test_directory("recovery-failure")?;
        let path = directory.join("chat-recovery.dpapi");
        let store = Recovery::open_without_retry_sleep(&directory)?.store;
        store.finish_with(|| Some(b"Last saved private draft".to_vec()));
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        let original = fs::read(&path)?;
        // Model another application's read handle denying replacement. The
        // worker must retain the old snapshot and return a useful, safe error.
        let blocker = OpenOptions::new().read(true).share_mode(1).open(&path)?;
        store.finish_with(|| Some(b"New unsaved private draft".to_vec()));
        let event = store
            .events
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?;
        let Event::Failed(_, failure) = event else {
            return Err(io::Error::other(
                "Expected the blocked replacement to fail.",
            ));
        };
        assert_eq!(failure.stage, "replacing the encrypted snapshot");
        assert!(failure.windows_code.is_some());
        let notice = failure.notice();
        assert!(notice.contains("Windows error"));
        assert!(!notice.contains("private draft") && !notice.contains("Bonsai-recovery"));
        assert_eq!(fs::read(&path)?, original);
        drop(blocker);
        store.finish_with(|| Some(b"New unsaved private draft".to_vec()));
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(
            read(&path)?.as_deref(),
            Some(b"New unsaved private draft".as_slice())
        );
        drop(store);
        fs::remove_file(path)?;
        let _ = erase(&directory.join("chat-recovery.backup.dpapi"));
        let _ = erase(&directory.join("chat-recovery.preserved.dpapi"));
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)
    }

    #[test]
    fn recovery_reserves_snapshot_before_encoding_through_worker_completion() -> io::Result<()> {
        let (store, controlled) = Recovery::controlled();
        let encoded = Cell::new(0);
        let encode = || {
            encoded.set(encoded.get() + 1);
            Ok(b"Latest bounded workspace".to_vec())
        };
        assert_eq!(store.save_with(encode)?, DispatchStatus::Queued);
        assert_eq!(store.save_with(encode)?, DispatchStatus::Busy);
        assert_eq!(encoded.get(), 1);

        // Model a worker that took the command but is still encrypting/writing.
        let active = controlled
            .incoming
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?;
        assert_eq!(store.save_with(encode)?, DispatchStatus::Busy);
        assert_eq!(encoded.get(), 1);
        drop(active);

        assert_eq!(store.save_with(encode)?, DispatchStatus::Queued);
        assert_eq!(encoded.get(), 2);
        let _saved = controlled.next_completion()?;
        assert!(
            store
                .save_with(|| Err(io::Error::other("Synthetic encoding failure.")))
                .is_err()
        );
        assert_eq!(store.save_with(|| Ok(Vec::new()))?, DispatchStatus::Busy);
        assert_eq!(store.save_with(encode)?, DispatchStatus::Queued);
        assert_eq!(encoded.get(), 3);
        let _saved = controlled.next_completion()?;
        drop(controlled);
        assert_eq!(store.save_with(encode)?, DispatchStatus::Disconnected);
        assert_eq!(store.erase(), DispatchStatus::Disconnected);
        assert_eq!(encoded.get(), 4);
        Ok(())
    }

    #[test]
    fn recovery_final_snapshot_waits_for_prior_plaintext_before_encoding() -> io::Result<()> {
        let (store, controlled) = Recovery::controlled();
        assert_eq!(
            store.save_with(|| Ok(b"Prior workspace".to_vec()))?,
            DispatchStatus::Queued
        );
        let active = controlled
            .incoming
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?;
        let encoded = Arc::new(AtomicBool::new(false));
        let observed = Arc::clone(&encoded);
        let occupied = Arc::clone(&store.snapshot_occupied);
        let previous_slot = Arc::clone(&occupied);
        let finalizing = std::thread::spawn(move || {
            store.finish_with(|| {
                // The final encoder has reserved the now-free slot itself.
                assert!(occupied.load(Ordering::Acquire));
                observed.store(true, Ordering::Release);
                Some(b"Final workspace".to_vec())
            });
            store
        });
        let Command::Fence(complete) = controlled
            .incoming
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?
        else {
            return Err(io::Error::other("Expected a final-save fence."));
        };
        assert!(!encoded.load(Ordering::Acquire));
        // The worker finishes its previous command before acknowledging the
        // fence. Only then may shutdown construct its final plaintext snapshot.
        assert!(previous_slot.load(Ordering::Acquire));
        drop(active);
        assert!(!previous_slot.load(Ordering::Acquire));
        complete.send(()).map_err(io::Error::other)?;
        let _store = finalizing
            .join()
            .map_err(|_| io::Error::other("Final-save worker panicked."))?;
        assert!(encoded.load(Ordering::Acquire));
        let Command::Save(_, bytes, _slot, _) = controlled
            .incoming
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?
        else {
            return Err(io::Error::other("Expected the final workspace."));
        };
        assert_eq!(&*bytes, b"Final workspace");
        Ok(())
    }

    #[test]
    fn recovery_lock_prevents_path_replacement_until_owner_exits() -> io::Result<()> {
        let directory = crate::test_directory("recovery-lock")?;
        let path = directory.join("chat-recovery.lock");
        let renamed = directory.join("renamed.lock");
        let opened = Recovery::open(&directory)?;
        assert!(Recovery::open(&directory).is_err());
        assert!(fs::remove_file(&path).is_err());
        assert!(fs::rename(&path, &renamed).is_err());
        assert!(path.exists());
        drop(opened);
        let reopened = Recovery::open(&directory)?;
        drop(reopened);
        fs::rename(&path, &renamed)?;
        fs::remove_file(renamed)?;
        fs::remove_dir(directory)?;
        Ok(())
    }

    #[test]
    fn recovery_lock_rejects_a_leaf_redirect_at_open() -> io::Result<()> {
        let directory = crate::test_directory("recovery-redirect")?;
        let target = directory.join("ordinary.lock");
        let alias = directory.join("redirect.lock");
        fs::write(&target, b"Retain this unrelated file.")?;
        std::os::windows::fs::symlink_file(&target, &alias)?;
        // Call the open boundary directly to model a redirect installed after
        // Recovery::open validated the pathname, without a timing-dependent race.
        assert!(open_lock(&alias).is_err());
        assert_eq!(fs::read(&target)?, b"Retain this unrelated file.");
        drop(open_lock(&target)?);
        fs::remove_file(alias)?;
        fs::remove_file(target)?;
        fs::remove_dir(directory)?;
        Ok(())
    }

    #[test]
    fn encrypted_recovery_replaces_atomically_locks_and_erases() -> io::Result<()> {
        let directory = crate::test_directory("recovery")?;
        let path = directory.join("chat-recovery.dpapi");
        let opened = Recovery::open(&directory)?;
        assert!(opened.saved.is_none());
        assert!(!opened.load_failed);
        let store = opened.store;
        assert!(Recovery::open(&directory).is_err());
        let text = "A saved draft 🌱".as_bytes().to_vec();
        assert_eq!(
            store.save_with(|| Ok(text.clone()))?,
            DispatchStatus::Queued
        );
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(read(&path)?.as_deref(), Some(text.as_slice()));
        let replacement = b"Revised draft".to_vec();
        store.finish_with(|| Some(replacement.clone()));
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(read(&path)?.as_deref(), Some(replacement.as_slice()));
        assert_eq!(store.erase(), DispatchStatus::Queued);
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Erased(_))
        ));
        assert!(!path.exists());
        drop(store);
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)?;
        Ok(())
    }

    #[test]
    fn encrypted_recovery_finishes_erase_after_queued_saves() -> io::Result<()> {
        let directory = crate::test_directory("recovery-order")?;
        let opened = Recovery::open(&directory)?;
        let store = opened.store;
        store.finish_with(|| Some(b"First saved draft".to_vec()));
        store.finish_erase();
        store.finish_with(|| Some(b"Newer queued saved draft".to_vec()));
        store.finish_erase();
        drop(store);
        assert!(!directory.join("chat-recovery.dpapi").exists());
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)?;
        Ok(())
    }

    #[test]
    fn recovery_save_with_oversize_and_erase_full_channel_return_busy() -> io::Result<()> {
        let (store, controlled) = Recovery::controlled();
        // Oversized payload > MAX_BYTES returns Busy without disconnecting.
        assert_eq!(
            store.save_with(|| Ok(vec![b'x'; MAX_BYTES + 1]))?,
            DispatchStatus::Busy
        );
        // Empty payload also returns Busy without disconnecting.
        assert_eq!(store.save_with(|| Ok(Vec::new()))?, DispatchStatus::Busy);

        // Fill the capacity-1 command channel, then erase() returns Busy (not Disconnected).
        assert_eq!(store.erase(), DispatchStatus::Queued);
        assert_eq!(store.erase(), DispatchStatus::Busy);

        // Draining the queued command unblocks again; dropping receiver yields Disconnected.
        let _cmd = controlled.incoming.try_recv().map_err(io::Error::other)?;
        drop(controlled);
        assert_eq!(store.erase(), DispatchStatus::Disconnected);
        Ok(())
    }

    #[test]
    fn encrypted_recovery_rotates_backup_and_erases_all_copies() -> io::Result<()> {
        let directory = crate::test_directory("recovery-backup")?;
        let path = directory.join("chat-recovery.dpapi");
        let backup = directory.join("chat-recovery.backup.dpapi");
        let opened = Recovery::open(&directory)?;
        let store = opened.store;

        store.finish_with(|| Some(b"First snapshot".to_vec()));
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert!(path.exists());
        assert!(!backup.exists());

        store.finish_with(|| Some(b"Second snapshot".to_vec()));
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(read(&path)?.as_deref(), Some(b"Second snapshot".as_slice()));
        assert_eq!(
            store.read_backup()?.as_deref(),
            Some(b"First snapshot".as_slice())
        );

        assert_eq!(store.erase(), DispatchStatus::Queued);
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Erased(_))
        ));
        assert!(!path.exists());
        assert!(!backup.exists());
        drop(store);
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)
    }

    #[test]
    fn encrypted_recovery_finishes_blocked_opt_out_before_resuming_saves() -> io::Result<()> {
        let directory = crate::test_directory("recovery-blocked-opt-out")?;
        let path = directory.join("chat-recovery.dpapi");
        let backup = directory.join("chat-recovery.backup.dpapi");
        let preserved = directory.join("chat-recovery.preserved.dpapi");
        let old = bonsai_windows_credentials::protect_private_data(b"Old draft")?;
        for copy in [&path, &backup, &preserved] {
            fs::write(copy, &old)?;
        }
        let store = Recovery::open_without_retry_sleep(&directory)?.store;
        let blocker = OpenOptions::new().read(true).share_mode(1).open(&backup)?;
        let wait = std::time::Duration::from_secs(5);
        store.finish_erase();
        assert!(matches!(
            store.events.recv_timeout(wait),
            Ok(Event::Failed(..))
        ));
        assert!(!path.try_exists()? && !preserved.try_exists()?);
        assert_eq!(fs::read(&backup)?, old);

        // A quick re-enable cannot silently leave the old backup eligible.
        store.finish_with(|| Some(b"New draft".to_vec()));
        assert!(matches!(
            store.events.recv_timeout(wait),
            Ok(Event::Failed(_, failure)) if failure.stage == "removing the saved workspace"
        ));
        assert!(!path.try_exists()?);
        drop(store);
        drop(blocker);

        // On restart the opt-out marker must still protect every old copy,
        // even if the user re-enables saving before the first erase command.
        fs::write(&path, &old)?;
        let reopened = Recovery::open_without_retry_sleep(&directory)?;
        assert!(reopened.saving_disabled && reopened.saved.is_none());
        reopened
            .store
            .finish_with(|| Some(b"Latest draft".to_vec()));
        assert!(matches!(
            reopened.store.events.recv_timeout(wait),
            Ok(Event::Saved(_))
        ));
        drop(reopened);
        assert!(!backup.try_exists()? && !preserved.try_exists()?);
        let saved = Recovery::open_without_retry_sleep(&directory)?;
        assert!(!saved.saving_disabled);
        assert_eq!(saved.saved.as_deref(), Some(b"Latest draft".as_slice()));
        drop(saved);
        fs::remove_file(path)?;
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)
    }

    #[test]
    fn encrypted_recovery_quarantines_unreadable_primary_before_overwrite() -> io::Result<()> {
        let directory = crate::test_directory("recovery-quarantine")?;
        let path = directory.join("chat-recovery.dpapi");
        let backup = directory.join("chat-recovery.backup.dpapi");
        let preserved = directory.join("chat-recovery.preserved.dpapi");

        let valid_backup = bonsai_windows_credentials::protect_private_data(b"Healthy backup")?;
        fs::write(&backup, &valid_backup)?;
        fs::write(&path, b"corrupt-primary-bytes")?;

        let opened = Recovery::open(&directory)?;
        assert!(opened.load_failed);
        assert_eq!(
            opened.store.read_backup()?.as_deref(),
            Some(b"Healthy backup".as_slice())
        );

        opened
            .store
            .finish_with_quarantine(true, || Some(b"Replacement snapshot".to_vec()));
        assert!(matches!(
            opened
                .store
                .events
                .recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(fs::read(&preserved)?, b"corrupt-primary-bytes");
        assert_eq!(fs::read(&backup)?, valid_backup);
        assert_eq!(
            read(&path)?.as_deref(),
            Some(b"Replacement snapshot".as_slice())
        );

        // A second queued save can carry the same flag before the UI handles
        // the previous acknowledgment. Recovery must retain the unreadable bytes.
        opened
            .store
            .finish_with_quarantine(true, || Some(b"Next snapshot".to_vec()));
        assert!(matches!(
            opened
                .store
                .events
                .recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(fs::read(&preserved)?, b"corrupt-primary-bytes");
        assert_eq!(read(&path)?.as_deref(), Some(b"Next snapshot".as_slice()));

        assert_eq!(opened.store.erase(), DispatchStatus::Queued);
        assert!(matches!(
            opened
                .store
                .events
                .recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Erased(_))
        ));
        assert!(!preserved.exists());
        drop(opened.store);
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)
    }

    #[test]
    fn quarantine_failure_preserves_damaged_primary_snapshot() -> io::Result<()> {
        let directory = crate::test_directory("recovery-quarantine-fail")?;
        let path = directory.join("chat-recovery.dpapi");
        let backup = directory.join("chat-recovery.backup.dpapi");
        let preserved = directory.join("chat-recovery.preserved.dpapi");
        fs::write(&path, b"corrupt-primary-bytes")?;
        // Block preserved_path with a directory so atomic replace cannot overwrite it.
        fs::create_dir(&preserved)?;

        let result = save_with_rotation_with_sleep(
            &path,
            &backup,
            &preserved,
            true,
            b"Replacement snapshot",
            |_| {},
        );
        assert!(result.is_err());
        assert_eq!(fs::read(&path)?, b"corrupt-primary-bytes");
        fs::remove_dir(&preserved)?;
        fs::remove_file(&path)?;
        fs::remove_dir(directory)
    }

    #[test]
    fn oversized_primary_quarantine_renames_and_fails_closed() -> io::Result<()> {
        let directory = crate::test_directory("recovery-oversized")?;
        let path = directory.join("chat-recovery.dpapi");
        let backup = directory.join("chat-recovery.backup.dpapi");
        let preserved = directory.join("chat-recovery.preserved.dpapi");
        let oversized = vec![0x5A_u8; 64];

        // Case A: Blocked preserved_path fails closed and leaves oversized primary intact.
        fs::write(&path, &oversized)?;
        fs::create_dir(&preserved)?;
        let fail_res = save_with_rotation_limits(
            &path,
            &backup,
            &preserved,
            true,
            b"Replacement snapshot",
            32,
            |_| {},
        );
        assert!(fail_res.is_err());
        assert_eq!(fs::read(&path)?, oversized);
        fs::remove_dir(&preserved)?;

        // Case B: Unblocked preserved_path receives exact oversized bytes via rename, and path gets new sealed bytes.
        save_with_rotation_limits(
            &path,
            &backup,
            &preserved,
            true,
            b"Replacement snapshot",
            32,
            |_| {},
        )
        .map_err(|failure| io::Error::other(failure.notice()))?;
        assert_eq!(fs::read(&preserved)?, oversized);
        let decrypted = bonsai_windows_credentials::unprotect_private_data(&fs::read(&path)?)?;
        assert_eq!(decrypted, b"Replacement snapshot");

        fs::remove_file(&preserved)?;
        fs::remove_file(&path)?;
        fs::remove_dir(directory)
    }

    #[test]
    fn background_encode_saves_scrubs_and_reports_errors_and_oversize() -> io::Result<()> {
        let directory = crate::test_directory("recovery-bg")?;
        let path = directory.join("chat-recovery.dpapi");
        let store = Recovery::open_without_retry_sleep(&directory)?.store;

        // 1. Valid background encode saves and frees SnapshotSlot.
        assert_eq!(
            store.save_with_quarantine_bg(false, || Ok(|| Ok(b"Bg encoded snapshot".to_vec())))?,
            DispatchStatus::Queued
        );
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(
            read(&path)?.as_deref(),
            Some(b"Bg encoded snapshot".as_slice())
        );

        // 2. Worker-thread encoding failure emits Event::Failed and frees SnapshotSlot.
        assert_eq!(
            store.save_with_quarantine_bg(false, || {
                Ok(|| Err(io::Error::other("Worker encode failed")))
            })?,
            DispatchStatus::Queued
        );
        let event = store
            .events
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?;
        assert!(matches!(
            event,
            Event::Failed(_, failure) if failure.stage == "encoding the workspace"
        ));

        // 3. Oversized and empty worker outputs emit Event::Failed and free SnapshotSlot.
        assert_eq!(
            store.save_with_quarantine_bg(false, || Ok(|| Ok(vec![b'x'; MAX_BYTES + 1])))?,
            DispatchStatus::Queued
        );
        let oversize = store
            .events
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?;
        assert!(matches!(
            oversize,
            Event::Failed(_, failure) if failure.stage == "checking the saved-state limit"
        ));

        assert_eq!(
            store.save_with_quarantine_bg(false, || Ok(|| Ok(Vec::new())))?,
            DispatchStatus::Queued
        );
        let empty = store
            .events
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(io::Error::other)?;
        assert!(matches!(
            empty,
            Event::Failed(_, failure) if failure.stage == "checking the saved-state limit"
        ));

        // 4. Subsequent save succeeds after failures freed the slot.
        assert_eq!(
            store.save_with_quarantine_bg(false, || Ok(|| Ok(b"Recovered bg".to_vec())))?,
            DispatchStatus::Queued
        );
        assert!(matches!(
            store.events.recv_timeout(std::time::Duration::from_secs(5)),
            Ok(Event::Saved(_))
        ));
        assert_eq!(read(&path)?.as_deref(), Some(b"Recovered bg".as_slice()));

        drop(store);
        let _ = erase(&path);
        let _ = erase(&directory.join("chat-recovery.backup.dpapi"));
        let _ = erase(&directory.join("chat-recovery.preserved.dpapi"));
        fs::remove_file(directory.join("chat-recovery.lock"))?;
        fs::remove_dir(directory)
    }
}
