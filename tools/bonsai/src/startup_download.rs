//! Verified, resumable artifact provisioning for native startup.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Sibling startup modules share an explicit crate-local implementation API."
)]

use std::{
    cell::Cell,
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Seek as _, SeekFrom},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_artifacts::{is_redirect, validate_external_path};

use crate::https_transfer::{FailureKind, TransportResult};

thread_local! {
    static REPAIR_DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
}

struct RepairDeadline(Option<Instant>);

impl Drop for RepairDeadline {
    fn drop(&mut self) {
        REPAIR_DEADLINE.with(|deadline| deadline.set(self.0));
    }
}

fn repair_checkpoint() -> crate::Result<()> {
    crate::startup_cancel::checkpoint()?;
    REPAIR_DEADLINE.with(|deadline| {
        if deadline.get().is_some_and(|until| Instant::now() >= until) {
            Err("Pinned download repair exceeded its aggregate allowance. Retry resumes downloads or reuses verified files.".into())
        } else {
            Ok(())
        }
    })
}

fn with_repair_deadline<T>(
    timeout: Duration,
    operation: impl FnOnce(Instant) -> crate::Result<T>,
) -> crate::Result<T> {
    let requested = Instant::now()
        .checked_add(timeout)
        .ok_or("Invalid aggregate repair allowance.")?;
    let previous = REPAIR_DEADLINE.with(Cell::get);
    let until = previous.map_or(requested, |outer| outer.min(requested));
    let _restore = RepairDeadline(previous);
    REPAIR_DEADLINE.with(|deadline| deadline.set(Some(until)));
    repair_checkpoint()?;
    let result = operation(until);
    repair_checkpoint()?;
    result
}

fn repair_remaining(until: Instant) -> crate::Result<Duration> {
    repair_checkpoint()?;
    until
        .checked_duration_since(Instant::now())
        .filter(|duration| !duration.is_zero())
        .ok_or_else(|| "Pinned download repair exceeded its aggregate allowance.".into())
}

fn validate_artifact_pin(bytes: u64, sha256: &str) -> crate::Result<()> {
    if bytes == 0
        || bytes > i64::MAX.unsigned_abs()
        || sha256.len() != 64
        || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err("A positive locked length and SHA-256 are required.".into());
    }
    Ok(())
}

fn digest_matches(file: &mut File, bytes: u64, sha256: &str) -> crate::Result<bool> {
    repair_checkpoint()?;
    validate_artifact_pin(bytes, sha256)?;
    if file.metadata().map_err(|error| error.to_string())?.len() != bytes {
        return Err("Artifact byte length differs from its lock.".into());
    }
    #[cfg(windows)]
    if let Some(digest) = bonsai_windows_credentials::try_hash_locked_file_mapped(
        file,
        bytes,
        &mut repair_checkpoint,
        |error| error.to_string(),
    )? {
        return Ok(const_hex::encode(digest).eq_ignore_ascii_case(sha256));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| error.to_string())?;
    let (_, hash) =
        crate::identity::hash_reader_checked(file, Some(bytes), None, &mut repair_checkpoint)?;
    Ok(hash.eq_ignore_ascii_case(sha256))
}

fn verify_open_artifact(file: &mut File, bytes: u64, sha256: &str) -> crate::Result<()> {
    crate::startup_cancel::checkpoint()?;
    if !digest_matches(file, bytes, sha256)? {
        return Err("Artifact SHA-256 differs from its lock; invalid bytes are retained.".into());
    }
    Ok(())
}

fn open_locked_artifact(path: &Path) -> crate::Result<File> {
    bonsai_artifacts::open_locked_file_sequential(path).map_err(|error| error.to_string())
}

/// Verifies a complete pinned artifact without downloading or modifying it.
pub(crate) fn verify(path: &Path, bytes: u64, sha256: &str) -> crate::Result<()> {
    verify_checked(path, bytes, sha256, |_| Ok(()))
}

/// Runs a content check against the same locked handle used to verify the digest.
pub(crate) fn verify_checked(
    path: &Path,
    bytes: u64,
    sha256: &str,
    validate: impl FnOnce(&mut File) -> crate::Result<()>,
) -> crate::Result<()> {
    let mut file = open_locked_artifact(path)?;
    verify_open_artifact(&mut file, bytes, sha256)?;
    validate(&mut file)
}

/// Checks only cached length; native speech verifies the complete hash on use.
pub(crate) fn verify_length(path: &Path, bytes: u64) -> crate::Result<()> {
    if open_locked_artifact(path)?
        .metadata()
        .map_err(|error| error.to_string())?
        .len()
        != bytes
    {
        return Err("Artifact byte length differs from its lock.".into());
    }
    Ok(())
}

fn validate_download_uri(uri: &str) -> crate::Result<()> {
    crate::https_transfer::validate_uri(uri)
}

pub(crate) const DEFAULT_DOWNLOAD_ALLOWANCE: Duration = Duration::from_secs(7_200);

/// Downloads a pinned artifact, resuming partial bytes and publishing exclusively.
pub(crate) fn receive(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
) -> crate::Result<()> {
    receive_with_timeout(
        uri,
        path,
        bytes,
        sha256,
        working,
        DEFAULT_DOWNLOAD_ALLOWANCE,
    )
}

/// Observable repair phases, emitted only when that work is about to start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RepairActivity {
    /// Checking the selected existing file, before considering any partial.
    VerifyingExisting,
    /// Fetching missing bytes; the offset distinguishes resume from a fresh fetch.
    Downloading { offset: u64 },
    /// Checking the completed partial, with no network transfer in progress.
    VerifyingDownloaded,
    /// Publishing the verified replacement into its final location.
    Publishing,
}

/// Prepares a pinned artifact with explicit transfer and local-work observations.
pub(crate) fn receive_repair_observed(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    observe: &mut (impl FnMut(RepairActivity) -> crate::Result<()> + ?Sized),
) -> crate::Result<()> {
    receive_repair_observed_with_timeout(
        uri,
        path,
        bytes,
        sha256,
        working,
        DEFAULT_DOWNLOAD_ALLOWANCE,
        observe,
        |_, _| {},
        |_| Ok(()),
    )
}

/// Shares one absolute allowance across cached verification, resume and fresh restart.
#[cfg(test)]
pub(crate) fn receive_repair_with_timeout(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    timeout: Duration,
) -> crate::Result<()> {
    with_repair_deadline(timeout, |until| {
        receive_repair_with(
            uri,
            path,
            bytes,
            sha256,
            working,
            |uri, partial, offset, bytes, working| {
                transfer_repair_until(uri, partial, offset, bytes, working, until)
            },
        )
    })
}

/// Shares one absolute allowance across verification, resume, progress reporting and publication.
#[expect(
    clippy::too_many_arguments,
    reason = "The repair deadline covers the pin, transfer progress and locked content validation."
)]
pub(crate) fn receive_repair_observed_with_timeout(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    timeout: Duration,
    observe: &mut (impl FnMut(RepairActivity) -> crate::Result<()> + ?Sized),
    mut on_progress: impl FnMut(u64, u64) + Send,
    validate: impl FnMut(&mut File) -> crate::Result<()>,
) -> crate::Result<()> {
    with_repair_deadline(timeout, |until| {
        receive_repair_observed_with(
            uri,
            path,
            bytes,
            sha256,
            working,
            |uri, partial, offset, bytes, _working| {
                transfer_repair_until_with_progress(
                    uri,
                    partial,
                    offset,
                    bytes,
                    until,
                    &mut on_progress,
                )
            },
            observe,
            validate,
        )
    })
}

const MAX_TRANSIENT_DOWNLOAD_RETRIES: usize = 6;
const MAX_CONSECUTIVE_STALLED_RETRIES: usize = 3;

fn is_transient_download_error(kind: FailureKind) -> bool {
    matches!(
        kind,
        FailureKind::Offline
            | FailureKind::Interrupted
            | FailureKind::Truncated
            | FailureKind::Status(408 | 429 | 500 | 502 | 503 | 504)
    )
}

fn wait_retry_backoff(delay: Duration, until: Instant) -> crate::Result<()> {
    let wake = Instant::now()
        .checked_add(delay)
        .ok_or("Invalid download retry delay.")?;
    loop {
        let remaining = repair_remaining(until)?;
        let Some(wait) = wake.checked_duration_since(Instant::now()) else {
            return Ok(());
        };
        if wait.is_zero() {
            return Ok(());
        }
        std::thread::sleep(wait.min(remaining).min(Duration::from_millis(50)));
    }
}

fn retry_delay(stalled_attempts: usize) -> Duration {
    match stalled_attempts {
        0 | 1 => Duration::from_secs(2),
        2 => Duration::from_secs(4),
        _ => Duration::from_secs(8),
    }
}

fn transfer_with_retries(
    file: &mut File,
    offset: u64,
    bytes: u64,
    until: Instant,
    backoff: impl Fn(usize) -> Duration,
    mut attempt: impl FnMut(&mut File, u64) -> TransportResult<()>,
) -> crate::Result<()> {
    let mut current_offset = offset;
    let mut total_retries = 0_usize;
    let mut consecutive_stalls = 0_usize;
    loop {
        repair_remaining(until)?;
        if file.metadata().map_err(|error| error.to_string())?.len() != current_offset {
            return Err(
                "Partial download length changed before transfer; bytes are retained.".into(),
            );
        }
        match attempt(file, current_offset) {
            Ok(()) => return Ok(()),
            Err(error) => {
                repair_remaining(until)?;
                if !is_transient_download_error(error.kind) {
                    return Err(error.into());
                }
                let next_offset = file.metadata().map_err(|err| err.to_string())?.len();
                if next_offset >= bytes {
                    return Err(error.into());
                }
                if next_offset > current_offset {
                    consecutive_stalls = 0;
                } else {
                    consecutive_stalls += 1;
                }
                current_offset = next_offset;
                total_retries += 1;
                if total_retries > MAX_TRANSIENT_DOWNLOAD_RETRIES
                    || consecutive_stalls > MAX_CONSECUTIVE_STALLED_RETRIES
                {
                    return Err(error.into());
                }
                wait_retry_backoff(backoff(consecutive_stalls), until)?;
            }
        }
    }
}

fn transfer_repair_until(
    uri: &str,
    partial: &Path,
    offset: u64,
    bytes: u64,
    _working: &Path,
    until: Instant,
) -> crate::Result<()> {
    transfer_repair_until_with_progress(uri, partial, offset, bytes, until, |_, _| {})
}

fn transfer_repair_until_with_progress(
    uri: &str,
    partial: &Path,
    offset: u64,
    bytes: u64,
    until: Instant,
    mut on_progress: impl FnMut(u64, u64) + Send,
) -> crate::Result<()> {
    let until =
        REPAIR_DEADLINE.with(|deadline| deadline.get().map_or(until, |outer| outer.min(until)));
    repair_remaining(until)?;
    let _parents = repair_parents(partial)?;
    let mut file = repair_file_with_creation(partial, offset == 0)?;
    let result = transfer_with_retries(
        &mut file,
        offset,
        bytes,
        until,
        retry_delay,
        |file, offset| {
            let mut checkpoint = || repair_remaining(until).map(|_| ());
            crate::https_transfer::download(
                uri,
                file,
                offset,
                bytes,
                until,
                &mut checkpoint,
                || require_download_disk(partial, bytes, 0).map_err(Into::into),
                &mut on_progress,
            )
        },
    );
    repair_remaining(until)?;
    result.map_err(|error| {
        format!(
            "Pinned download failed: {error}; partial bytes retained at {}",
            partial.display()
        )
    })
}

enum CachedArtifact {
    Missing,
    Verified(File),
    Invalid(File),
}

fn cached_artifact(path: &Path, bytes: u64, sha256: &str) -> crate::Result<CachedArtifact> {
    repair_checkpoint()?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => {}
        Ok(_) => return Err("The model download location is not an ordinary file.".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(CachedArtifact::Missing);
        }
        Err(error) => return Err(format!("Cannot inspect the model download: {error}")),
    }
    let mut file = open_locked_artifact(path).map_err(|error| {
        format!(
            "Cannot read the downloaded file at {}. Close other apps using it and check this folder's permissions: {error}",
            path.display()
        )
    })?;
    if file.metadata().map_err(|error| error.to_string())?.len() == bytes
        && digest_matches(&mut file, bytes, sha256)?
    {
        Ok(CachedArtifact::Verified(file))
    } else {
        // Only a successful read with a length/hash mismatch permits repair.
        // Access, cancellation and hashing I/O errors have already propagated.
        Ok(CachedArtifact::Invalid(file))
    }
}

pub(super) fn cached_file_matches(path: &Path, bytes: u64, sha256: &str) -> crate::Result<bool> {
    Ok(matches!(
        cached_artifact(path, bytes, sha256)?,
        CachedArtifact::Verified(_)
    ))
}

/// Recover a named generator stage under its destination's lock and held
/// parent guards. Only an independently verified complete file may replace
/// the destination. Release the space of an incomplete ordinary stage.
pub(super) fn recover_generated_stage(
    stage: &Path,
    destination: &Path,
    bytes: u64,
    sha256: &str,
) -> crate::Result<bool> {
    repair_checkpoint()?;
    validate_external_path(stage).map_err(|error| error.to_string())?;
    match fs::symlink_metadata(stage) {
        Ok(meta) if meta.is_file() && !is_redirect(&meta) => {}
        Ok(_) => return Err("Generated model stage must be an ordinary file.".into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.to_string()),
    }
    let mut file = repair_file(stage)?;
    if file.metadata().map_err(|error| error.to_string())?.len() == bytes
        && digest_matches(&mut file, bytes, sha256)?
    {
        file.sync_all().map_err(|error| error.to_string())?;
        publish_repair(&file, stage, destination)?;
        return Ok(true);
    }
    drop(file);
    remove_owned_partial(stage)?;
    Ok(false)
}

pub(super) fn repair_parents(path: &Path) -> crate::Result<BTreeMap<PathBuf, File>> {
    #[cfg(windows)]
    {
        let mut guards = BTreeMap::new();
        crate::bounded_input::hold_directory_chain(path, &mut guards, false, 3)
            .map_err(|error| format!("Cannot protect the download folder: {error}"))?;
        Ok(guards)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Ok(BTreeMap::new())
    }
}

fn prepare_receive(
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    create_error: Option<&str>,
    hold_parents: bool,
) -> crate::Result<(BTreeMap<PathBuf, File>, File, PathBuf)> {
    repair_checkpoint()?;
    validate_artifact_pin(bytes, sha256)?;
    validate_external_path(path).map_err(|error| error.to_string())?;
    validate_external_path(working).map_err(|error| error.to_string())?;
    fs::create_dir_all(path.parent().ok_or("Artifact has no parent directory.")?).map_err(
        |error| match create_error {
            Some(prefix) => format!("{prefix}: {error}"),
            None => error.to_string(),
        },
    )?;
    fs::create_dir_all(working).map_err(|error| error.to_string())?;
    let parents = if hold_parents {
        validate_external_path(path).map_err(|error| error.to_string())?;
        repair_parents(path)?
    } else {
        BTreeMap::new()
    };
    path.file_name().ok_or("Artifact has no filename.")?;
    let lock = path.with_added_extension("download.lock");
    let guard = crate::startup_cache::lock_file(&lock)?;
    let partial = path.with_added_extension("partial");
    Ok((parents, guard, partial))
}

fn repair_file(path: &Path) -> crate::Result<File> {
    repair_file_with_creation(path, false)
}

fn repair_file_with_creation(path: &Path, create: bool) -> crate::Result<File> {
    repair_checkpoint()?;
    validate_external_path(path).map_err(|error| error.to_string())?;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(create);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        // Retain read/write/delete authority and exclusive ownership from the
        // final hash through handle-based publication, without reopening a name.
        options
            .access_mode(0xc001_0000)
            .share_mode(0)
            .custom_flags(0x0820_0000);
    }
    let file = options
        .open(path)
        .map_err(|error| format!("Cannot open the partial download for verification: {error}"))?;
    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_file() || is_redirect(&metadata) {
        return Err("The partial download is not an ordinary file.".into());
    }
    Ok(file)
}

fn partial_offset(path: &Path, bytes: u64, policy: PartialPolicy) -> crate::Result<u64> {
    repair_checkpoint()?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => {
            if policy == PartialPolicy::Immutable {
                return if metadata.len() > bytes {
                    Err("Partial artifact exceeds its locked length; bytes are retained.".into())
                } else {
                    Ok(metadata.len())
                };
            }
            let file = repair_file(path)?;
            let length = file.metadata().map_err(|error| error.to_string())?.len();
            if length > bytes {
                // A larger file cannot match the selected pin. Restart this
                // one owned partial instead of accumulating quarantine copies.
                repair_checkpoint()?;
                file.set_len(0).map_err(|error| error.to_string())?;
                Ok(0)
            } else {
                Ok(length)
            }
        }
        Ok(_) => Err(match policy {
            PartialPolicy::Immutable => "Partial artifact is not an ordinary file.",
            PartialPolicy::Repair => "The partial download is not an ordinary file.",
        }
        .into()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error.to_string()),
    }
}

fn download_disk_required(bytes: u64, offset: u64) -> crate::Result<u64> {
    bytes
        .checked_sub(offset)
        .and_then(|remaining| remaining.checked_add(16 * 1024 * 1024))
        .ok_or_else(|| "Invalid partial download or disk-space requirement.".into())
}

pub(super) fn require_download_disk(partial: &Path, bytes: u64, offset: u64) -> crate::Result<()> {
    let required = download_disk_required(bytes, offset)?;
    #[cfg(windows)]
    {
        let parent = partial
            .parent()
            .ok_or("Download has no parent directory.")?;
        let available = bonsai_windows_process::available_disk_bytes(parent)
            .map_err(|error| format!("Cannot check free space in the download folder: {error}"))?;
        if available < required {
            return Err(format!(
                "Not enough free disk space to finish setup. Free at least {} more bytes on the drive containing {} and select Retry setup. Existing model and partial download bytes were kept.",
                required - available,
                parent.display()
            ));
        }
    }
    #[cfg(not(windows))]
    let _ = (partial, required);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartialPolicy {
    Immutable,
    Repair,
}

fn verified_partial(
    partial: &Path,
    bytes: u64,
    sha256: &str,
    policy: PartialPolicy,
    mut transfer: impl FnMut(u64) -> crate::Result<()>,
    observe: &mut (impl FnMut(RepairActivity) -> crate::Result<()> + ?Sized),
) -> crate::Result<(File, Option<PathBuf>)> {
    validate_external_path(partial).map_err(|error| error.to_string())?;
    let mut offset = partial_offset(partial, bytes, policy)?;
    let mut can_restart = policy == PartialPolicy::Immutable || offset > 0;
    let mut quarantined: Option<PathBuf> = None;
    loop {
        repair_checkpoint()?;
        if offset < bytes {
            // Both publication paths reuse the completed partial's storage.
            require_download_disk(partial, bytes, offset)?;
            observe(RepairActivity::Downloading { offset })?;
            transfer(offset)?;
        }
        observe(RepairActivity::VerifyingDownloaded)?;
        let mut completed = match policy {
            PartialPolicy::Repair => repair_file(partial)?,
            PartialPolicy::Immutable => open_locked_artifact(partial)?,
        };
        let can_hash = policy == PartialPolicy::Immutable
            || completed
                .metadata()
                .map_err(|error| error.to_string())?
                .len()
                == bytes;
        if can_hash && digest_matches(&mut completed, bytes, sha256)? {
            return Ok((completed, quarantined));
        }
        if let Some(quarantine) = &quarantined {
            return Err(format!(
                "Fresh artifact SHA-256 differs from its lock; invalid bytes retained at {} and {}.",
                partial.display(),
                quarantine.display()
            ));
        }
        if !can_restart {
            return Err(format!(
                "The downloaded file failed verification. Your existing file was kept. Check the connection and select Retry setup; downloaded bytes remain at {}.",
                partial.display()
            ));
        }
        // A resumed prefix can be corrupt. Only one fresh attempt is allowed.
        repair_checkpoint()?;
        match policy {
            PartialPolicy::Repair => completed.set_len(0).map_err(|error| error.to_string())?,
            PartialPolicy::Immutable => {
                quarantined = Some(quarantine_partial(partial, completed)?);
            }
        }
        offset = 0;
        can_restart = false;
    }
}

fn quarantine_partial(partial: &Path, completed: File) -> crate::Result<PathBuf> {
    let quarantine = partial.with_file_name(format!(
        ".bonsai-invalid-download-{}",
        crate::startup_process::unique()
    ));
    validate_external_path(partial).map_err(|error| error.to_string())?;
    validate_external_path(&quarantine).map_err(|error| error.to_string())?;
    // Link exclusively while the checked read handle still denies writes.
    // A crash before unlinking only leaves another safe evidence alias.
    repair_checkpoint()?;
    fs::hard_link(partial, &quarantine)
        .map_err(|error| format!("Cannot preserve invalid download bytes: {error}"))?;
    drop(completed);
    fs::remove_file(partial).map_err(|error| {
        format!(
            "Cannot restart partial download; invalid bytes retained at {}: {error}",
            quarantine.display()
        )
    })?;
    Ok(quarantine)
}

pub(super) fn publish_repair(file: &File, partial: &Path, path: &Path) -> crate::Result<()> {
    repair_checkpoint()?;
    validate_external_path(path).map_err(|error| error.to_string())?;
    #[cfg(windows)]
    let result = bonsai_windows_process::replace_open_file(file, path);
    #[cfg(not(windows))]
    let result = {
        // Production setup is Windows-only; keep tiny offline fixtures usable
        // on other hosts without adding an unsupported native launch path.
        let _ = file;
        fs::rename(partial, path)
    };
    #[cfg(windows)]
    let _ = partial;
    result.map_err(|error| {
        format!(
            "The replacement passed verification but could not be saved. Close other apps using the model, check free disk space and folder permissions, then select Retry setup. The existing file and completed download were kept: {error}"
        )
    })
}

// Call under the destination lock once the named regular file is obsolete.
pub(super) fn remove_owned_partial(path: &Path) -> crate::Result<()> {
    repair_checkpoint()?;
    validate_external_path(path).map_err(|error| error.to_string())?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => {}
        Ok(_) => {
            return Err(
                "Refusing to clean a download cache entry that is not an ordinary file.".into(),
            );
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.to_string()),
    }
    fs::remove_file(path).map_err(|error| {
        format!(
            "The obsolete preparation file at {} could not be removed. Close other apps using it and retry: {error}",
            path.display()
        )
    })
}

#[cfg(test)]
fn receive_repair_with(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    transfer: impl FnMut(&str, &Path, u64, u64, &Path) -> crate::Result<()>,
) -> crate::Result<()> {
    receive_repair_observed_with(
        uri,
        path,
        bytes,
        sha256,
        working,
        transfer,
        &mut |_| Ok(()),
        |_| Ok(()),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Combines immutable pin fields, transfer, observations and a locked content check."
)]
fn receive_repair_observed_with(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    mut transfer: impl FnMut(&str, &Path, u64, u64, &Path) -> crate::Result<()>,
    observe: &mut (impl FnMut(RepairActivity) -> crate::Result<()> + ?Sized),
    validate: impl FnMut(&mut File) -> crate::Result<()>,
) -> crate::Result<()> {
    validate_download_uri(uri)?;
    repair_from(
        path,
        bytes,
        sha256,
        working,
        |partial, offset| {
            transfer(uri, partial, offset, bytes, working).map_err(|error| {
            format!("Setup could not finish the download. Check the internet connection, free disk space and folder permissions, then select Retry setup. Partial downloads resume automatically. {error}")
        })
        },
        observe,
        validate,
    )
}

fn repair_from(
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    mut transfer: impl FnMut(&Path, u64) -> crate::Result<()>,
    observe: &mut (impl FnMut(RepairActivity) -> crate::Result<()> + ?Sized),
    mut validate: impl FnMut(&mut File) -> crate::Result<()>,
) -> crate::Result<()> {
    let (_parents, _guard, partial) = prepare_receive(
        path,
        bytes,
        sha256,
        working,
        Some("Cannot create the model download folder"),
        true,
    )?;
    observe(RepairActivity::VerifyingExisting)?;
    let original = match cached_artifact(path, bytes, sha256)? {
        CachedArtifact::Verified(mut file) => {
            validate(&mut file)?;
            return remove_owned_partial(&partial);
        }
        CachedArtifact::Invalid(file) => Some(file),
        CachedArtifact::Missing => None,
    };
    let (mut completed, _) = verified_partial(
        &partial,
        bytes,
        sha256,
        PartialPolicy::Repair,
        |offset| transfer(&partial, offset),
        observe,
    )?;
    validate(&mut completed)?;
    repair_checkpoint()?;
    observe(RepairActivity::Publishing)?;
    // Windows denies replacing an open read-locked original. The verified new
    // handle and all destination ancestors remain owned during publication.
    drop(original);
    publish_repair(&completed, &partial, path)
}

/// Installs a local, independently pinned artifact using the same verified
/// publication and corrupt-cache repair as first-run downloads.
pub(crate) fn install_local(
    source: &Path,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    mut validate: impl FnMut(&mut File) -> crate::Result<()>,
) -> crate::Result<()> {
    use std::io::{Read as _, Write as _};

    with_repair_deadline(Duration::from_mins(2), |_| {
        let mut input = open_locked_artifact(source)?;
        verify_open_artifact(&mut input, bytes, sha256)?;
        validate(&mut input)?;
        repair_from(
            path,
            bytes,
            sha256,
            working,
            |partial, offset| {
                let mut stage = repair_file_with_creation(partial, offset == 0)?;
                input
                    .seek(SeekFrom::Start(offset))
                    .map_err(|error| error.to_string())?;
                stage
                    .seek(SeekFrom::Start(offset))
                    .map_err(|error| error.to_string())?;
                let mut buffer = vec![0_u8; 1024 * 1024];
                loop {
                    repair_checkpoint()?;
                    let count = input.read(&mut buffer).map_err(|error| error.to_string())?;
                    if count == 0 {
                        break;
                    }
                    stage
                        .write_all(&buffer[..count])
                        .map_err(|error| error.to_string())?;
                }
                stage.sync_all().map_err(|error| error.to_string())
            },
            &mut |_| Ok(()),
            validate,
        )
    })
}

/// Shares one absolute allowance across cached verification, transfer and publication.
pub(crate) fn receive_with_timeout(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    timeout: Duration,
) -> crate::Result<()> {
    with_repair_deadline(timeout, |until| {
        receive_with(
            uri,
            path,
            bytes,
            sha256,
            working,
            |uri, partial, offset, bytes, working| {
                transfer_repair_until(uri, partial, offset, bytes, working, until)
            },
        )
    })
}

fn receive_with(
    uri: &str,
    path: &Path,
    bytes: u64,
    sha256: &str,
    working: &Path,
    mut transfer: impl FnMut(&str, &Path, u64, u64, &Path) -> crate::Result<()>,
) -> crate::Result<()> {
    validate_download_uri(uri)?;
    let (_parents, _guard, partial) = prepare_receive(path, bytes, sha256, working, None, false)?;
    if path.exists() {
        verify(path, bytes, sha256)?;
        return remove_owned_partial(&partial);
    }
    let (completed, quarantined) = verified_partial(
        &partial,
        bytes,
        sha256,
        PartialPolicy::Immutable,
        |offset| transfer(uri, &partial, offset, bytes, working),
        &mut |_| Ok(()),
    )?;
    repair_checkpoint()?;
    match fs::hard_link(&partial, path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            verify(path, bytes, sha256)?;
        }
        Err(error) => return Err(format!("Cannot publish verified artifact: {error}")),
    }
    drop(completed);
    remove_owned_partial(&partial)?;
    if let Some(quarantined) = quarantined {
        remove_owned_partial(&quarantined)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest as _, Sha256};

    fn recovery_fixture() -> crate::Result<(PathBuf, PathBuf, PathBuf, String)> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-DownloadRecovery-{}",
            crate::native_startup::nonce()?
        ));
        validate_external_path(&working).map_err(|error| error.to_string())?;
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let path = working.join("artifact.bin");
        let partial = working.join("artifact.bin.partial");
        fs::write(&partial, b"wrong").map_err(|error| error.to_string())?;
        let hash = crate::identity::hex(&Sha256::digest(b"right"));
        Ok((working, path, partial, hash))
    }

    #[cfg(windows)]
    #[test]
    fn immutable_download_admits_remaining_space_before_transferring() -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&partial, b"ri").map_err(|error| error.to_string())?;
        let result = receive_with(
            "https://example.invalid/artifact",
            &path,
            i64::MAX.unsigned_abs(),
            &hash,
            &working,
            |_, _, _, _, _| Err("Transfer should only start after space admission.".into()),
        );
        let Err(error) = result else {
            return Err("Immutable acquisition unexpectedly accepted the disk requirement.".into());
        };
        assert!(
            error.starts_with("Not enough free disk space to finish setup."),
            "{error}"
        );
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"ri"
        );
        assert!(!path.exists());
        assert!(quarantine_files(&working)?.is_empty());
        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn download_sidecars_preserve_unicode_filenames() -> crate::Result<()> {
        let (working, _, initial_partial, hash) = recovery_fixture()?;
        fs::remove_file(initial_partial).map_err(|error| error.to_string())?;
        for (index, name) in [
            "mod\u{e8}le-\u{6a21}\u{578b}-\u{1f331}.bin",
            "mode\u{300}le-\u{6a21}\u{578b}-\u{1f331}.bin",
        ]
        .into_iter()
        .enumerate()
        {
            let path = working.join(name);
            let partial = working.join(format!("{name}.partial"));
            let lock = working.join(format!("{name}.download.lock"));
            let mut transfers = 0;
            let transfer = |_: &str, destination: &Path, offset, bytes, _: &Path| {
                transfers += 1;
                assert_eq!(destination, partial);
                assert_eq!((offset, bytes), (0, 5));
                fs::write(destination, b"right").map_err(|error| error.to_string())
            };
            if index == 0 {
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    transfer,
                )?;
            } else {
                receive_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    transfer,
                )?;
            }
            assert_eq!(transfers, 1);
            verify(&path, 5, &hash)?;
            assert!(lock.is_file());
            assert!(!partial.exists());
        }
        assert_eq!(
            fs::read_dir(&working)
                .map_err(|error| error.to_string())?
                .count(),
            4
        );
        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    fn quarantine_files(working: &Path) -> crate::Result<Vec<PathBuf>> {
        fs::read_dir(working)
            .map_err(|error| error.to_string())?
            .filter_map(|entry| match entry {
                Ok(entry)
                    if entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".bonsai-invalid-download-") =>
                {
                    Some(Ok(entry.path()))
                }
                Ok(_) => None,
                Err(error) => Some(Err(error.to_string())),
            })
            .collect()
    }

    #[test]
    fn setup_repair_observations_distinguish_local_hash_resume_and_fresh_repair()
    -> crate::Result<()> {
        use RepairActivity::{Downloading, Publishing, VerifyingDownloaded, VerifyingExisting};
        for case in 0..3 {
            let (working, path, partial, hash) = recovery_fixture()?;
            if case == 0 {
                fs::write(&path, b"right").map_err(|error| error.to_string())?;
            } else if case == 1 {
                fs::write(&partial, b"right").map_err(|error| error.to_string())?;
            } else {
                fs::write(&partial, b"wr").map_err(|error| error.to_string())?;
            }
            let mut observations = Vec::new();
            let mut transfers = Vec::new();
            receive_repair_observed_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, destination, offset, _, _| {
                    transfers.push(offset);
                    let content: &[u8] = if offset == 2 { b"wrong" } else { b"right" };
                    fs::write(destination, content).map_err(|error| error.to_string())
                },
                &mut |phase| {
                    observations.push(phase);
                    Ok(())
                },
                |_| Ok(()),
            )?;
            let expected = match case {
                0 => vec![VerifyingExisting],
                1 => vec![VerifyingExisting, VerifyingDownloaded, Publishing],
                _ => vec![
                    VerifyingExisting,
                    Downloading { offset: 2 },
                    VerifyingDownloaded,
                    Downloading { offset: 0 },
                    VerifyingDownloaded,
                    Publishing,
                ],
            };
            assert_eq!(observations, expected);
            assert_eq!(transfers, if case == 2 { vec![2, 0] } else { Vec::new() });
            verify(&path, 5, &hash)?;
            fs::remove_dir_all(&working).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn setup_repair_timeout_rejects_expired_work_and_restores_outer_deadline() -> crate::Result<()>
    {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"old").map_err(|error| error.to_string())?;
        assert!(
            receive_repair_with_timeout(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                Duration::ZERO,
            )
            .is_err()
        );
        assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"wrong"
        );
        assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
        with_repair_deadline(Duration::from_secs(60), |outer| {
            with_repair_deadline(Duration::from_secs(120), |inner| {
                assert_eq!(inner, outer);
                Ok(())
            })?;
            assert_eq!(REPAIR_DEADLINE.with(Cell::get), Some(outer));
            assert!(repair_remaining(Instant::now()).is_err());
            Ok(())
        })?;
        assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
        fs::write(&path, b"right").map_err(|error| error.to_string())?;
        receive_repair_with_timeout(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
            Duration::from_secs(30),
        )?;
        Ok(())
    }

    #[test]
    fn download_timeout_bounds_verified_cache_hits_and_preserves_unfinished_cleanup()
    -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"right").map_err(|error| error.to_string())?;
        let result = receive_with_timeout(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
            Duration::ZERO,
        );
        assert!(result.is_err_and(|error| error.contains("aggregate allowance")));
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"right"
        );
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"wrong"
        );
        assert!(!path.with_added_extension("download.lock").exists());
        assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
        with_repair_deadline(Duration::from_secs(30), |outer| {
            receive_with_timeout(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                Duration::from_secs(60),
            )?;
            assert_eq!(REPAIR_DEADLINE.with(Cell::get), Some(outer));
            Ok(())
        })?;
        assert!(!partial.exists());
        assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn download_timeout_stops_before_retry_or_publication_after_transfer() -> crate::Result<()> {
        for replacement in [b"wrong".as_slice(), b"right"] {
            let (working, path, partial, hash) = recovery_fixture()?;
            fs::write(&partial, b"wr").map_err(|error| error.to_string())?;
            let mut transfers = 0;
            let result = with_repair_deadline(Duration::from_secs(60), |_| {
                receive_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    |_, destination, offset, _, _| {
                        transfers += 1;
                        assert_eq!(offset, 2);
                        fs::write(destination, replacement).map_err(|error| error.to_string())?;
                        REPAIR_DEADLINE.with(|deadline| deadline.set(Some(Instant::now())));
                        Ok(())
                    },
                )
            });
            assert!(result.is_err());
            assert_eq!(transfers, 1);
            assert!(!path.exists());
            assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
            assert_eq!(
                fs::read(&partial).map_err(|error| error.to_string())?,
                replacement
            );
            assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
            fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn setup_repair_timeout_stops_before_hash_retry_or_publication() -> crate::Result<()> {
        for replacement in [b"wrong".as_slice(), b"right"] {
            let (working, path, partial, hash) = recovery_fixture()?;
            fs::write(&path, b"old").map_err(|error| error.to_string())?;
            fs::write(&partial, b"wr").map_err(|error| error.to_string())?;
            let mut transfers = 0;
            let result = with_repair_deadline(Duration::from_secs(60), |_| {
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    |_, destination, offset, _, _| {
                        transfers += 1;
                        assert_eq!(offset, 2);
                        fs::write(destination, replacement).map_err(|error| error.to_string())?;
                        // Simulate the transfer consuming all its allowance
                        // without depending on sleeps or scheduler timing.
                        REPAIR_DEADLINE.with(|deadline| deadline.set(Some(Instant::now())));
                        Ok(())
                    },
                )
            });
            assert!(result.is_err());
            assert_eq!(transfers, 1);
            assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
            assert_eq!(
                fs::read(&partial).map_err(|error| error.to_string())?,
                replacement
            );
            assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
        }
        Ok(())
    }

    #[test]
    fn setup_repair_timeout_preserves_cancellation_and_verified_cache() -> crate::Result<()> {
        use std::sync::{Arc, atomic::AtomicBool};
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"right").map_err(|error| error.to_string())?;
        let cancelled = Arc::new(AtomicBool::new(true));
        crate::startup_cancel::with_peer_cancellation(&cancelled, || {
            assert!(
                receive_repair_with_timeout(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    Duration::from_secs(60),
                )
                .is_err()
            );
        });
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"right"
        );
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"wrong"
        );
        assert_eq!(REPAIR_DEADLINE.with(Cell::get), None);
        Ok(())
    }

    #[test]
    fn local_install_verifies_source_and_repairs_a_partial_cache() -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        let cleanup = crate::fs_guard::TempDirGuard::new(working.clone());
        let source = working.join("source");
        fs::write(&source, b"right").map_err(|error| error.to_string())?;
        fs::write(&path, b"wrong").map_err(|error| error.to_string())?;
        fs::write(&partial, b"ri").map_err(|error| error.to_string())?;
        install_local(&source, &path, 5, &hash, &working, |_| Ok(()))?;
        verify(&path, 5, &hash)?;
        assert!(!partial.exists());
        fs::write(&source, b"other").map_err(|error| error.to_string())?;
        assert!(install_local(&source, &path, 5, &hash, &working, |_| Ok(())).is_err());
        verify(&path, 5, &hash)?;
        drop(cleanup);
        Ok(())
    }

    #[test]
    fn setup_repair_reuses_verified_files_without_downloading() -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"right").map_err(|error| error.to_string())?;
        receive_repair_with(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
            |_, _, _, _, _| Err("Verified model must not trigger a download.".into()),
        )?;
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"right"
        );
        assert!(!partial.exists());
        fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn setup_repair_keeps_invalid_original_until_verified_replacement() -> crate::Result<()> {
        for (width, previous) in (0..12)
            .flat_map(|width| [b"bad".as_slice(), b"wrong"].map(|previous| (width, previous)))
        {
            let (working, path, partial, hash) = recovery_fixture()?;
            fs::remove_file(&partial).map_err(|error| error.to_string())?;
            let path =
                path.with_file_name(format!("model-\u{6a21}\u{578b}-{}.bin", "x".repeat(width)));
            let partial = path.with_file_name(format!(
                "{}.partial",
                path.file_name()
                    .ok_or("Missing test filename.")?
                    .to_string_lossy()
            ));
            fs::write(&path, previous).map_err(|error| error.to_string())?;
            let mut transfers = 0;
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, destination, offset, bytes, _| {
                    transfers += 1;
                    assert_eq!((offset, bytes), (0, 5));
                    assert_eq!(
                        fs::read(&path).map_err(|error| error.to_string())?,
                        previous
                    );
                    fs::write(destination, b"right").map_err(|error| error.to_string())
                },
            )?;
            assert_eq!(transfers, 1);
            verify(&path, 5, &hash)?;
            assert!(!partial.exists());
            assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
            assert_eq!(
                fs::read_dir(&working)
                    .map_err(|error| error.to_string())?
                    .count(),
                2
            );
            fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn setup_repair_retains_original_and_partial_on_transfer_or_identity_failure()
    -> crate::Result<()> {
        for fail_transfer in [true, false] {
            let (working, path, partial, hash) = recovery_fixture()?;
            fs::remove_file(&partial).map_err(|error| error.to_string())?;
            fs::write(&path, b"old").map_err(|error| error.to_string())?;
            let mut transfers = 0;
            assert!(
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    |_, destination, _, _, _| {
                        transfers += 1;
                        fs::write(destination, b"wrong").map_err(|error| error.to_string())?;
                        if fail_transfer {
                            Err("Synthetic interrupted connection.".into())
                        } else {
                            Ok(())
                        }
                    },
                )
                .is_err()
            );
            assert_eq!(transfers, 1);
            assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
            assert_eq!(
                fs::read(&partial).map_err(|error| error.to_string())?,
                b"wrong"
            );
            assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
        }
        Ok(())
    }

    #[test]
    fn setup_repair_resumes_partial_then_restarts_corrupt_prefix_once() -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&partial, b"wr").map_err(|error| error.to_string())?;
        let mut offsets = Vec::new();
        receive_repair_with(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
            |_, destination, offset, _, _| {
                offsets.push(offset);
                let content: &[u8] = if offset == 2 { b"wrong" } else { b"right" };
                fs::write(destination, content).map_err(|error| error.to_string())
            },
        )?;
        assert_eq!(offsets, [2, 0]);
        verify(&path, 5, &hash)?;
        assert!(!partial.exists());
        assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn setup_repair_complete_corrupt_partial_retries_once_then_stops() -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"old").map_err(|error| error.to_string())?;
        let mut transfers = 0;
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, destination, offset, _, _| {
                    transfers += 1;
                    assert_eq!(offset, 0);
                    fs::write(destination, b"again").map_err(|error| error.to_string())
                },
            )
            .is_err()
        );
        assert_eq!(transfers, 1);
        assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"again"
        );
        assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn setup_repair_handles_oversized_and_complete_partials_without_extra_copies()
    -> crate::Result<()> {
        for previous in [b"too long".as_slice(), b"right"] {
            let (working, path, partial, hash) = recovery_fixture()?;
            fs::write(&partial, previous).map_err(|error| error.to_string())?;
            let mut transfers = 0;
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, destination, offset, _, _| {
                    transfers += 1;
                    assert_eq!(offset, 0);
                    assert_eq!(
                        fs::metadata(destination)
                            .map_err(|error| error.to_string())?
                            .len(),
                        0
                    );
                    fs::write(destination, b"right").map_err(|error| error.to_string())
                },
            )?;
            assert_eq!(transfers, usize::from(previous.len() > 5));
            verify(&path, 5, &hash)?;
            assert!(!partial.exists());
            assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
        }
        assert_eq!(download_disk_required(11, 7)?, 16 * 1024 * 1024 + 4);
        assert!(download_disk_required(5, 6).is_err());
        Ok(())
    }

    #[test]
    fn setup_repair_rejects_nonfiles_and_download_lock_contention() -> crate::Result<()> {
        let (working, path, _, hash) = recovery_fixture()?;
        fs::create_dir(&path).map_err(|error| error.to_string())?;
        let mut transfers = 0;
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, _, _, _, _| {
                    transfers += 1;
                    Ok(())
                },
            )
            .is_err()
        );
        assert!(path.is_dir());
        fs::remove_dir(&path).map_err(|error| error.to_string())?;
        let _guard = crate::startup_cache::lock_file(&working.join("artifact.bin.download.lock"))?;
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, _, _, _, _| {
                    transfers += 1;
                    Ok(())
                },
            )
            .is_err()
        );
        assert_eq!(transfers, 0);
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn setup_repair_rejects_unsafe_paths_and_cancellation_without_mutation() -> crate::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"old").map_err(|error| error.to_string())?;
        let cancelled = Arc::new(AtomicBool::new(true));
        let mut transfers = 0;
        crate::startup_cancel::with_peer_cancellation(&cancelled, || {
            assert!(
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    |_, _, _, _, _| {
                        transfers += 1;
                        Ok(())
                    },
                )
                .is_err()
            );
        });
        cancelled.store(false, Ordering::Release);
        fs::remove_file(&partial).map_err(|error| error.to_string())?;
        crate::startup_cancel::with_peer_cancellation(&cancelled, || {
            assert!(
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    |_, destination, _, _, _| {
                        transfers += 1;
                        fs::write(destination, b"right").map_err(|error| error.to_string())?;
                        cancelled.store(true, Ordering::Release);
                        Ok(())
                    },
                )
                .is_err()
            );
        });
        assert_eq!(transfers, 1);
        assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"right"
        );
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                Path::new("relative-model.bin"),
                5,
                &hash,
                &working,
                |_, _, _, _, _| Err("Unsafe paths must not download.".into()),
            )
            .is_err()
        );
        fs::create_dir(working.join(".git")).map_err(|error| error.to_string())?;
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, _, _, _, _| Err("Git storage must not download.".into()),
            )
            .is_err()
        );
        assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn setup_repair_rejects_writer_owned_files_without_download() -> crate::Result<()> {
        use std::os::windows::fs::OpenOptionsExt as _;
        let (working, path, _, hash) = recovery_fixture()?;
        fs::write(&path, b"old").map_err(|error| error.to_string())?;
        let writer = OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&path)
            .map_err(|error| error.to_string())?;
        let mut transfers = 0;
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, _, _, _, _| {
                    transfers += 1;
                    Ok(())
                },
            )
            .is_err()
        );
        assert_eq!(transfers, 0);
        drop(writer);
        assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn setup_repair_rejects_redirected_files_and_ancestors() -> crate::Result<()> {
        use std::os::unix::fs::symlink;
        let (working, path, _, hash) = recovery_fixture()?;
        let actual = working.join("actual.bin");
        fs::write(&actual, b"old").map_err(|error| error.to_string())?;
        symlink(&actual, &path).map_err(|error| error.to_string())?;
        let alias = working.join("redirected-folder");
        symlink(&working, &alias).map_err(|error| error.to_string())?;
        for redirected in [path, alias.join("actual.bin")] {
            assert!(
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &redirected,
                    5,
                    &hash,
                    &working,
                    |_, _, _, _, _| Err("Redirected paths must not download.".into()),
                )
                .is_err()
            );
        }
        assert_eq!(fs::read(actual).map_err(|error| error.to_string())?, b"old");
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn setup_repair_keeps_completed_download_when_existing_reader_blocks_publication()
    -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        fs::write(&path, b"old").map_err(|error| error.to_string())?;
        fs::write(&partial, b"right").map_err(|error| error.to_string())?;
        let reader = open_locked_artifact(&path)?;
        assert!(
            receive_repair_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, _, _, _, _| Err("Completed verified bytes must not download again.".into()),
            )
            .is_err()
        );
        assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, b"old");
        verify(&partial, 5, &hash)?;
        drop(reader);
        receive_repair_with(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
            |_, _, _, _, _| Err("Retry must reuse the completed verified download.".into()),
        )?;
        verify(&path, 5, &hash)?;
        assert!(!partial.exists());
        Ok(())
    }

    #[test]
    fn download_cache_cleanup_discards_partial_only_after_verified_success() -> crate::Result<()> {
        for repair in [false, true] {
            let (working, path, partial, hash) = recovery_fixture()?;
            fs::write(&path, b"wrong").map_err(|error| error.to_string())?;
            if !repair {
                assert!(
                    receive_with(
                        "https://example.invalid/artifact",
                        &path,
                        5,
                        &hash,
                        &working,
                        |_, _, _, _, _| Err("Existing corruption must be reported.".into()),
                    )
                    .is_err()
                );
                assert_eq!(
                    fs::read(&partial).map_err(|error| error.to_string())?,
                    b"wrong"
                );
            }
            fs::write(&path, b"right").map_err(|error| error.to_string())?;
            let transfer = |_: &str, _: &Path, _: u64, _: u64, _: &Path| {
                Err("Verified cache hits must not download.".into())
            };
            let lock = working.join("artifact.bin.download.lock");
            let guard = crate::startup_cache::lock_file(&lock)?;
            assert!(
                receive_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    transfer
                )
                .is_err()
            );
            assert!(partial.is_file());
            drop(guard);
            if repair {
                receive_repair_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    transfer,
                )?;
            } else {
                receive_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    transfer,
                )?;
            }
            assert!(!partial.exists());
            verify(&path, 5, &hash)?;
            assert!(lock.is_file());
            drop(crate::startup_cache::lock_file(&lock)?);
            // A directory at the reserved name is never recursively deleted.
            fs::create_dir(&partial).map_err(|error| error.to_string())?;
            assert!(
                receive_with(
                    "https://example.invalid/artifact",
                    &path,
                    5,
                    &hash,
                    &working,
                    transfer
                )
                .is_err()
            );
            assert!(partial.is_dir());
            fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn download_cache_cleanup_removes_quarantine_after_fresh_retry_publishes() -> crate::Result<()>
    {
        let (working, path, partial, hash) = recovery_fixture()?;
        let mut transfers = 0;
        receive_with(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
            |_, destination, offset, bytes, _| {
                transfers += 1;
                assert_eq!((offset, bytes), (0, 5));
                assert_eq!(destination, partial);
                assert!(!destination.exists());
                fs::write(destination, b"right").map_err(|error| error.to_string())
            },
        )?;
        assert_eq!(transfers, 1);
        verify(&path, 5, &hash)?;
        assert!(!partial.exists());
        assert_eq!(quarantine_files(&working)?, Vec::<PathBuf>::new());
        fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn corrupt_fresh_retry_stops_without_publishing_or_replacing_existing_artifacts()
    -> crate::Result<()> {
        let (working, path, partial, hash) = recovery_fixture()?;
        let mut transfers = 0;
        assert!(
            receive_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, destination, offset, _, _| {
                    transfers += 1;
                    assert_eq!(offset, 0);
                    fs::write(destination, b"again").map_err(|error| error.to_string())
                },
            )
            .is_err()
        );
        assert_eq!(transfers, 1);
        assert!(!path.exists());
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"again"
        );
        let evidence = quarantine_files(&working)?;
        assert_eq!(evidence.len(), 1);
        assert_eq!(
            fs::read(evidence.first().ok_or("Missing quarantined download.")?)
                .map_err(|error| error.to_string())?,
            b"wrong"
        );
        fs::write(&path, b"final").map_err(|error| error.to_string())?;
        assert!(
            receive_with(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working,
                |_, _, _, _, _| {
                    transfers += 1;
                    Err("Published artifacts must never trigger a replacement transfer.".into())
                },
            )
            .is_err()
        );
        assert_eq!(transfers, 1);
        assert_eq!(fs::read(path).map_err(|error| error.to_string())?, b"final");
        assert_eq!(quarantine_files(&working)?, evidence);
        fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn locked_download_contract_rejects_unsafe_urls_and_bounds() {
        for uri in [
            "http://example.com/file",
            "https://user@example.com/file",
            "https://example.com/a b",
            "https://",
        ] {
            assert!(validate_download_uri(uri).is_err());
        }
        assert!(
            validate_download_uri("https://codeload.github.com/owner/repo/zip/revision").is_ok()
        );
        assert!(validate_artifact_pin(0, &"0".repeat(64)).is_err());
        assert!(validate_artifact_pin(1, "bad").is_err());
    }

    #[test]
    fn native_transfer_rejects_changed_partial_length_before_network() -> crate::Result<()> {
        let (working, _, partial, _) = recovery_fixture()?;
        let result = transfer_repair_until(
            "https://example.invalid/artifact",
            &partial,
            2,
            5,
            &working,
            Instant::now() + Duration::from_secs(60),
        );
        assert!(result.is_err_and(|error| error.contains("length changed")));
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"wrong"
        );
        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn cached_artifacts_reject_corruption_and_retain_oversized_partials() -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-DownloadTest-{}",
            crate::native_startup::nonce()?
        ));
        validate_external_path(&working).map_err(|error| error.to_string())?;
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let path = working.join("artifact.bin");
        let hash = crate::identity::hex(&Sha256::digest(b"hello"));
        fs::write(&path, b"hello").map_err(|error| error.to_string())?;
        receive(
            "https://example.invalid/artifact",
            &path,
            5,
            &hash,
            &working,
        )?;
        assert!(working.join("artifact.bin.download.lock").is_file());
        fs::write(&path, b"jello").map_err(|error| error.to_string())?;
        verify_length(&path, 5)?;
        assert!(verify(&path, 5, &hash).is_err());
        assert!(
            receive(
                "https://example.invalid/artifact",
                &path,
                5,
                &hash,
                &working
            )
            .is_err()
        );
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"jello"
        );
        let missing = working.join("missing.bin");
        let partial = working.join("missing.bin.partial");
        fs::write(&partial, b"too long").map_err(|error| error.to_string())?;
        assert!(
            receive(
                "https://example.invalid/artifact",
                &missing,
                5,
                &hash,
                &working
            )
            .is_err()
        );
        assert!(!missing.exists());
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"too long"
        );
        fs::remove_dir_all(working).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn transient_download_retries_resume_progress_and_stop_on_stalls_or_permanent_errors()
    -> crate::Result<()> {
        use crate::https_transfer::TransportError;
        use std::io::Write as _;

        for transient in [
            FailureKind::Offline,
            FailureKind::Interrupted,
            FailureKind::Truncated,
            FailureKind::Status(429),
            FailureKind::Status(503),
        ] {
            assert!(is_transient_download_error(transient), "{transient:?}");
        }
        for permanent in [
            FailureKind::Status(404),
            FailureKind::Deadline,
            FailureKind::Fatal,
        ] {
            assert!(!is_transient_download_error(permanent), "{permanent:?}");
        }

        let (working, _, partial, _) = recovery_fixture()?;
        fs::remove_file(&partial).map_err(|error| error.to_string())?;
        let until = Instant::now() + Duration::from_secs(30);

        let mut file = repair_file_with_creation(&partial, true)?;
        let mut offsets = Vec::new();
        transfer_with_retries(
            &mut file,
            0,
            5,
            until,
            |_| Duration::ZERO,
            |file, offset| {
                offsets.push(offset);
                if offset == 0 {
                    file.write_all(b"ri").map_err(|error| error.to_string())?;
                    Err(TransportError::new(FailureKind::Offline, "Read timed out."))
                } else {
                    file.write_all(b"ght").map_err(|error| error.to_string())?;
                    Ok(())
                }
            },
        )?;
        assert_eq!(offsets, vec![0, 2]);
        drop(file);
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            b"right"
        );

        fs::remove_file(&partial).map_err(|error| error.to_string())?;
        let mut stalled_file = repair_file_with_creation(&partial, true)?;
        let mut attempts = 0_usize;
        let stalled = transfer_with_retries(
            &mut stalled_file,
            0,
            5,
            until,
            |_| Duration::ZERO,
            |_, _| {
                attempts += 1;
                Err(TransportError::new(FailureKind::Offline, "DNS timed out."))
            },
        );
        assert!(stalled.is_err());
        assert_eq!(attempts, MAX_CONSECUTIVE_STALLED_RETRIES + 1);
        drop(stalled_file);

        fs::remove_file(&partial).map_err(|error| error.to_string())?;
        let mut permanent_file = repair_file_with_creation(&partial, true)?;
        let mut permanent_attempts = 0_usize;
        let permanent = transfer_with_retries(
            &mut permanent_file,
            0,
            5,
            until,
            |_| Duration::ZERO,
            |_, _| {
                permanent_attempts += 1;
                Err(TransportError::new(FailureKind::Status(404), "HTTP 404."))
            },
        );
        assert!(permanent.is_err());
        assert_eq!(permanent_attempts, 1);
        drop(permanent_file);

        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }
}
