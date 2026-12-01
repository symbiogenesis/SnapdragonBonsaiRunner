//! Windows checks for a staged portable replacement.

use std::{
    fs::File,
    io,
    time::{Duration, Instant},
};

pub(super) fn mapped_hash(
    file: &File,
    bytes: u64,
    checkpoint: &mut (impl FnMut() -> crate::Result<()> + ?Sized),
) -> crate::Result<Option<[u8; 32]>> {
    let mut stopped = None;
    let mapped = bonsai_windows_credentials::try_hash_locked_file_mapped(
        file,
        bytes,
        &mut || {
            checkpoint().map_err(|error| {
                stopped = Some(error);
                io::Error::new(io::ErrorKind::Interrupted, "cancelled")
            })
        },
        |error| error,
    );
    if let Some(error) = stopped {
        return Err(error);
    }
    mapped.map_err(|error| error.to_string())
}

pub(super) fn wait_for_launcher(
    identity: Option<(u32, u64)>,
    deadline: Instant,
) -> crate::Result<()> {
    if let Some((pid, creation)) = identity
        && let Ok(launcher) = bonsai_windows_process::ParentProcess::open(pid, creation)
    {
        let wait_until = deadline.min(Instant::now() + Duration::from_secs(5));
        loop {
            crate::startup_cancel::checkpoint()?;
            let Some(remaining) = wait_until.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            match launcher.wait_for_exit(remaining.min(Duration::from_millis(50))) {
                Ok(true) | Err(_) => break,
                Ok(false) => {}
            }
        }
    }
    Ok(())
}
