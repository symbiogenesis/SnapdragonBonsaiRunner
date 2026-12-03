//! Cancellable supervision of native tools with redirected output files.

use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};
use std::{
    fs, io,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

fn check_cancelled(cancelled: &AtomicBool, error: impl FnOnce() -> io::Error) -> io::Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(error());
    }
    Ok(())
}

pub(super) fn start(
    spec: &ToolProcessSpec,
    background: bool,
    cancelled: &AtomicBool,
    cancellation: impl FnOnce() -> io::Error,
) -> io::Result<OwnedProcess> {
    check_cancelled(cancelled, cancellation)?;
    if background {
        OwnedProcess::start_background_tool(spec)
    } else {
        OwnedProcess::start_tool(spec)
    }
}

pub(super) fn check_output(
    spec: &ToolProcessSpec,
    limit: u64,
    message: &'static str,
) -> io::Result<()> {
    if fs::metadata(&spec.stdout)?.len() > limit || fs::metadata(&spec.stderr)?.len() > limit {
        return Err(io::Error::other(message));
    }
    Ok(())
}

pub(super) fn remaining(
    started: Instant,
    allowance: Duration,
    timed_out: impl FnOnce() -> io::Error,
) -> io::Result<Duration> {
    allowance
        .checked_sub(started.elapsed())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(timed_out)
}

/// The caller orders output, deadline and progress checks around each wait and
/// confirms Job cleanup before consuming the exit status or captured output.
pub(super) fn poll(
    child: &OwnedProcess,
    cancelled: &AtomicBool,
    mut cancellation: impl FnMut() -> io::Error,
    mut before_wait: impl FnMut() -> io::Result<Duration>,
    mut after_idle: impl FnMut() -> io::Result<()>,
) -> io::Result<u32> {
    loop {
        check_cancelled(cancelled, &mut cancellation)?;
        if let Some(code) = child.wait_for_exit(before_wait()?)? {
            return Ok(code);
        }
        after_idle()?;
    }
}
