//! Bounded model-free native probes with retained Job ownership through cleanup.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Private maintenance modules expose only a crate-local implementation API."
)]

use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;
use std::time::{Duration, Instant};

use bonsai_windows_process::{OwnedProcess, ProcessSpec};

use crate::Result;

pub(super) struct Output {
    pub(super) stdout: String,
    pub(super) stderr: String,
}

fn check_output(path: &Path, maximum: u64, label: &str) -> Result<()> {
    if fs::metadata(path).map_err(|error| error.to_string())?.len() > maximum {
        return Err(format!("{label} probe exceeded its output bound."));
    }
    Ok(())
}

fn read_output(path: &Path, maximum: u64, label: &str) -> Result<String> {
    let bound_error = || format!("{label} probe exceeded its output bound.");
    let probe = maximum.checked_add(1).ok_or_else(bound_error)?;
    let file = File::open(path).map_err(|error| error.to_string())?;
    if file.metadata().map_err(|error| error.to_string())?.len() > maximum {
        return Err(bound_error());
    }
    let mut bytes = Vec::new();
    file.take(probe)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).map_err(|_| bound_error())? > maximum {
        return Err(bound_error());
    }
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

pub(super) fn run(
    spec: &ProcessSpec,
    maximum: u64,
    label: &str,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Output> {
    run_with(spec, maximum, label, checkpoint, OwnedProcess::start)
}

pub(super) fn inspect(
    spec: &ProcessSpec,
    maximum: u64,
    label: &str,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Output> {
    // The native boundary permits only one fixed --version/--help argument.
    // Legacy runtime inspection needs shell DLL initialization; this is not a
    // qualification of that runtime under the model worker's Win32k denial.
    run_with(
        spec,
        maximum,
        label,
        checkpoint,
        OwnedProcess::start_inspection,
    )
}

pub(super) fn graphics_probe(
    spec: &ProcessSpec,
    maximum: u64,
    label: &str,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Output> {
    // Windows Vulkan and OpenCL WDDM ICD discovery/enumeration calls gdi32.dll!
    // D3DKMTEnumAdapters2, which Win32k syscall denial blocks (`VK_ERROR_INCOMPATIBLE_DRIVER`
    // and GDI32 lookup error 126). Restrict Win32k relaxation solely to allowlisted
    // graphics inventory/pilot subcommands while retaining Job, memory, extension-point,
    // image-load, and environment restrictions.
    run_with(
        spec,
        maximum,
        label,
        checkpoint,
        OwnedProcess::start_graphics_probe,
    )
}

fn run_with(
    spec: &ProcessSpec,
    maximum: u64,
    label: &str,
    mut checkpoint: impl FnMut() -> Result<()>,
    launch: fn(&ProcessSpec) -> std::io::Result<OwnedProcess>,
) -> Result<Output> {
    crate::startup_cancel::checkpoint()?;
    let process = launch(spec).map_err(|error| error.to_string())?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let result = (|| loop {
        crate::startup_cancel::checkpoint()?;
        checkpoint()?;
        if Instant::now() >= deadline {
            return Err(format!("{label} probe timed out."));
        }
        for path in [&spec.stdout, &spec.stderr] {
            check_output(path, maximum, label)?;
        }
        if let Some(code) = process
            .wait_for_exit(Duration::from_millis(25))
            .map_err(|error| error.to_string())?
        {
            return if code == 0 {
                Ok(())
            } else {
                Err(format!(
                    "{label} probe failed with exit code {code} (0x{code:08X})."
                ))
            };
        }
    })();
    // Stop/reap the owned Job even when cancellation, limits or waiting failed.
    let stopped = process
        .stop(Duration::from_secs(10))
        .map_err(|error| error.to_string());
    result.and(stopped)?;
    crate::startup_cancel::checkpoint()?;
    Ok(Output {
        stdout: read_output(&spec.stdout, maximum, label)?,
        stderr: read_output(&spec.stderr, maximum, label)?,
    })
}
