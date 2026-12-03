//! Bounded model-free native probes with retained Job ownership through cleanup.
#![cfg_attr(
    not(feature = "test-probe"),
    expect(
        unreachable_pub,
        reason = "The native integration fixture can use these entry points only with test-probe."
    )
)]

use std::fs::{self, File};
use std::path::Path;
use std::time::{Duration, Instant};

use bonsai_windows_process::{OwnedProcess, ProcessSpec};

use crate::Result;

/// Final UTF-8 output collected after the probe Job stops.
pub struct Output {
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
}

fn check_output(path: &Path, maximum: u64, label: &str) -> Result<()> {
    if fs::metadata(path).map_err(|error| error.to_string())?.len() > maximum {
        return Err(format!("{label} probe exceeded its output bound."));
    }
    Ok(())
}

fn read_output(path: &Path, maximum: u64, label: &str) -> Result<String> {
    let bound_error = format!("{label} probe exceeded its output bound.");
    let file = File::open(path).map_err(|error| error.to_string())?;
    if file.metadata().map_err(|error| error.to_string())?.len() > maximum {
        return Err(bound_error);
    }
    let bytes = crate::bounded_input::read(file, maximum)
        .map_err(|error| error.into_message(&bound_error))?;
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

fn read_final_output(
    spec: &ProcessSpec,
    maximum: u64,
    label: &str,
    mut checkpoint: impl FnMut() -> Result<Duration>,
) -> Result<Output> {
    checkpoint()?;
    let output = Output {
        stdout: read_output(&spec.stdout, maximum, label)?,
        stderr: read_output(&spec.stderr, maximum, label)?,
    };
    checkpoint()?;
    Ok(output)
}

/// Runs a probe with the standard headless process policy.
pub fn run(
    spec: &ProcessSpec,
    maximum: u64,
    label: &str,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Output> {
    run_with(spec, maximum, label, checkpoint, OwnedProcess::start)
}

/// Runs a fixed runtime inspection command.
pub fn inspect(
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

/// Runs an allowlisted graphics probe.
pub fn graphics_probe(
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
    launch: impl FnOnce(&ProcessSpec) -> std::io::Result<OwnedProcess>,
) -> Result<Output> {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut remaining = || {
        crate::startup_cancel::checkpoint()?;
        checkpoint()?;
        deadline
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or_else(|| format!("{label} probe timed out."))
    };
    remaining()?;
    let process = launch(spec).map_err(|error| error.to_string())?;
    let result = (|| loop {
        remaining()?;
        for path in [&spec.stdout, &spec.stderr] {
            check_output(path, maximum, label)?;
        }
        if let Some(code) = process
            .wait_for_exit(remaining()?.min(Duration::from_millis(25)))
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
        .map_err(|error| format!("{label} probe Job cleanup failed: {error}"));
    match (result, stopped) {
        (Err(error), Err(cleanup)) => Err(format!("{error} {cleanup}")),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Ok(()), Ok(())) => read_final_output(spec, maximum, label, remaining),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_probe_reads_enforce_bounds_and_recheck_admission() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-RuntimeProbe")?;
        let spec = ProcessSpec {
            executable: scratch.join("unused.exe"),
            arguments: Vec::new(),
            working_directory: scratch.path().to_owned(),
            stdout: scratch.join("stdout"),
            stderr: scratch.join("stderr"),
            memory_limit_bytes: 512 * 1024 * 1024,
            active_process_limit: 1,
        };
        let live = || Ok(Duration::from_secs(1));
        for path in [&spec.stdout, &spec.stderr] {
            fs::write(path, b"1234").map_err(|error| error.to_string())?;
            check_output(path, 4, "Test")?;
        }
        let output = read_final_output(&spec, 4, "Test", live)?;
        assert_eq!(output.stdout, "1234");
        assert_eq!(output.stderr, "1234");

        let mut observations = 0;
        let cancelled = read_final_output(&spec, 4, "Test", || {
            observations += 1;
            if observations == 1 {
                live()
            } else {
                Err("Caller expired during final capture.".into())
            }
        });
        assert!(cancelled.is_err_and(|error| error == "Caller expired during final capture."));
        for path in [&spec.stdout, &spec.stderr] {
            fs::write(path, b"12345").map_err(|error| error.to_string())?;
            assert!(
                read_final_output(&spec, 4, "Test", live)
                    .is_err_and(|error| error == "Test probe exceeded its output bound.")
            );
            fs::write(path, b"1234").map_err(|error| error.to_string())?;
        }
        Ok(())
    }
}
