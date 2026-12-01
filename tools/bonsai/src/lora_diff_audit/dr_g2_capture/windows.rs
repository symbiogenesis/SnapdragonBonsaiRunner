//! Windows process, power and input ownership for DR-G2 capture.

use std::{
    fs,
    io::Read as _,
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    time::Duration,
};

use serde_json::{Value, json};

use super::super::gguf_adapter::{VerifyPolicy, verify_lora_gguf};
use super::{
    CLEANUP_RESERVE_SECONDS, CandidateAdapterMeta, CaptureEndpoint, DrG2CaptureConfig, Request,
    bounded_utf8_preview, capture_against_endpoints_inner, compiled_orca_adapter_sha256,
    effective_time_budget_seconds, load_supplement_inputs,
    server_arguments::build_server_arguments,
};

const SERVER_STOP_TIMEOUT: Duration = Duration::from_secs(10);
const SERVER_JOB_MEMORY_LIMIT_BYTES: usize = 12_348_030_976;

struct VerifiedCandidate {
    metadata: CandidateAdapterMeta,
    bytes: u64,
}

fn validate_regular_external_file(path: &Path, label: &str) -> crate::Result<()> {
    bonsai_artifacts::validate_external_path(path).map_err(|e| format!("{label}: {e}"))?;
    let meta = fs::symlink_metadata(path).map_err(|e| format!("{label}: {e}"))?;
    if !meta.is_file() || bonsai_artifacts::is_redirect(&meta) || meta.len() == 0 {
        return Err(format!(
            "{label} must refer to a non-empty regular non-reparse file."
        ));
    }
    Ok(())
}

fn verify_capture_inputs(config: &DrG2CaptureConfig) -> crate::Result<VerifiedCandidate> {
    validate_regular_external_file(&config.server_path, "captureConfig.serverPath")?;
    validate_regular_external_file(&config.model_path, "captureConfig.modelPath")?;
    validate_regular_external_file(
        &config.candidate_adapter_path,
        "captureConfig.candidateAdapterPath",
    )?;
    if let Some(sup_ev) = &config.supplement_evidence_path {
        validate_regular_external_file(sup_ev, "captureConfig.supplementEvidencePath")?;
    }
    if let Some(sup_resp) = &config.supplement_responses_path {
        validate_regular_external_file(sup_resp, "captureConfig.supplementResponsesPath")?;
    }
    if let Some(orca_path) = &config.orca_adapter_path {
        validate_regular_external_file(orca_path, "captureConfig.orcaAdapterPath")?;
        let mut orca_file =
            bonsai_artifacts::open_locked_file(orca_path).map_err(|e| e.to_string())?;
        let expected_orca = compiled_orca_adapter_sha256()?;
        let _ = crate::identity::hash_reader_checked(
            &mut orca_file,
            None,
            Some(&expected_orca),
            &mut crate::startup_cancel::checkpoint,
        )?;
    }

    let verification = verify_lora_gguf(
        &config.candidate_adapter_path,
        &VerifyPolicy {
            expected_sha256: None,
            expected_envelope: None,
            require_npu_friendly: false,
            require_no_grouped_ssm: true,
            max_allowed_rank: Some(64),
        },
    )?;
    if verification["verified"] != true {
        return Err("captureConfig.candidateAdapterPath failed verify-adapter checks.".into());
    }
    let bytes = verification["bytes"]
        .as_u64()
        .ok_or("Verified candidate adapter missing byte count.")?;
    let sha256 = verification["sha256"]
        .as_str()
        .filter(|s| crate::identity::is_lower_hex(s, 64))
        .ok_or("Verified candidate adapter missing valid SHA-256.")?
        .to_owned();
    let verified_max_rank = verification["maxRank"]
        .as_u64()
        .and_then(|v| u16::try_from(v).ok())
        .ok_or("Verified candidate adapter missing valid maxRank.")?;
    let verified_target_count = verification["pairCount"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or("Verified candidate adapter missing valid pairCount.")?;
    if let Some(expected_rank) = config.candidate_max_rank
        && expected_rank != verified_max_rank
    {
        return Err(format!(
            "captureConfig.candidateMaxRank ({expected_rank}) disagrees with verified adapter ({verified_max_rank})."
        ));
    }
    if let Some(expected_count) = config.candidate_target_count
        && expected_count != verified_target_count
    {
        return Err(format!(
            "captureConfig.candidateTargetCount ({expected_count}) disagrees with verified adapter ({verified_target_count})."
        ));
    }

    Ok(VerifiedCandidate {
        metadata: CandidateAdapterMeta {
            sha256,
            max_rank: Some(verified_max_rank),
            target_count: Some(verified_target_count),
        },
        bytes,
    })
}

struct CaptureScratchRoot(PathBuf);

impl CaptureScratchRoot {
    fn new() -> crate::Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "Bonsai-DrG2Capture-{}",
            crate::startup_process::unique()
        ));
        bonsai_artifacts::validate_external_path(&path).map_err(|e| e.to_string())?;
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for CaptureScratchRoot {
    fn drop(&mut self) {
        if let Ok(parent) = fs::canonicalize(std::env::temp_dir())
            && let Ok(target) = fs::canonicalize(&self.0)
            && target.parent() == Some(parent.as_path())
            && fs::symlink_metadata(&self.0).is_ok_and(|meta| !bonsai_artifacts::is_redirect(&meta))
        {
            let _ = crate::fs_guard::remove_dir_all_with_retry(&self.0);
        }
    }
}

fn allocate_two_loopback_ports() -> crate::Result<(u16, u16)> {
    let listener_a = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("Bind loopback port A: {e}"))?;
    let port_a = listener_a
        .local_addr()
        .map_err(|e| format!("Inspect loopback port A: {e}"))?
        .port();
    let listener_b = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("Bind loopback port B: {e}"))?;
    let port_b = listener_b
        .local_addr()
        .map_err(|e| format!("Inspect loopback port B: {e}"))?
        .port();
    drop(listener_a);
    drop(listener_b);
    if port_a < 1024 || port_b < 1024 || port_a == port_b {
        return Err("Failed to allocate two distinct nonprivileged loopback ports.".into());
    }
    Ok((port_a, port_b))
}

fn read_stderr_preview(path: &Path) -> String {
    let Ok(file) = fs::File::open(path) else {
        return String::new();
    };
    let mut buf = Vec::new();
    if file.take(4096).read_to_end(&mut buf).is_err() {
        return String::new();
    }
    bounded_utf8_preview(&buf)
}

fn unexpected_server_exit_error(label: &str, code: u32, stderr_path: &Path) -> String {
    let preview = read_stderr_preview(stderr_path);
    if preview.is_empty() {
        format!("{label} prism-inference-server exited unexpectedly with code {code}.")
    } else {
        format!("{label} prism-inference-server exited unexpectedly with code {code}: {preview}")
    }
}

pub(super) fn run_capture(request: &Request) -> crate::Result<Value> {
    use bonsai_windows_credentials::PrivateCredentials;
    use bonsai_windows_process::{OwnedProcess, ProcessSpec, SystemAwakeGuard};

    let config = request
        .capture_config
        .as_ref()
        .ok_or("dr-g2-capture requires captureConfig.")?;
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("dr-g2-capture requires outputPath.")?;
    let budget_seconds = effective_time_budget_seconds(request, config)?;

    let _awake_guard = SystemAwakeGuard::acquire()
        .map_err(|error| format!("Failed to acquire Windows idle-sleep inhibition: {error}"))?;
    let candidate = verify_capture_inputs(config)?;
    let supplement = load_supplement_inputs(config, &candidate.metadata)?;

    let scratch = CaptureScratchRoot::new()?;
    let cred_a = PrivateCredentials::create(scratch.path())
        .map_err(|e| format!("Failed to create Server A private credentials: {e}"))?;
    let cred_b = PrivateCredentials::create(scratch.path())
        .map_err(|e| format!("Failed to create Server B private credentials: {e}"))?;
    let work_a = scratch.path().join("server-a");
    let work_b = scratch.path().join("server-b");
    fs::create_dir(&work_a).map_err(|e| e.to_string())?;
    fs::create_dir(&work_b).map_err(|e| e.to_string())?;

    let (port_a, port_b) = allocate_two_loopback_ports()?;
    let args_a = build_server_arguments(
        config,
        port_a,
        cred_a.backend_path(),
        false,
        candidate.bytes,
        &candidate.metadata.sha256,
    )?;
    let args_b = build_server_arguments(
        config,
        port_b,
        cred_b.backend_path(),
        true,
        candidate.bytes,
        &candidate.metadata.sha256,
    )?;

    let spec_a = ProcessSpec {
        executable: config.server_path.clone(),
        arguments: args_a,
        working_directory: work_a.clone(),
        stdout: work_a.join("stdout.log"),
        stderr: work_a.join("stderr.log"),
        memory_limit_bytes: SERVER_JOB_MEMORY_LIMIT_BYTES,
        active_process_limit: 1,
    };
    let spec_b = ProcessSpec {
        executable: config.server_path.clone(),
        arguments: args_b,
        working_directory: work_b.clone(),
        stdout: work_b.join("stdout.log"),
        stderr: work_b.join("stderr.log"),
        memory_limit_bytes: SERVER_JOB_MEMORY_LIMIT_BYTES,
        active_process_limit: 1,
    };

    let proc_a = OwnedProcess::start(&spec_a)
        .map_err(|e| format!("Failed to start Server A prism-inference-server: {e}"))?;
    let proc_b = OwnedProcess::start(&spec_b).map_err(|e| {
        let _ = proc_a.stop(SERVER_STOP_TIMEOUT);
        format!("Failed to start Server B prism-inference-server: {e}")
    })?;

    let endpoint_a = CaptureEndpoint {
        port: port_a,
        token: cred_a.backend_key(),
    };
    let endpoint_b = CaptureEndpoint {
        port: port_b,
        token: cred_b.backend_key(),
    };

    let check_servers = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if let Some(code) = proc_a.try_wait().map_err(|e| e.to_string())? {
            return Err(unexpected_server_exit_error(
                "Server A",
                code,
                &work_a.join("stderr.log"),
            ));
        }
        if let Some(code) = proc_b.try_wait().map_err(|e| e.to_string())? {
            return Err(unexpected_server_exit_error(
                "Server B",
                code,
                &work_b.join("stderr.log"),
            ));
        }
        Ok(())
    };

    let reserve_seconds = CLEANUP_RESERVE_SECONDS.min(budget_seconds / 3);
    let inference_budget = Duration::from_secs(budget_seconds.saturating_sub(reserve_seconds));
    let capture_result = capture_against_endpoints_inner(
        config,
        &candidate.metadata,
        supplement,
        output_path,
        &endpoint_a,
        &endpoint_b,
        budget_seconds,
        inference_budget,
        true,
        check_servers,
    );

    let stop_a = proc_a.stop(SERVER_STOP_TIMEOUT);
    let stop_b = proc_b.stop(SERVER_STOP_TIMEOUT);
    let lingering_a = proc_a.active_processes().unwrap_or(1);
    let lingering_b = proc_b.active_processes().unwrap_or(1);
    let lingering_count = lingering_a.saturating_add(lingering_b);
    drop(proc_a);
    drop(proc_b);

    let cred_dir_a = cred_a.directory().to_path_buf();
    let cred_dir_b = cred_b.directory().to_path_buf();
    drop(cred_a);
    drop(cred_b);
    let scratch_path = scratch.path().to_path_buf();
    drop(scratch);

    let mut receipt = capture_result?;
    stop_a.map_err(|e| format!("Failed stopping Server A Job: {e}"))?;
    stop_b.map_err(|e| format!("Failed stopping Server B Job: {e}"))?;
    if lingering_count != 0 {
        return Err(format!(
            "DR-G2 capture cleanup left {lingering_count} active server process(es)."
        ));
    }

    let cred_dir_exists_after = cred_dir_a.exists() || cred_dir_b.exists() || scratch_path.exists();
    receipt["lingeringServerCount"] = json!(lingering_count);
    receipt["credDirExistsAfter"] = json!(cred_dir_exists_after);
    Ok(receipt)
}
