//! First-run model artifacts bound to the same immutable policy as the broker.

use super::{Request, external};
#[cfg(all(windows, feature = "linalg"))]
mod automatic_edit;
use bonsai_cpu_policy::DaisyRoseLoraArtifact;
use serde::Serialize;
#[cfg(test)]
use serde_json::{Value, json};
use std::{
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::Mutex,
};

pub(super) struct ModelArtifact {
    pub(super) path: PathBuf,
    pub(super) bytes: u64,
    pub(super) sha256: String,
    pub(super) url: String,
}

pub(super) fn select_model_artifact(request: &Request) -> crate::Result<ModelArtifact> {
    if let Some(variant) = request.nariq_variant {
        let selected = bonsai_cpu_policy::nariq_model_artifact(&request.data_directory, variant)?;
        return Ok(ModelArtifact {
            path: selected.path,
            bytes: selected.bytes,
            sha256: selected.sha256,
            url: selected.url,
        });
    }
    let variant = request
        .effective_bonsai25_variant()
        .ok_or("Missing native model selection.")?;
    let selected = bonsai_cpu_policy::bonsai25_model_artifact(&request.data_directory, variant)?;
    Ok(ModelArtifact {
        path: selected.path,
        bytes: selected.bytes,
        sha256: selected.sha256,
        url: selected.url,
    })
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct SetupProgress<'a> {
    schema_version: u8,
    stage: &'a str,
    message: &'a str,
    kind: &'a str,
    activity: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact_path: Option<&'a Path>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expected_bytes: Option<u64>,
}

static SETUP_PROGRESS_WRITE_LOCK: Mutex<()> = Mutex::new(());

pub(super) fn write_setup_progress(
    working: &Path,
    stage: &str,
    message: &str,
    kind: &str,
    activity: &str,
    artifact: Option<(&Path, u64)>,
) -> crate::Result<()> {
    let _write_guard = SETUP_PROGRESS_WRITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    external(working)?;
    let path = working.join("chat-setup-progress.json");
    if let Ok(metadata) = fs::symlink_metadata(&path)
        && (metadata.file_type().is_symlink()
            || bonsai_artifacts::is_redirect(&metadata)
            || metadata.is_dir())
    {
        return Err("Setup progress path must be a regular file.".into());
    }
    let temporary = working.join(format!(
        ".chat-setup-progress-{}.json",
        crate::startup_process::unique()
    ));
    let mut temp_guard = crate::fs_guard::TempFileGuard::new(temporary.clone());
    let (artifact_path, expected_bytes) = match artifact {
        Some((artifact_path, expected_bytes)) => (Some(artifact_path), Some(expected_bytes)),
        None => (None, None),
    };
    let report = SetupProgress {
        schema_version: 2,
        stage,
        message,
        kind,
        activity,
        artifact_path,
        expected_bytes,
    };
    let encoded = serde_json::to_vec(&report).map_err(|error| error.to_string())?;
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("Cannot write setup progress: {error}"))?;
    output
        .write_all(&encoded)
        .map_err(|error| format!("Cannot write setup progress: {error}"))?;
    drop(output);
    crate::fs_guard::rename_with_retry(&temporary, &path)
        .map_err(|error| format!("Cannot publish setup progress: {error}"))?;
    temp_guard.disarm();
    Ok(())
}

fn check_model_setup_disk_space(
    data: &Path,
    model: &ModelArtifact,
    model_exists: bool,
) -> crate::Result<()> {
    if model_exists {
        return Ok(());
    }
    #[cfg(windows)]
    {
        if model.path.file_name().is_none() {
            return Err("Missing model filename.".into());
        }
        let partial = model.path.with_added_extension("partial");
        external(&partial)?;
        let downloaded = fs::symlink_metadata(&partial)
            .ok()
            .filter(|metadata| metadata.is_file() && !bonsai_artifacts::is_redirect(metadata))
            .map_or(0, |metadata| metadata.len().min(model.bytes));
        let needed = model
            .bytes
            .saturating_sub(downloaded)
            .saturating_add(256 * 1024 * 1024);
        let available = bonsai_windows_process::available_disk_bytes(data).map_err(|error| {
            format!(
                "Bonsai could not check free storage in {}: {error}",
                data.display()
            )
        })?;
        if available < needed {
            return Err(format!(
                "Bonsai needs at least {} MiB of free storage in {} for model setup; {} MiB is available. Free space, then select Retry setup.",
                needed.div_ceil(1024 * 1024),
                data.display(),
                available / (1024 * 1024),
            ));
        }
    }
    #[cfg(not(windows))]
    let _ = (data, model);
    Ok(())
}

// Availability describes this selected model, not a persistent first-launch receipt.
pub(super) fn model_setup_kind(request: &Request) -> crate::Result<&'static str> {
    let selected = select_model_artifact(request)?;
    Ok(if selected.path.exists() {
        "existing"
    } else {
        "first-run"
    })
}

fn reuse_or_download_artifact(
    url: &str,
    path: &Path,
    bytes: u64,
    hash: &str,
    working: &Path,
    mut receive: impl FnMut(&str, &Path, u64, &str, &Path) -> crate::Result<()>,
) -> crate::Result<()> {
    // Cached files with exact locked byte length are cryptographically hashed
    // and bound via `KIND_VERIFIED_SECTION` immediately by `bonsai-broker`;
    // skipping Pass-1 single-threaded SHA-256 removes ~7.9 GiB of cold-start I/O,
    // while missing or size-mismatched files fall through to verified repair.
    if crate::startup_download::verify_length(path, bytes).is_ok() {
        return Ok(());
    }
    receive(url, path, bytes, hash, working)
}

pub(super) fn prepare_model_artifacts(request: &Request, working: &Path) -> crate::Result<()> {
    crate::startup_cancel::checkpoint()?;
    let selected = select_model_artifact(request)?;
    let daisyrose = selected_hosted_daisyrose(request, &selected.sha256)?;
    prepare_resolved_model_artifacts(request, working, &selected, daisyrose.as_ref())?;
    #[cfg(all(windows, feature = "linalg"))]
    {
        crate::startup_cancel::checkpoint()?;
        // Optional local optimization. The broker independently checks the
        // cache and can still use the verified unedited parent or base.
        if automatic_edit::prepare(request, &selected.sha256).is_err() {
            let _ = std::io::stderr().write_all(
                b"Could not prepare the local DaisyRose edit. Using normal adapter discovery.\n",
            );
        }
    }
    crate::startup_cancel::checkpoint()
}

fn selected_hosted_daisyrose(
    request: &Request,
    model_sha256: &str,
) -> crate::Result<Option<DaisyRoseLoraArtifact>> {
    if request.no_daisyrose_lora || request.daisyrose_lora.is_some() {
        return Ok(None);
    }
    Ok(
        DaisyRoseLoraArtifact::pinned_for_base_sha256(&request.data_directory, model_sha256)?
            .filter(|artifact| artifact.default_enabled && artifact.has_remote_source()),
    )
}

fn prepare_resolved_model_artifacts(
    request: &Request,
    working: &Path,
    selected: &ModelArtifact,
    daisyrose: Option<&DaisyRoseLoraArtifact>,
) -> crate::Result<()> {
    let model_exists = selected.path.exists();
    let kind = if model_exists {
        "existing"
    } else {
        "first-run"
    };
    let mmproj = request
        .requests_vision()
        .then(|| {
            bonsai_cpu_policy::vision_projector_artifact(
                &request.data_directory,
                request.resolved_vision_projector()?,
            )
        })
        .transpose()?;
    let residual_direction = (!request.no_residual_direction
        && request.residual_direction.is_none())
    .then(|| bonsai_cpu_policy::pinned_residual_projection_artifact(&request.data_directory))
    .transpose()?;
    prepare_weights_with(
        request,
        working,
        selected,
        model_exists,
        kind,
        mmproj.as_ref(),
        daisyrose,
        residual_direction.as_ref(),
        |url, path, bytes, hash, working| {
            if let Some(artifact) = daisyrose.filter(|artifact| artifact.path == path) {
                return crate::provision::repair_daisyrose(
                    artifact,
                    working,
                    crate::startup_download::DEFAULT_DOWNLOAD_ALLOWANCE,
                    &mut |activity| {
                        write_artifact_progress(
                            working,
                            "daisyrose-lora",
                            kind,
                            path,
                            bytes,
                            activity,
                        )
                    },
                );
            }
            let stage = if path == selected.path {
                "model"
            } else if mmproj
                .as_ref()
                .is_some_and(|artifact| artifact.path == path)
            {
                "mmproj"
            } else if residual_direction
                .as_ref()
                .is_some_and(|artifact| artifact.path == path)
            {
                "residual-direction"
            } else {
                "adapter"
            };
            let receive = |u: &str, p: &Path, b, h: &str, w: &Path| {
                crate::startup_download::receive_repair_observed(u, p, b, h, w, &mut |activity| {
                    write_artifact_progress(working, stage, kind, p, b, activity)
                })
            };
            reuse_or_download_artifact(url, path, bytes, hash, working, receive)
        },
    )
}

#[cfg(test)]
fn prepare_weights(
    request: &Request,
    working: &Path,
    receive: impl FnMut(&str, &Path, u64, &str, &Path) -> crate::Result<()>,
) -> crate::Result<()> {
    prepare_weights_with_zwz2_support(
        request,
        working,
        crate::chat_launch::pinned_prism_version_supports_v0_1_55(),
        receive,
    )
}

#[cfg(test)]
fn prepare_weights_with_zwz2_support(
    request: &Request,
    working: &Path,
    zwz2_supported: bool,
    receive: impl FnMut(&str, &Path, u64, &str, &Path) -> crate::Result<()>,
) -> crate::Result<()> {
    let selected = select_model_artifact(request)?;
    let model_exists = selected.path.exists();
    let kind = if model_exists {
        "existing"
    } else {
        "first-run"
    };
    let mmproj = request
        .requests_vision()
        .then(|| {
            bonsai_cpu_policy::vision_projector_artifact(
                &request.data_directory,
                request.resolved_vision_projector_with(zwz2_supported)?,
            )
        })
        .transpose()?;
    let daisyrose = selected_hosted_daisyrose(request, &selected.sha256)?;
    let residual_direction = (!request.no_residual_direction
        && request.residual_direction.is_none())
    .then(|| bonsai_cpu_policy::pinned_residual_projection_artifact(&request.data_directory))
    .transpose()?;
    prepare_weights_with(
        request,
        working,
        &selected,
        model_exists,
        kind,
        mmproj.as_ref(),
        daisyrose.as_ref(),
        residual_direction.as_ref(),
        receive,
    )
}

fn emit_checking_status_unless_cached(
    working: &Path,
    stage: &str,
    message: &str,
    kind: &str,
    path: &Path,
    bytes: u64,
) -> crate::Result<()> {
    if kind == "existing" && crate::startup_download::verify_length(path, bytes).is_ok() {
        return Ok(());
    }
    write_setup_progress(
        working,
        stage,
        message,
        kind,
        "checking",
        Some((path, bytes)),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares pre-resolved model, existence, kind, mmproj, and daisyrose state from prepare without reparsing."
)]
fn prepare_weights_with(
    request: &Request,
    working: &Path,
    selected: &ModelArtifact,
    model_exists: bool,
    kind: &str,
    mmproj: Option<&bonsai_cpu_policy::MmprojArtifact>,
    daisyrose: Option<&DaisyRoseLoraArtifact>,
    residual_direction: Option<&bonsai_cpu_policy::ResidualProjectionArtifact>,
    mut receive: impl FnMut(&str, &Path, u64, &str, &Path) -> crate::Result<()>,
) -> crate::Result<()> {
    check_model_setup_disk_space(&request.data_directory, selected, model_exists)?;
    emit_checking_status_unless_cached(
        working,
        "model",
        "Checking model files…",
        kind,
        &selected.path,
        selected.bytes,
    )?;
    receive(&selected.url, &selected.path, selected.bytes, &selected.sha256, working)
        .map_err(|error| format!("Model setup failed at {}: {error}. Check the internet connection, free storage and folder permissions, then select Retry setup. Partial downloads are kept for resume.", selected.path.display()))?;
    if let Some(mmproj) = mmproj {
        emit_checking_status_unless_cached(
            working,
            "mmproj",
            "Checking vision projector files…",
            kind,
            &mmproj.path,
            mmproj.bytes,
        )?;
        receive(&mmproj.url, &mmproj.path, mmproj.bytes, &mmproj.sha256, working)
            .map_err(|error| format!("Vision projector setup failed at {}: {error}. Check the internet connection, free storage and folder permissions, then select Retry setup.", mmproj.path.display()))?;
    }
    if let Some(daisyrose) = daisyrose.filter(|artifact| {
        artifact.default_enabled
            && artifact.has_remote_source()
            && artifact.base_model_sha256 == selected.sha256
            && !request.no_daisyrose_lora
            && request.daisyrose_lora.is_none()
    }) {
        emit_checking_status_unless_cached(
            working,
            "daisyrose-lora",
            "Checking DaisyRose adapter files…",
            kind,
            &daisyrose.path,
            daisyrose.bytes,
        )?;
        receive(
            &daisyrose.url,
            &daisyrose.path,
            daisyrose.bytes,
            &daisyrose.sha256,
            working,
        )
        .map_err(|error| {
            format!(
                "DaisyRose adapter setup failed at {}: {error}. Check the internet connection, free storage and folder permissions, then select Retry setup. To use the base model alone, relaunch with --no-daisyrose-lora.",
                daisyrose.path.display()
            )
        })?;
    }
    if let Some(direction) = residual_direction
        .filter(|_| !request.no_residual_direction && request.residual_direction.is_none())
    {
        emit_checking_status_unless_cached(
            working,
            "residual-direction",
            "Checking Orca direction file…",
            kind,
            &direction.path,
            direction.bytes,
        )?;
        receive(
            &direction.url,
            &direction.path,
            direction.bytes,
            &direction.sha256,
            working,
        )
        .map_err(|error| {
            format!(
                "Orca direction setup failed at {}: {error}. Check the internet connection, free storage and folder permissions, then select Retry setup.",
                direction.path.display()
            )
        })?;
    }
    write_setup_progress(
        working,
        "ready",
        "Starting your local model\u{2026}",
        kind,
        "ready",
        None,
    )
}

pub(super) fn write_runtime_progress(
    working: &Path,
    kind: &str,
    phase: crate::startup_download::RepairActivity,
    artifact: Option<(&Path, u64)>,
) -> crate::Result<()> {
    use crate::startup_download::RepairActivity;
    let (activity, message) = match phase {
        RepairActivity::VerifyingExisting => ("verifying", "Checking local runtime files\u{2026}"),
        RepairActivity::Downloading { offset: 0 } => {
            ("downloading", "Downloading the runtime\u{2026}")
        }
        RepairActivity::Downloading { .. } => ("downloading", "Resuming runtime download\u{2026}"),
        RepairActivity::VerifyingDownloaded => {
            ("verifying", "Verifying the downloaded runtime\u{2026}")
        }
        RepairActivity::Publishing => ("preparing", "Preparing the runtime\u{2026}"),
    };
    write_setup_progress(working, "runtime", message, kind, activity, artifact)
}

fn write_artifact_progress(
    working: &Path,
    stage: &str,
    kind: &str,
    path: &Path,
    bytes: u64,
    phase: crate::startup_download::RepairActivity,
) -> crate::Result<()> {
    use crate::startup_download::RepairActivity;
    let name = match stage {
        "model" => "model",
        "mmproj" => "vision projector",
        "daisyrose-lora" => "DaisyRose adapter",
        "residual-direction" => "Orca direction file",
        _ => "model adapter",
    };
    let (activity, message) = match phase {
        RepairActivity::VerifyingExisting if path.exists() => {
            ("verifying", format!("Verifying local {name}…"))
        }
        RepairActivity::VerifyingExisting => ("checking", format!("Checking {name} files…")),
        RepairActivity::Downloading { offset: 0 } => {
            ("downloading", format!("Downloading {name}…"))
        }
        RepairActivity::Downloading { .. } => ("downloading", format!("Resuming {name} download…")),
        RepairActivity::VerifyingDownloaded => {
            ("verifying", format!("Verifying downloaded {name}…"))
        }
        RepairActivity::Publishing => ("preparing", format!("Preparing verified {name}…")),
    };
    write_setup_progress(
        working,
        stage,
        &message,
        kind,
        activity,
        Some((path, bytes)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_launch::SpeculationType;

    #[test]
    fn setup_model_identity_defaults_to_bonsai25_pq2() -> crate::Result<()> {
        let data = std::env::temp_dir().join("Bonsai-setup-model-pin-only");
        let request: Request = serde_json::from_value(json!({
            "DataDirectory":data,"RepositoryRoot":data.join("source"),
        }))
        .map_err(|error| error.to_string())?;
        let variant = bonsai_cpu_policy::Bonsai25Variant::Pq2;
        let selected = select_model_artifact(&request)?;
        let pinned = bonsai_cpu_policy::bonsai25_model_artifact(&data, variant)?;
        assert_eq!(selected.path, pinned.path);
        assert_eq!(selected.bytes, pinned.bytes);
        assert_eq!(selected.sha256, pinned.sha256);
        assert_eq!(selected.url, pinned.url);
        Ok(())
    }

    #[test]
    fn automatic_weight_setup_downloads_only_selected_pins_and_stops_at_first_failure()
    -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-SetupDownloads-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let request = || {
            serde_json::from_value::<Request>(json!({
                "DataDirectory":data,"RepositoryRoot":working.join("source"),"NativeEngine":true,
                "NoDaisyRoseLora":true,
            }))
            .map_err(|error| error.to_string())
        };
        // A tiny placeholder keeps this pure callback control independent of
        // the owner's free storage; no model bytes or network are consumed.
        let selected = select_model_artifact(&request()?)?;
        fs::create_dir_all(selected.path.parent().ok_or("Missing parent.")?)
            .map_err(|error| error.to_string())?;
        fs::write(&selected.path, b"intentionally invalid model-free fixture")
            .map_err(|error| error.to_string())?;
        for (spec_type, no_mmproj, expect_mmproj) in [
            (None, false, true),
            (None, true, false),
            (Some(SpeculationType::None), false, true),
            (Some(SpeculationType::None), true, false),
            (
                Some(SpeculationType::Suffix),
                false,
                crate::chat_launch::pinned_prism_version_supports_v0_1_50(),
            ),
            (Some(SpeculationType::Suffix), true, false),
        ] {
            let mut request = request()?;
            request.spec_type = spec_type;
            request.cpu_prefill_tokens = (spec_type == Some(SpeculationType::Suffix)).then_some(16);
            request.no_mmproj = no_mmproj;
            request.validate_native_runtime(None)?;
            let mut received = Vec::new();
            prepare_weights(&request, &working, |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            })?;
            let expected_dir = bonsai_cpu_policy::pinned_residual_projection_artifact(&data)?;
            let expected_count = 2 + usize::from(expect_mmproj);
            assert_eq!(received.len(), expected_count);
            assert_eq!(received[0].1, selected.path);
            assert_eq!(received[0].2, selected.bytes);
            assert_eq!(received[0].3, selected.sha256);
            if expect_mmproj {
                let expected = bonsai_cpu_policy::vision_projector_artifact(
                    &data,
                    request.resolved_vision_projector()?,
                )?;
                assert_eq!(received[1].1, expected.path);
                assert_eq!(received[1].2, expected.bytes);
                assert_eq!(received[1].3, expected.sha256);
                assert_eq!(received[1].0, expected.url);
                assert_eq!(received[2].1, expected_dir.path);
                assert_eq!(received[2].2, expected_dir.bytes);
                assert_eq!(received[2].3, expected_dir.sha256);
            } else {
                assert_eq!(received[1].1, expected_dir.path);
                assert_eq!(received[1].2, expected_dir.bytes);
                assert_eq!(received[1].3, expected_dir.sha256);
            }
        }
        let mut count = 0;
        let error = prepare_weights(&request()?, &working, |_, _, _, _, _| {
            count += 1;
            Err("Synthetic interrupted download".into())
        })
        .err()
        .ok_or("Download failure was ignored.")?;
        assert!(error.contains("Synthetic interrupted download"));
        assert_eq!(count, 1);
        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn automatic_weight_setup_handles_promoted_daisyrose_opt_in_and_opt_out() -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-SetupDaisyRose-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let mut request: Request = serde_json::from_value(json!({
            "DataDirectory": data,
            "RepositoryRoot": working.join("source"),
            "NativeEngine": true,
            "NoMmproj": true,
        }))
        .map_err(|error| error.to_string())?;
        let selected = select_model_artifact(&request)?;
        fs::create_dir_all(selected.path.parent().ok_or("Missing parent.")?)
            .map_err(|error| error.to_string())?;
        fs::write(&selected.path, b"model-free placeholder").map_err(|error| error.to_string())?;

        // Source-less compiles skip an automatic adapter transfer. Hosted default
        // compiles plan it before the independent Orca direction.
        let expected_dir = bonsai_cpu_policy::pinned_residual_projection_artifact(&data)?;
        let compiled = bonsai_cpu_policy::parse_daisyrose_lora_lock(include_str!(
            "../../../../config/daisyrose-lora.lock.json"
        ))?;
        let mut expected_paths = vec![selected.path.clone()];
        if compiled.default_enabled && compiled.base_model_sha256 == selected.sha256 {
            let source = compiled
                .source
                .ok_or("Hosted DaisyRose default has no source.")?;
            expected_paths.push(
                data.join("adapters")
                    .join(source.revision)
                    .join(source.filename),
            );
        }
        let mut default_received = Vec::new();
        prepare_weights(&request, &working, |_url, path, _bytes, _hash, _| {
            default_received.push(path.to_owned());
            Ok(())
        })?;
        assert_eq!(default_received.pop(), Some(expected_dir.path));
        assert_eq!(default_received, expected_paths);

        request.no_residual_direction = true;
        default_received.clear();
        prepare_weights(&request, &working, |_url, path, _bytes, _hash, _| {
            default_received.push(path.to_owned());
            Ok(())
        })?;
        assert_eq!(default_received, expected_paths);
        request.no_residual_direction = false;

        let lock = json!({
            "schemaVersion": 1,
            "envelope": "npu-friendly",
            "dtype": "f16",
            "maxRank": 16,
            "targetCount": 128,
            "bytes": 67_108_864_u64,
            "sha256": "a".repeat(64),
            "baseModelSha256": bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256(),
            "source": {
                "host": "huggingface",
                "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "path": "gguf/daisyrose.gguf",
                "filename": "daisyrose.gguf",
                "url": "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/gguf/daisyrose.gguf",
                "license": "Apache-2.0"
            },
            "defaultEnabled": true,
            "defaultScaleTenths": 10
        });
        let promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact::for_bonsai25_lock(
            &data,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
            &lock.to_string(),
        )?;

        // Promoted default downloads DaisyRose after model when enabled.
        let mut received = Vec::new();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            Some(&promoted),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        assert_eq!(received.len(), 2);
        assert_eq!(received[1].0, promoted.url);
        assert_eq!(received[1].1, promoted.path);
        assert_eq!(received[1].2, promoted.bytes);
        assert_eq!(received[1].3, promoted.sha256);

        // Local-only DaisyRose (no remote URL) and foreign-base locks skip download cleanly.
        let mut local_only = promoted.clone();
        local_only.url.clear();
        received.clear();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            Some(&local_only),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        assert_eq!(received.len(), 1);

        let mut foreign_base = promoted.clone();
        foreign_base.base_model_sha256 =
            "5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5".into();
        received.clear();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            Some(&foreign_base),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        assert_eq!(received.len(), 1);

        // NoDaisyRoseLora skips automatic DaisyRose download.
        request.no_daisyrose_lora = true;
        received.clear();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            Some(&promoted),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        assert_eq!(received.len(), 1);

        // Explicit --daisyrose-lora override skips automatic pinned download too.
        request.no_daisyrose_lora = false;
        request.daisyrose_lora = Some(data.join("explicit-daisy.gguf"));
        received.clear();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            Some(&promoted),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        assert_eq!(received.len(), 1);

        // Download failure on DaisyRose stops setup cleanly.
        request.daisyrose_lora = None;
        let err = prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            Some(&promoted),
            None,
            |_, path, _, _, _| {
                if path == promoted.path {
                    Err("Synthetic DaisyRose failure".into())
                } else {
                    Ok(())
                }
            },
        )
        .err()
        .ok_or("Expected DaisyRose setup failure.")?;
        assert!(err.contains("DaisyRose adapter setup failed"));
        assert!(err.contains("--no-daisyrose-lora"));

        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[cfg(windows)]
    #[test]
    fn hosted_daisyrose_setup_verifies_staged_bytes_before_first_run_and_retry() -> crate::Result<()>
    {
        use sha2::{Digest as _, Sha256};

        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SetupHostedDaisyRose")?;
        let working = scratch.path();
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let request: Request = serde_json::from_value(json!({
            "DataDirectory": data,
            "RepositoryRoot": working.join("source"),
            "NativeEngine": true,
            "Bonsai25Variant": "pq2",
            "NoMmproj": true,
            "NoResidualDirection": true,
        }))
        .map_err(|error| error.to_string())?;
        let model_bytes = b"synthetic model";
        let selected = ModelArtifact {
            path: data.join("model.gguf"),
            bytes: u64::try_from(model_bytes.len()).map_err(|error| error.to_string())?,
            sha256: const_hex::encode(Sha256::digest(model_bytes)),
            url: "https://offline.invalid/model.gguf".into(),
        };
        fs::write(selected.path.with_added_extension("partial"), model_bytes)
            .map_err(|error| error.to_string())?;

        let adapter_bytes = crate::provision::build_synthetic_lora_gguf("blk.0.ffn_down.weight", 4);
        let mut promoted = DaisyRoseLoraArtifact {
            path: data.join("adapter.gguf"),
            bytes: u64::try_from(adapter_bytes.len()).map_err(|error| error.to_string())?,
            sha256: const_hex::encode(Sha256::digest(&adapter_bytes)),
            base_model_sha256: selected.sha256.clone(),
            envelope: "npu-friendly".into(),
            dtype: "f16".into(),
            max_rank: 4,
            target_count: 2,
            repository: "fixture/daisyrose".into(),
            revision: "1".repeat(40),
            release: None,
            filename: "adapter.gguf".into(),
            url: "https://offline.invalid/adapter.gguf".into(),
            default_enabled: true,
            default_scale_tenths: Some(10),
        };
        let partial = promoted.path.with_added_extension("partial");
        fs::write(&partial, &adapter_bytes).map_err(|error| error.to_string())?;

        let read_progress = || -> crate::Result<Value> {
            let bytes = fs::read(working.join("chat-setup-progress.json"))
                .map_err(|error| error.to_string())?;
            serde_json::from_slice(&bytes).map_err(|error| error.to_string())
        };
        let prepare = |artifact: &DaisyRoseLoraArtifact| {
            prepare_resolved_model_artifacts(&request, working, &selected, Some(artifact))
        };

        let error = prepare(&promoted)
            .err()
            .ok_or("Unverified DaisyRose was published.")?;
        assert!(error.contains("metadata disagrees"));
        let progress = read_progress()?;
        assert_eq!(progress["Kind"], "first-run");
        assert_eq!(progress["Stage"], "daisyrose-lora");
        assert_eq!(progress["Activity"], "verifying");
        assert!(!promoted.path.exists());
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            adapter_bytes
        );
        assert_eq!(
            fs::read(&selected.path).map_err(|error| error.to_string())?,
            model_bytes
        );

        let corrupt = vec![0; adapter_bytes.len()];
        fs::write(&promoted.path, &corrupt).map_err(|error| error.to_string())?;
        assert!(prepare(&promoted).is_err_and(|error| error.contains("metadata disagrees")));
        assert_eq!(
            fs::read(&promoted.path).map_err(|error| error.to_string())?,
            corrupt
        );
        assert_eq!(
            fs::read(&partial).map_err(|error| error.to_string())?,
            adapter_bytes
        );

        promoted.target_count = 1;
        prepare(&promoted)?;
        let progress = read_progress()?;
        assert_eq!(progress["Kind"], "existing");
        assert_eq!(progress["Stage"], "ready");
        assert_eq!(
            fs::read(&promoted.path).map_err(|error| error.to_string())?,
            adapter_bytes
        );
        assert!(!partial.exists());

        fs::write(&partial, b"obsolete staged prefix").map_err(|error| error.to_string())?;
        prepare(&promoted)?;
        assert!(!partial.exists());
        assert_eq!(
            fs::read(&promoted.path).map_err(|error| error.to_string())?,
            adapter_bytes
        );
        Ok(())
    }

    #[test]
    fn nariq_setup_downloads_model_skips_abliterate_and_mmproj_and_keeps_daisyrose()
    -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-SetupNariQ-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let request: Request = serde_json::from_value(json!({
            "DataDirectory": data,
            "RepositoryRoot": working.join("source"),
            "NativeEngine": true,
            "NariqVariant": "2.5bpw",
        }))
        .map_err(|error| error.to_string())?;
        let selected = select_model_artifact(&request)?;
        let pinned_nariq = bonsai_cpu_policy::nariq_model_artifact(
            &data,
            bonsai_cpu_policy::NariqVariant::Bpw2_5,
        )?;
        assert_eq!(selected.path, pinned_nariq.path);
        assert_eq!(selected.bytes, pinned_nariq.bytes);
        assert_eq!(selected.sha256, pinned_nariq.sha256);
        assert_eq!(selected.url, pinned_nariq.url);

        let daisy_lock = json!({
            "schemaVersion": 1,
            "envelope": "npu-friendly",
            "dtype": "f16",
            "maxRank": 16,
            "targetCount": 128,
            "bytes": 67_108_864_u64,
            "sha256": "a".repeat(64),
            "baseModelSha256": bonsai_cpu_policy::NariqVariant::Bpw2_5.sha256(),
            "source": {
                "host": "huggingface",
                "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "path": "gguf/daisyrose.gguf",
                "filename": "daisyrose.gguf",
                "url": "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/gguf/daisyrose.gguf",
                "license": "Apache-2.0"
            },
            "defaultEnabled": true,
            "defaultScaleTenths": 10
        });
        let promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact::for_nariq_lock(
            &data,
            bonsai_cpu_policy::NariqVariant::Bpw2_5,
            &daisy_lock.to_string(),
        )?;
        let mut received = Vec::new();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            false,
            "first-run",
            None,
            Some(&promoted),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].0, pinned_nariq.url);
        assert_eq!(received[0].1, pinned_nariq.path);
        assert_eq!(received[0].2, pinned_nariq.bytes);
        assert_eq!(received[0].3, pinned_nariq.sha256);
        assert_eq!(received[1].0, promoted.url);
        assert_eq!(received[1].1, promoted.path);

        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn bonsai25_setup_downloads_model_and_mmproj_and_skips_pq2_daisyrose() -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-SetupBonsai25-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let request: Request = serde_json::from_value(json!({
            "DataDirectory": data,
            "RepositoryRoot": working.join("source"),
            "NativeEngine": true,
            "Bonsai25Variant": "ptq1",
        }))
        .map_err(|error| error.to_string())?;
        let selected = select_model_artifact(&request)?;
        let pinned_b25 = bonsai_cpu_policy::bonsai25_model_artifact(
            &data,
            bonsai_cpu_policy::Bonsai25Variant::Ptq1,
        )?;
        assert_eq!(selected.path, pinned_b25.path);
        assert_eq!(selected.bytes, pinned_b25.bytes);
        assert_eq!(selected.sha256, pinned_b25.sha256);
        assert_eq!(selected.url, pinned_b25.url);

        let daisy_lock = json!({
            "schemaVersion": 1,
            "envelope": "npu-friendly",
            "dtype": "f16",
            "maxRank": 16,
            "targetCount": 128,
            "bytes": 67_108_864_u64,
            "sha256": "a".repeat(64),
            "baseModelSha256": "5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5",
            "source": {
                "host": "huggingface",
                "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "path": "gguf/daisyrose.gguf",
                "filename": "daisyrose.gguf",
                "url": "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/gguf/daisyrose.gguf",
                "license": "Apache-2.0"
            },
            "defaultEnabled": true,
            "defaultScaleTenths": 10
        });
        let promoted =
            bonsai_cpu_policy::daisyrose_lora_artifact_from_lock(&data, &daisy_lock.to_string())?;
        let mmproj = bonsai_cpu_policy::bonsai25_mmproj_artifact(&data)?;
        let mut received = Vec::new();
        prepare_weights_with(
            &request,
            &working,
            &selected,
            false,
            "first-run",
            Some(&mmproj),
            Some(&promoted),
            None,
            |url, path, bytes, hash, _| {
                received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
                Ok(())
            },
        )?;
        // Bonsai 2.5 downloads model + mmproj (foreign DaisyRose skipped).
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].1, pinned_b25.path);
        assert_eq!(received[1].1, mmproj.path);

        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn prepare_cached_or_receive_skips_exact_length_and_falls_back_on_missing_or_mismatch()
    -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-SetupCachedLength-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let artifact = working.join("cached.gguf");

        let mut repairs = 0_usize;
        reuse_or_download_artifact(
            "https://huggingface.co/example/resolve/main/cached.gguf",
            &artifact,
            5,
            &"a".repeat(64),
            &working,
            |_, _, _, _, _| {
                repairs += 1;
                Ok(())
            },
        )?;
        assert_eq!(
            repairs, 1,
            "missing file must enter verified receive/repair"
        );

        fs::write(&artifact, b"hello").map_err(|error| error.to_string())?;
        reuse_or_download_artifact(
            "https://huggingface.co/example/resolve/main/cached.gguf",
            &artifact,
            5,
            &"a".repeat(64),
            &working,
            |_, _, _, _, _| {
                repairs += 1;
                Ok(())
            },
        )?;
        assert_eq!(
            repairs, 1,
            "exact-length cached file must skip redundant Pass-1 SHA-256/repair"
        );

        fs::write(&artifact, b"hell").map_err(|error| error.to_string())?;
        reuse_or_download_artifact(
            "https://huggingface.co/example/resolve/main/cached.gguf",
            &artifact,
            5,
            &"a".repeat(64),
            &working,
            |_, _, _, _, _| {
                repairs += 1;
                Ok(())
            },
        )?;
        assert_eq!(
            repairs, 2,
            "1-byte length mismatch must enter verified receive/repair"
        );

        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn status_writes_expected_json_and_skips_checking_on_cached_existing_lengths()
    -> crate::Result<()> {
        let working = std::env::temp_dir().join(format!(
            "Bonsai-SetupStatusSkip-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let request: Request = serde_json::from_value(json!({
            "DataDirectory": data,
            "RepositoryRoot": working.join("source"),
            "NativeEngine": true,
            "NoMmproj": true,
        }))
        .map_err(|error| error.to_string())?;

        let cached_file = working.join("cached-model.gguf");
        fs::write(&cached_file, b"123456").map_err(|error| error.to_string())?;
        let selected = ModelArtifact {
            path: cached_file.clone(),
            bytes: 6,
            sha256: "a".repeat(64),
            url: "https://huggingface.co/example/resolve/main/cached-model.gguf".into(),
        };

        let mut received = 0_usize;
        prepare_weights_with(
            &request,
            &working,
            &selected,
            true,
            "existing",
            None,
            None,
            None,
            |_, _, _, _, _| {
                received += 1;
                Ok(())
            },
        )?;
        assert_eq!(received, 1);
        let progress: Value = serde_json::from_slice(
            &fs::read(working.join("chat-setup-progress.json"))
                .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        assert_eq!(progress["SchemaVersion"], 2);
        assert_eq!(progress["Stage"], "ready");
        assert_eq!(progress["Kind"], "existing");
        assert_eq!(progress["Activity"], "ready");
        assert!(progress.get("ArtifactPath").is_none());

        write_setup_progress(
            &working,
            "model",
            "Checking model files…",
            "first-run",
            "checking",
            Some((&cached_file, 6)),
        )?;
        let with_artifact: Value = serde_json::from_slice(
            &fs::read(working.join("chat-setup-progress.json"))
                .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        assert_eq!(with_artifact["SchemaVersion"], 2);
        assert_eq!(with_artifact["ArtifactPath"], json!(cached_file));
        assert_eq!(with_artifact["ExpectedBytes"], 6);

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for index in 0..4 {
                let dir = &working;
                handles.push(scope.spawn(move || {
                    write_setup_progress(
                        dir,
                        "model",
                        &format!("Concurrent update {index}"),
                        "first-run",
                        "downloading",
                        None,
                    )
                }));
            }
            for handle in handles {
                assert!(handle.join().is_ok_and(|res| res.is_ok()));
            }
        });
        let leftover_temps = fs::read_dir(&working)
            .map_err(|error| error.to_string())?
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(".chat-setup-progress-"))
            })
            .count();
        assert_eq!(leftover_temps, 0);

        fs::remove_dir_all(working).map_err(|error| error.to_string())
    }

    #[test]
    fn vision_projector_setup_selects_bonsai_or_zwz2_artifact_and_respects_v0_1_55_gate()
    -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SetupVisionProjector")?;
        let working = scratch.path();
        let data = working.join("data");
        fs::create_dir(&data).map_err(|error| error.to_string())?;
        let mut request: Request = serde_json::from_value(json!({
            "DataDirectory": data,
            "RepositoryRoot": working.join("source"),
            "NativeEngine": true,
            "NoDaisyRoseLora": true,
            "NoResidualDirection": true,
        }))
        .map_err(|error| error.to_string())?;
        let selected = select_model_artifact(&request)?;
        fs::create_dir_all(selected.path.parent().ok_or("Missing model parent.")?)
            .map_err(|error| error.to_string())?;
        fs::write(&selected.path, b"model-free placeholder").map_err(|error| error.to_string())?;

        // Explicit zwz2 is rejected when v0.1.55 is unsupported and selects ZwZ2 when supported.
        request.vision_projector = Some(bonsai_cpu_policy::VisionProjector::Zwz2);
        let rejected =
            prepare_weights_with_zwz2_support(&request, working, false, |_, _, _, _, _| Ok(()))
                .err()
                .ok_or("Expected zwz2 to require prism-inference >= 0.1.55.")?;
        assert!(rejected.contains("0.1.55"), "{rejected}");

        let zwz2_artifact = bonsai_cpu_policy::zwz2_mmproj_artifact(&data)?;
        let mut received = Vec::new();
        prepare_weights_with_zwz2_support(&request, working, true, |url, path, bytes, hash, _| {
            received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
            Ok(())
        })?;
        assert_eq!(received.len(), 2);
        assert_eq!(received[1].0, zwz2_artifact.url);
        assert_eq!(received[1].1, zwz2_artifact.path);
        assert_eq!(received[1].2, zwz2_artifact.bytes);
        assert_eq!(received[1].3, zwz2_artifact.sha256);

        // Explicit bonsai always selects the Bonsai 2.5 projector.
        request.vision_projector = Some(bonsai_cpu_policy::VisionProjector::Bonsai);
        let bonsai_artifact = bonsai_cpu_policy::bonsai25_mmproj_artifact(&data)?;
        received.clear();
        prepare_weights_with_zwz2_support(&request, working, true, |url, path, bytes, hash, _| {
            received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
            Ok(())
        })?;
        assert_eq!(received.len(), 2);
        assert_eq!(received[1].0, bonsai_artifact.url);
        assert_eq!(received[1].1, bonsai_artifact.path);
        assert_eq!(received[1].2, bonsai_artifact.bytes);
        assert_eq!(received[1].3, bonsai_artifact.sha256);

        // Omitted VisionProjector follows effective_default_vision_projector.
        request.vision_projector = None;
        let expected_default = bonsai_cpu_policy::vision_projector_artifact(
            &data,
            bonsai_cpu_policy::chat_startup::effective_default_vision_projector(true)?,
        )?;
        received.clear();
        prepare_weights_with_zwz2_support(&request, working, true, |url, path, bytes, hash, _| {
            received.push((url.to_owned(), path.to_owned(), bytes, hash.to_owned()));
            Ok(())
        })?;
        assert_eq!(received.len(), 2);
        assert_eq!(received[1].1, expected_default.path);
        assert_eq!(received[1].2, expected_default.bytes);
        assert_eq!(received[1].3, expected_default.sha256);

        Ok(())
    }
}
