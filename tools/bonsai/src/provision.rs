//! Explicit locked-artifact provisioning without a PowerShell implementation.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};

use bonsai_artifacts::{is_redirect, open_locked_file, validate_external_path};
use bonsai_cpu_policy::DaisyRoseLoraArtifact;
use serde::Deserialize;
use serde_json::{Value, json};
use zip::ZipArchive;

use crate::PRISM_INFERENCE_LOCK as INFERENCE;
use crate::identity::is_lower_hex;
use crate::startup_download::RepairActivity;

const REFERENCE: &str = include_str!("../../../config/runtime.lock.json");
const ADAPTER: &str = include_str!("../../../config/swift-lora.lock.json");
const MAX_LOCK_BYTES: u64 = 1024 * 1024;

fn validate_daisyrose_contents(
    file: &mut File,
    selected: &DaisyRoseLoraArtifact,
) -> crate::Result<()> {
    #[cfg(not(windows))]
    let _ = (file, selected);
    #[cfg(windows)]
    {
        use bonsai_artifacts::lora_adapter::{MultiRankEnvelope, matches_multi_rank_lora_metadata};

        let envelope = match selected.envelope.as_str() {
            "npu-friendly" => MultiRankEnvelope::NpuFriendly,
            "full-matrix" => MultiRankEnvelope::FullMatrix,
            _ => return Err("Unsupported DaisyRose lock envelope.".into()),
        };
        let matches = matches_multi_rank_lora_metadata(
            file,
            selected.bytes,
            selected.max_rank,
            selected.target_count,
            &selected.dtype,
            envelope,
        )
        .map_err(|error| format!("DaisyRose GGUF verification failed ({error:?})."))?;
        if !matches {
            return Err(
                "DaisyRose GGUF metadata disagrees with the supplied lock identity.".into(),
            );
        }
    }
    crate::startup_cancel::checkpoint()
}

pub(crate) fn repair_daisyrose(
    selected: &DaisyRoseLoraArtifact,
    working: &Path,
    timeout: std::time::Duration,
    observe: &mut (impl FnMut(RepairActivity) -> crate::Result<()> + ?Sized),
) -> crate::Result<()> {
    crate::startup_download::receive_repair_observed_with_timeout(
        &selected.url,
        &selected.path,
        selected.bytes,
        &selected.sha256,
        working,
        timeout,
        observe,
        |_, _| {},
        |file| validate_daisyrose_contents(file, selected),
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    operation: Operation,
    data_directory: PathBuf,
    lock_path: Option<PathBuf>,
    source_path: Option<PathBuf>,
    working_directory: Option<PathBuf>,
    #[serde(default)]
    verify_only: bool,
    #[serde(default)]
    include_capabilities: bool,
    #[serde(default)]
    include_help: bool,
    #[serde(default = "all_models")]
    model: String,
    #[serde(default = "q8")]
    tts_quantization: String,
    #[serde(default)]
    nariq_variant: Option<bonsai_cpu_policy::NariqVariant>,
    #[serde(default)]
    bonsai25_variant: Option<bonsai_cpu_policy::Bonsai25Variant>,
    #[serde(default)]
    vision_projector: Option<bonsai_cpu_policy::VisionProjector>,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum Operation {
    Model,
    NariqModel,
    #[serde(rename = "bonsai-2.5-model")]
    Bonsai25Model,
    Adapter,
    DaisyroseLora,
    ResidualDirection,
    Mmproj,
    Engine,
    Inference,
    Speech,
    SpeechReference,
}

fn all_models() -> String {
    "All".into()
}

fn q8() -> String {
    "Q8_0".into()
}

fn text<'a>(value: &'a Value, key: &str) -> crate::Result<&'a str> {
    value[key]
        .as_str()
        .ok_or_else(|| format!("Missing locked artifact field: {key}"))
}

fn atom(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
}

fn repository(value: &str) -> bool {
    value
        .split_once('/')
        .is_some_and(|(owner, name)| atom(owner) && atom(name))
}

fn artifact(value: &Value, filename_key: &str) -> crate::Result<()> {
    if !atom(text(value, filename_key)?)
        || value["bytes"]
            .as_u64()
            .is_none_or(|bytes| bytes == 0 || bytes > i64::MAX.unsigned_abs())
        || !is_lower_hex(text(value, "sha256")?, 64)
    {
        return Err("Each locked artifact requires a simple filename, positive length and lowercase SHA-256.".into());
    }
    Ok(())
}

fn read_lock(path: Option<&Path>, compiled: &str) -> crate::Result<Value> {
    let value: Value = if let Some(path) = path {
        if !path.is_absolute() {
            return Err("LockPath must be expanded and absolute.".into());
        }
        crate::bounded_input::read_regular_json(
            path,
            MAX_LOCK_BYTES,
            "Artifact lock exceeds its byte bound.",
        )?
    } else {
        serde_json::from_str(compiled).map_err(|error| error.to_string())?
    };
    if !value.is_object() || value["schemaVersion"] != 1 {
        return Err("Artifact lock must be a version-one JSON object.".into());
    }
    Ok(value)
}

fn model_lock(lock: &Value) -> crate::Result<()> {
    let model = &lock["model"];
    let runtime = &lock["runtime"];
    if lock["schemaVersion"] != 1
        || !repository(text(model, "repository")?)
        || !is_lower_hex(text(model, "revision")?, 40)
        || !is_lower_hex(text(runtime, "commit")?, 40)
        || !atom(text(runtime, "release")?)
        || !text(runtime, "repository")?
            .strip_prefix("https://github.com/")
            .and_then(|value| value.strip_suffix(".git"))
            .is_some_and(repository)
    {
        return Err("Invalid or mutable model/runtime lock identity.".into());
    }
    artifact(model, "filename")?;
    artifact(&runtime["asset"], "filename")?;
    let expected = format!(
        "{}/releases/download/{}/{}",
        text(runtime, "repository")?
            .strip_suffix(".git")
            .ok_or("Invalid runtime repository.")?,
        text(runtime, "release")?,
        text(&runtime["asset"], "filename")?
    );
    if text(&runtime["asset"], "url")? != expected {
        return Err("Runtime repository, release and asset URL disagree.".into());
    }
    Ok(())
}

struct WorkingDirectory {
    path: PathBuf,
    _guard: Option<crate::fs_guard::TempDirGuard>,
}

impl std::ops::Deref for WorkingDirectory {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

fn working_directory(request: &Request) -> crate::Result<WorkingDirectory> {
    let (path, guard) = match &request.working_directory {
        Some(path) => (path.clone(), None),
        None => {
            let generated = std::env::temp_dir().join(format!(
                "Bonsai-Provision-{}",
                crate::startup_process::unique()
            ));
            (
                generated.clone(),
                Some(crate::fs_guard::TempDirGuard::new(generated)),
            )
        }
    };
    validate_external_path(&path).map_err(|error| error.to_string())?;
    Ok(WorkingDirectory {
        path,
        _guard: guard,
    })
}

fn receive(
    request: &Request,
    pin: &Value,
    url: &str,
    path: &Path,
    working: &Path,
) -> crate::Result<()> {
    let bytes = pin["bytes"].as_u64().ok_or("Missing artifact length.")?;
    let hash = text(pin, "sha256")?;
    if request.verify_only {
        crate::startup_download::verify(path, bytes, hash)
    } else {
        crate::startup_download::receive(url, path, bytes, hash, working)
    }
}

fn model(request: &Request, working: &Path) -> crate::Result<Value> {
    let lock = read_lock(request.lock_path.as_deref(), REFERENCE)?;
    model_lock(&lock)?;
    let pin = &lock["model"];
    let path = request
        .data_directory
        .join("models")
        .join(text(pin, "revision")?)
        .join(text(pin, "filename")?);
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        text(pin, "repository")?,
        text(pin, "revision")?,
        text(pin, "filename")?
    );
    receive(request, pin, &url, &path, working)?;
    Ok(
        json!({"Status": "verified", "Model": pin["repository"], "Revision": pin["revision"], "Path": path}),
    )
}

fn adapter(request: &Request, working: &Path) -> crate::Result<Value> {
    if !request.data_directory.is_dir() {
        return Err("The external DataDirectory must already exist.".into());
    }
    let lock = read_lock(None, ADAPTER)?;
    let pin = &lock["adapter"];
    let selected = bonsai_cpu_policy::abliterate_lora_artifact(&request.data_directory)?;
    let url = format!(
        "https://raw.githubusercontent.com/{}/{}/{}",
        text(pin, "repository")?,
        text(pin, "revision")?,
        text(pin, "path")?
    );
    if text(pin, "url")? != url {
        return Err("Adapter repository, revision, path and URL disagree.".into());
    }
    if request.verify_only {
        crate::startup_download::verify(&selected.path, selected.bytes, &selected.sha256)?;
    } else {
        crate::startup_download::receive_with_timeout(
            &url,
            &selected.path,
            selected.bytes,
            &selected.sha256,
            working,
            std::time::Duration::from_mins(5),
        )?;
    }
    Ok(
        json!({"Status": "verified", "AdapterPath": selected.path, "Repository": pin["repository"],
        "Revision": pin["revision"], "Sha256": selected.sha256,
        "Qualification": "pretrained artifact integrity only; Swift behavior, memory and performance remain unqualified"}),
    )
}

#[cfg(windows)]
fn engine(request: &Request, working: &Path) -> crate::Result<Value> {
    let lock = read_lock(request.lock_path.as_deref(), REFERENCE)?;
    model_lock(&lock)?;
    let runtime = &lock["runtime"];
    let pin = &runtime["asset"];
    let archive = request
        .data_directory
        .join("downloads")
        .join(text(pin, "filename")?);
    let destination = request
        .data_directory
        .join("runtime")
        .join(text(runtime, "commit")?);
    if !request.verify_only {
        receive(request, pin, text(pin, "url")?, &archive, working)?;
    }
    let spec = json!({"archivePath": archive, "runtimeDirectory": destination,
        "archiveBytes": pin["bytes"], "archiveSha256": pin["sha256"]});
    if !destination.exists() {
        if request.verify_only {
            return Err("Runtime is not installed.".into());
        }
        let staged = crate::install::run(json!({"schemaVersion": 1, "runtime": spec}))?;
        let staging = Path::new(text(&staged, "StagingDirectory")?);
        validate_external_path(&destination).map_err(|error| error.to_string())?;
        fs::rename(staging, &destination).map_err(|error| {
            format!(
                "Cannot publish runtime; staging retained at {}: {error}",
                staging.display()
            )
        })?;
    }
    let (id, creation) = crate::cpu_check::parent_identity(None, None)?;
    crate::runtime::run(
        json!({"schemaVersion": 1, "runtime": spec, "commit": runtime["commit"],
        "includeHelp": request.include_help, "parentProcessId": id, "parentCreationTimeFileTime": creation}),
    )
}

#[cfg(not(windows))]
fn engine(_request: &Request, _working: &Path) -> crate::Result<Value> {
    Err("Engine provisioning requires Windows.".into())
}

fn mmproj_with(
    request: &Request,
    working: &Path,
    verify: impl Fn(&Path, u64, &str) -> crate::Result<()>,
    receive: impl FnOnce(&str, &Path, u64, &str, &Path) -> crate::Result<()>,
) -> crate::Result<Value> {
    crate::startup_cancel::checkpoint()?;
    let projector = match request.vision_projector {
        Some(projector) => projector,
        None => bonsai_cpu_policy::default_vision_projector()?,
    };
    let selected =
        bonsai_cpu_policy::vision_projector_artifact(&request.data_directory, projector)?;
    if request.verify_only {
        verify(&selected.path, selected.bytes, &selected.sha256)?;
    } else if verify(&selected.path, selected.bytes, &selected.sha256).is_err() {
        receive(
            &selected.url,
            &selected.path,
            selected.bytes,
            &selected.sha256,
            working,
        )?;
    }
    Ok(json!({
        "Status": "verified",
        "VisionProjector": projector.as_str(),
        "MmprojPath": selected.path,
        "Repository": selected.repository,
        "Revision": selected.revision,
        "Sha256": selected.sha256,
        "Qualification": "pretrained vision projector artifact integrity only"
    }))
}

fn mmproj(request: &Request, working: &Path) -> crate::Result<Value> {
    mmproj_with(
        request,
        working,
        crate::startup_download::verify,
        crate::startup_download::receive,
    )
}

fn nariq_model(request: &Request, working: &Path) -> crate::Result<Value> {
    let variant = request
        .nariq_variant
        .unwrap_or(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    let selected = bonsai_cpu_policy::nariq_model_artifact(&request.data_directory, variant)?;
    if !request.verify_only && !request.data_directory.is_dir() {
        return Err("The external DataDirectory must already exist.".into());
    }
    if request.verify_only {
        crate::startup_download::verify(&selected.path, selected.bytes, &selected.sha256)?;
    } else {
        crate::startup_download::receive_with_timeout(
            &selected.url,
            &selected.path,
            selected.bytes,
            &selected.sha256,
            working,
            std::time::Duration::from_mins(15),
        )?;
    }
    Ok(json!({
        "Status": "verified",
        "Variant": selected.variant.as_str(),
        "ModelPath": selected.path,
        "Repository": selected.repository,
        "Revision": selected.revision,
        "Sha256": selected.sha256,
        "Bytes": selected.bytes,
        "License": selected.license,
        "Qualification": "pinned NariQ GGUF integrity only; runtime release pin and device/quality qualification remain separate"
    }))
}

fn bonsai25_model(request: &Request, working: &Path) -> crate::Result<Value> {
    let variant = request
        .bonsai25_variant
        .unwrap_or(bonsai_cpu_policy::Bonsai25Variant::Pq2);
    let selected = bonsai_cpu_policy::bonsai25_model_artifact(&request.data_directory, variant)?;
    if !request.verify_only && !request.data_directory.is_dir() {
        return Err("The external DataDirectory must already exist.".into());
    }
    if request.verify_only {
        crate::startup_download::verify(&selected.path, selected.bytes, &selected.sha256)?;
    } else {
        crate::startup_download::receive_with_timeout(
            &selected.url,
            &selected.path,
            selected.bytes,
            &selected.sha256,
            working,
            std::time::Duration::from_mins(15),
        )?;
    }
    Ok(json!({
        "Status": "verified",
        "Variant": selected.variant.as_str(),
        "ModelPath": selected.path,
        "Repository": selected.repository,
        "Revision": selected.revision,
        "Sha256": selected.sha256,
        "Bytes": selected.bytes,
        "License": selected.license,
        "Qualification": "pinned Ternary Bonsai 2.5 27B GGUF integrity only; runtime release pin and device/quality qualification remain separate"
    }))
}

fn daisyrose_lora(request: &Request, working: &Path) -> crate::Result<Value> {
    use bonsai_cpu_policy::Bonsai25Variant;

    let pq2 = Bonsai25Variant::Pq2;
    let selected = if request.source_path.is_some() {
        DaisyRoseLoraArtifact::local_install_destination(&request.data_directory)?
    } else if let Some(lock_path) = request.lock_path.as_deref() {
        if !lock_path.is_absolute() {
            return Err("LockPath must be expanded and absolute.".into());
        }
        validate_external_path(lock_path).map_err(|error| error.to_string())?;
        let raw_bytes = crate::bounded_input::read_regular_file(
            lock_path,
            MAX_LOCK_BYTES,
            "Artifact lock exceeds its byte bound.",
        )?;
        let raw_json = String::from_utf8(raw_bytes)
            .map_err(|_| "DaisyRose artifact lock must be valid UTF-8 JSON.".to_owned())?;
        let lock = bonsai_cpu_policy::parse_daisyrose_lora_lock(&raw_json)?;
        if lock.base_model_sha256 == pq2.sha256() {
            DaisyRoseLoraArtifact::for_bonsai25_lock(&request.data_directory, pq2, &raw_json)?
        } else {
            bonsai_cpu_policy::daisyrose_lora_artifact_from_lock(
                &request.data_directory,
                &raw_json,
            )?
        }
    } else {
        DaisyRoseLoraArtifact::pinned_for_base_sha256(&request.data_directory, pq2.sha256())?
            .ok_or("No pinned DaisyRose adapter is available for Bonsai 2.5 PQ2. Supply the locked local file or an explicit lockPath for a hosted candidate.")?
    };
    if !request.verify_only && !request.data_directory.is_dir() {
        return Err("The external DataDirectory must already exist.".into());
    }
    if let Some(source) = &request.source_path {
        validate_external_path(source).map_err(|error| error.to_string())?;
        crate::startup_download::install_local(
            source,
            &selected.path,
            selected.bytes,
            &selected.sha256,
            working,
            |file| validate_daisyrose_contents(file, &selected),
        )?;
    } else if request.verify_only || !selected.has_remote_source() {
        crate::startup_download::verify_checked(
            &selected.path,
            selected.bytes,
            &selected.sha256,
            |file| validate_daisyrose_contents(file, &selected),
        )?;
    } else {
        repair_daisyrose(
            &selected,
            working,
            std::time::Duration::from_mins(5),
            &mut |_| Ok(()),
        )?;
    }
    let mut receipt = json!({
        "Status": "verified",
        "AdapterPath": selected.path,
        "Repository": selected.repository,
        "Revision": selected.revision,
        "Bytes": selected.bytes,
        "Sha256": selected.sha256,
        "BaseModelSha256": selected.base_model_sha256,
        "Envelope": selected.envelope,
        "Dtype": selected.dtype,
        "MaxRank": selected.max_rank,
        "TargetCount": selected.target_count,
        "Qualification": if !selected.has_remote_source() {
            "verified local multi-rank GGUF integrity only; DR-G2/CI/device qualification remains separate"
        } else if request.lock_path.is_none() && selected.default_enabled {
            "verified multi-rank GGUF against compiled hosted default; DR-G2/CI/device qualification remains separate"
        } else {
            "candidate multi-rank GGUF integrity only; DR-G2/CI/device qualification remains separate"
        }
    });
    if let Some(release) = selected.release {
        receipt["Release"] = json!(release);
    }
    Ok(receipt)
}

fn residual_direction(request: &Request, working: &Path) -> crate::Result<Value> {
    if !request.verify_only && !request.data_directory.is_dir() {
        return Err("The external DataDirectory must already exist.".into());
    }
    let selected = bonsai_cpu_policy::pinned_residual_projection_artifact(&request.data_directory)?;
    if request.verify_only {
        crate::startup_download::verify(&selected.path, selected.bytes, &selected.sha256)?;
    } else {
        crate::startup_download::receive_with_timeout(
            &selected.url,
            &selected.path,
            selected.bytes,
            &selected.sha256,
            working,
            std::time::Duration::from_mins(2),
        )?;
    }
    Ok(json!({
        "Status": "verified",
        "DirectionPath": selected.path,
        "Bytes": selected.bytes,
        "Sha256": selected.sha256,
        "License": selected.license,
        "DefaultEnabled": selected.default_enabled,
        "DefaultEnabledNariq": selected.default_enabled_nariq,
        "DefaultScaleTenths": selected.default_scale_tenths,
        "DefaultNormPreserving": selected.default_norm_preserving,
        "ScaleRange": selected.scale_range,
    }))
}

#[derive(Deserialize)]
struct InferenceFile {
    name: String,
    bytes: u64,
    sha256: String,
}

const INFERENCE_REQUIRED: [&str; 4] = [
    "prism-inference.exe",
    "bonsai-token-worker.exe",
    "bonsai-swift-worker.exe",
    "prism-inference-server.exe",
];

const INFERENCE_OPTIONAL: [&str; 5] = [
    "bonsai-gguf.exe",
    "LICENSE",
    "NOTICE",
    "PRISM-LICENSE.txt",
    "CAMELID-LICENSE.txt",
];

fn prism_inference_version(version: &str) -> bool {
    let numbers = version
        .split_once('-')
        .map_or(version, |(numbers, _)| numbers);
    let parts: Vec<_> = numbers.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
        && version
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b".-".contains(&byte))
}

fn prism_inference_download_archive(name: &str) -> Option<&str> {
    let archive = name
        .strip_suffix(".partial")
        .or_else(|| name.strip_suffix(".download.lock"))
        .unwrap_or(name);
    let version = archive
        .strip_prefix("prism-inference-")
        .and_then(|rest| rest.strip_suffix("-aarch64-pc-windows-msvc.zip"))?;
    prism_inference_version(version).then_some(archive)
}

fn inference_lock(lock: &Value) -> crate::Result<Vec<InferenceFile>> {
    let version = text(lock, "version")?;
    if lock["schemaVersion"] != 1
        || lock["package"] != "prism-inference"
        || !prism_inference_version(version)
        || lock["repository"] != "https://github.com/symbiogenesis/prism-inference"
        || !is_lower_hex(text(lock, "commit")?, 40)
        || lock["target"] != "aarch64-pc-windows-msvc"
        || !atom(text(lock, "release")?)
    {
        return Err("Invalid Prism Inference release identity.".into());
    }
    let filename = format!("prism-inference-{version}-aarch64-pc-windows-msvc.zip");
    let asset = &lock["asset"];
    artifact(asset, "filename")?;
    if asset["filename"] != filename
        || asset["bytes"]
            .as_u64()
            .is_none_or(|bytes| bytes > 1024 * 1024 * 1024)
        || text(asset, "url")?
            != format!(
                "{}/releases/download/{}/{filename}",
                text(lock, "repository")?,
                text(lock, "release")?
            )
    {
        return Err("Invalid Prism Inference archive identity.".into());
    }
    let files: Vec<InferenceFile> =
        serde_json::from_value(lock["files"].clone()).map_err(|error| error.to_string())?;
    let mut names = BTreeSet::new();
    let mut total = 0_u64;
    for file in &files {
        if !INFERENCE_REQUIRED.contains(&file.name.as_str())
            && !INFERENCE_OPTIONAL.contains(&file.name.as_str())
            || !names.insert(file.name.as_str())
            || file.bytes == 0
            || file.bytes > 512 * 1024 * 1024
            || !is_lower_hex(&file.sha256, 64)
        {
            return Err("Invalid or duplicate Prism Inference file identity.".into());
        }
        total += file.bytes;
    }
    if total > 1024 * 1024 * 1024 || INFERENCE_REQUIRED.iter().any(|name| !names.contains(name)) {
        return Err(
            "Inference release requires all four executables within its size bound.".into(),
        );
    }
    Ok(files)
}

/// Pinned runtime entry verified by [`verify_installed_inference`].
pub(crate) struct InstalledInferenceFile<'a> {
    pub(crate) name: &'a str,
    pub(crate) bytes: u64,
    pub(crate) sha256: &'a str,
}

/// Verifies an installed inference directory's exact inventory, digests and ARM64 PE headers.
pub(crate) fn verify_installed_inference<'a>(
    destination: &Path,
    files: impl IntoIterator<Item = InstalledInferenceFile<'a>>,
    checkpoint: &mut (impl FnMut() -> crate::Result<()> + ?Sized),
    inventory_error: &str,
) -> crate::Result<Vec<bonsai_artifacts::VerifiedFile>> {
    validate_external_path(destination).map_err(|error| error.to_string())?;
    let mut specs = Vec::new();
    let mut names = BTreeSet::new();
    for file in files {
        if !names.insert(file.name) || Path::new(file.name).components().count() != 1 {
            return Err("Invalid compiled inference inventory.".into());
        }
        specs.push(file);
    }
    let entries = fs::read_dir(destination)
        .map_err(|error| error.to_string())?
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|error| error.to_string())?;
    if entries.len() != names.len()
        || entries.iter().any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_none_or(|name| !names.contains(name))
        })
    {
        return Err(inventory_error.into());
    }
    let mut guards = Vec::with_capacity(specs.len());
    for file in specs {
        let path = destination.join(file.name);
        guards.push(
            bonsai_artifacts::VerifiedFile::verify_with(
                &path,
                file.bytes,
                file.sha256,
                &mut || checkpoint().map_err(|_| bonsai_artifacts::ArtifactError::Cancelled),
            )
            .map_err(|error| error.to_string())?,
        );
        if Path::new(file.name)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
        {
            crate::startup_cache::assert_arm64(&path)?;
        }
    }
    Ok(guards)
}

fn verify_inference(
    lock: &Value,
    files: &[InferenceFile],
    destination: &Path,
) -> crate::Result<Value> {
    let _guards = verify_installed_inference(
        destination,
        files.iter().map(|file| InstalledInferenceFile {
            name: &file.name,
            bytes: file.bytes,
            sha256: &file.sha256,
        }),
        &mut || Ok(()),
        "Installed inference inventory differs from its lock.",
    )?;
    Ok(
        json!({"Package": lock["package"], "Version": lock["version"], "Commit": lock["commit"], "Target": lock["target"],
        "Directory": destination, "Executable": destination.join("prism-inference.exe"),
        "TokenWorker": destination.join("bonsai-token-worker.exe"), "SwiftWorker": destination.join("bonsai-swift-worker.exe"),
        "Server": destination.join("prism-inference-server.exe"),
        "Gguf": files.iter().any(|file| file.name == "bonsai-gguf.exe").then(|| destination.join("bonsai-gguf.exe")), "Verified": true}),
    )
}

fn extract_inference(
    archive_path: &Path,
    pin: &Value,
    files: &[InferenceFile],
    staging: &Path,
    created: &mut bool,
) -> crate::Result<()> {
    let mut file = bonsai_artifacts::open_locked_file_sequential(archive_path)
        .map_err(|error| error.to_string())?;
    let bytes = pin["bytes"]
        .as_u64()
        .ok_or("Missing inference archive length.")?;
    if file.metadata().map_err(|error| error.to_string())?.len() != bytes {
        return Err("Inference archive length differs from its lock.".into());
    }
    let (_, digest) =
        crate::identity::hash_reader_checked(&mut file, Some(bytes), None, &mut || Ok(()))?;
    if digest != text(pin, "sha256")? {
        return Err("Inference archive SHA-256 differs from its lock.".into());
    }
    let mut archive = ZipArchive::new(file).map_err(|error| error.to_string())?;
    if archive.has_duplicate_names() {
        return Err(
            "Inference archive contains a duplicate, linked or invalid-sized entry.".into(),
        );
    }
    if archive.len() != files.len() {
        return Err("Inference archive inventory differs from its lock.".into());
    }
    fs::create_dir(staging).map_err(|error| error.to_string())?;
    *created = true;
    let mut names = BTreeSet::new();
    let mut buffer = vec![0_u8; 65_536];
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).map_err(|error| error.to_string())?;
        let expected = {
            let name = entry.name().map_err(|error| error.to_string())?;
            files
                .iter()
                .find(|file| file.name == name)
                .ok_or("Unexpected inference archive entry.")?
        };
        let name = crate::zip_entry::validate_zip_entry(
            &entry,
            &crate::zip_entry::ZipEntryPolicy {
                allow_directories: false,
                min_size: expected.bytes,
                max_size: expected.bytes,
                error: "Inference archive contains a duplicate, linked or invalid-sized entry.",
            },
        )?;
        if !names.insert(name) {
            return Err(
                "Inference archive contains a duplicate, linked or invalid-sized entry.".into(),
            );
        }
        let path = staging.join(&expected.name);
        let is_exe = Path::new(&expected.name)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"));
        let mut output = OpenOptions::new()
            .read(is_exe)
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| error.to_string())?;
        let mut hasher = crate::identity::Hasher::new()?;
        let mut copied = 0_u64;
        loop {
            let count = match entry.read(&mut buffer) {
                Ok(count) => count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.to_string()),
            };
            if count == 0 {
                break;
            }
            copied = copied
                .checked_add(u64::try_from(count).map_err(|error| error.to_string())?)
                .ok_or("Inference archive entry exceeded its bound or was truncated.")?;
            if copied > expected.bytes {
                return Err("Inference archive entry exceeded its bound or was truncated.".into());
            }
            let chunk = &buffer[..count];
            hasher.update(chunk)?;
            output.write_all(chunk).map_err(|error| error.to_string())?;
        }
        if copied != expected.bytes {
            return Err("Inference archive entry exceeded its bound or was truncated.".into());
        }
        if hasher.finalize_hex()? != expected.sha256 {
            return Err("Inference archive entry SHA-256 differs from its lock.".into());
        }
        output.flush().map_err(|error| error.to_string())?;
        output.sync_all().map_err(|error| error.to_string())?;
        if is_exe {
            output
                .seek(SeekFrom::Start(0))
                .map_err(|error| error.to_string())?;
            crate::startup_cache::assert_arm64_file(&mut output, expected.bytes)?;
        }
    }
    Ok(())
}

fn prepare_inference_stage(
    lock: &Value,
    files: &[InferenceFile],
    archive: &Path,
    staging: &Path,
) -> crate::Result<()> {
    let mut created = false;
    let result = extract_inference(archive, &lock["asset"], files, staging, &mut created);
    result.map_err(|error| {
        if !created {
            return error;
        }
        // No extraction or verification handles survive this call. The exact
        // current-attempt path and pinned inventory authorize cleanup even when
        // the original failure was cancellation; its textual error is retained.
        let expected = files.iter().map(|file| PathBuf::from(&file.name)).collect::<Vec<_>>();
        let (files, directories) = repair_inventory(&expected);
        let cleanup = validate_runtime_tree(staging, staging, &files, &directories, false)
            .and_then(|()| fs::remove_dir_all(staging).map_err(|error| error.to_string()));
        match cleanup {
            Ok(()) => error,
            Err(cleanup) => format!("{error} Incomplete runtime staging retained at {} because cleanup failed: {cleanup}", staging.display()),
        }
    })
}

fn inference(request: &Request, working: &Path) -> crate::Result<Value> {
    let lock = read_lock(request.lock_path.as_deref(), INFERENCE)?;
    let files = inference_lock(&lock)?;
    let commit = text(&lock, "commit")?;
    let target = text(&lock, "target")?;
    let pin = &lock["asset"];
    let filename = text(pin, "filename")?;
    let destination = request
        .data_directory
        .join("inference")
        .join(commit)
        .join(target);
    validate_external_path(&destination).map_err(|error| error.to_string())?;
    let mut downloads_cleaned = false;
    if !destination.exists() {
        if request.verify_only {
            return Err("Prism Inference is not installed.".into());
        }
        let archive = request.data_directory.join("downloads").join(filename);
        receive(request, pin, text(pin, "url")?, &archive, working)?;
        cleanup_obsolete_inference_downloads(&request.data_directory, filename)?;
        downloads_cleaned = true;
        let parent = destination
            .parent()
            .ok_or("Inference installation has no parent.")?;
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        let staging = parent.join(format!(".staging-{}", crate::startup_process::unique()));
        prepare_inference_stage(&lock, &files, &archive, &staging)?;
        fs::rename(&staging, &destination).map_err(|error| {
            format!(
                "Cannot publish inference installation; staging retained at {}: {error}",
                staging.display()
            )
        })?;
    }
    let mut installed = verify_inference(&lock, &files, &destination)?;
    if !request.verify_only {
        if !downloads_cleaned {
            cleanup_obsolete_inference_downloads(&request.data_directory, filename)?;
        }
        cleanup_obsolete_inference_installations(&request.data_directory, commit, target)?;
    }
    if request.include_capabilities {
        let discovered = capabilities(&request.data_directory)?;
        installed["Capabilities"] = discovered["Capabilities"].clone();
        installed["CapabilityVerification"] = discovered;
    }
    Ok(installed)
}

fn validate_repair_tree(
    root: &Path,
    directory: &Path,
    files: &BTreeSet<PathBuf>,
    directories: &BTreeSet<PathBuf>,
) -> crate::Result<()> {
    validate_runtime_tree(root, directory, files, directories, true)
}

fn validate_runtime_tree(
    root: &Path,
    directory: &Path,
    files: &BTreeSet<PathBuf>,
    directories: &BTreeSet<PathBuf>,
    cancellable: bool,
) -> crate::Result<()> {
    if cancellable {
        crate::startup_cancel::checkpoint()?;
    }
    validate_external_path(directory).map_err(|error| error.to_string())?;
    let metadata = fs::symlink_metadata(directory).map_err(|error| error.to_string())?;
    if !metadata.is_dir() || is_redirect(&metadata) {
        return Err("Runtime repair requires an ordinary local installation directory.".into());
    }
    for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
        if cancellable {
            crate::startup_cancel::checkpoint()?;
        }
        let path = entry.map_err(|error| error.to_string())?.path();
        validate_external_path(&path).map_err(|error| error.to_string())?;
        let relative = path.strip_prefix(root).map_err(|error| error.to_string())?;
        let metadata = fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
        if is_redirect(&metadata) {
            return Err("Runtime repair cannot replace a redirected installation entry.".into());
        }
        if metadata.is_dir() && directories.contains(relative) {
            validate_runtime_tree(root, &path, files, directories, cancellable)?;
        } else if metadata.is_file() && files.contains(relative) {
            // Unreadable files and files held for writing are not classified as
            // corrupt. Repair never bypasses their access or sharing policy.
            let _readable = open_locked_file(&path).map_err(|error| error.to_string())?;
        } else {
            return Err(format!(
                "Runtime repair found an unexpected entry at {}; no existing installation was replaced. Move unrelated files out of this runtime folder and select Retry setup.",
                path.display()
            ));
        }
    }
    Ok(())
}

fn repair_inventory(expected: &[PathBuf]) -> (BTreeSet<PathBuf>, BTreeSet<PathBuf>) {
    let files: BTreeSet<_> = expected.iter().cloned().collect();
    let mut directories = BTreeSet::new();
    for file in &files {
        let mut parent = file.parent();
        while let Some(path) = parent.filter(|path| !path.as_os_str().is_empty()) {
            directories.insert(path.to_owned());
            parent = path.parent();
        }
    }
    (files, directories)
}

fn runtime_scratch_suffix(suffix: &str) -> bool {
    let parts: Vec<_> = suffix.split('-').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}

fn generated_runtime_scratch(name: &str, destination: &Path) -> bool {
    let Some(suffix) = name.strip_prefix(".invalid-runtime-") else {
        return false;
    };
    destination
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            suffix
                .strip_prefix(name)
                .and_then(|suffix| suffix.strip_prefix('-'))
                .is_some_and(runtime_scratch_suffix)
        })
}

fn generated_inference_staging(name: &str) -> bool {
    name.strip_prefix(".staging-")
        .is_some_and(runtime_scratch_suffix)
}

// The selected installation has already passed full verification and the caller
// still owns its setup lock. A repair backup has no replay or rollback consumer
// after that point. Never sweep immutable installations, arbitrary names, unknown
// contents or redirects merely because they share this parent directory.
fn cleanup_invalid_runtime_directories(
    destination: &Path,
    expected: &[PathBuf],
) -> crate::Result<()> {
    validate_external_path(destination).map_err(|error| error.to_string())?;
    let parent = destination
        .parent()
        .ok_or("Runtime cleanup needs a parent.")?;
    let (files, directories) = repair_inventory(expected);
    for entry in fs::read_dir(parent).map_err(|error| error.to_string())? {
        crate::startup_cancel::checkpoint()?;
        let entry = entry.map_err(|error| error.to_string())?;
        if !entry
            .file_name()
            .to_str()
            .is_some_and(|name| generated_runtime_scratch(name, destination))
        {
            continue;
        }
        let path = entry.path();
        // Complete path and inventory admission precedes every recursive delete.
        // In particular, leave owner files and failed/unknown layouts untouched.
        if validate_repair_tree(&path, &path, &files, &directories).is_err() {
            // Unknown layouts, inaccessible files and redirects remain preserved and cannot make
            // an independently verified current installation unavailable.
            crate::startup_cancel::checkpoint()?;
            continue;
        }
        fs::remove_dir_all(&path).map_err(|error| {
            format!(
                "Cannot remove invalid runtime cache at {}: {error}",
                path.display()
            )
        })?;
    }
    Ok(())
}

// Call only after the selected Prism Inference archive or installation is verified.
// Removes superseded prism-inference release archives and their download sidecars
// while preserving the active release, publisher rollback archives, redirects,
// non-files and any archive whose download lock or file handle is currently held.
pub(crate) fn cleanup_obsolete_inference_downloads(
    data_directory: &Path,
    current_filename: &str,
) -> crate::Result<()> {
    let downloads = data_directory.join("downloads");
    validate_external_path(&downloads).map_err(|error| error.to_string())?;
    let metadata = match fs::symlink_metadata(&downloads) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.to_string()),
    };
    if !metadata.is_dir() || is_redirect(&metadata) {
        return Err("Runtime download cache must be an ordinary local directory.".into());
    }
    let mut files = Vec::new();
    let mut locks = Vec::new();
    for entry in fs::read_dir(&downloads).map_err(|error| error.to_string())? {
        crate::startup_cancel::checkpoint()?;
        let entry = entry.map_err(|error| error.to_string())?;
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(archive) = prism_inference_download_archive(&name).map(str::to_owned) else {
            continue;
        };
        if archive == current_filename {
            continue;
        }
        if name.ends_with(".download.lock") {
            locks.push((archive, entry.path()));
        } else {
            files.push((archive, entry.path()));
        }
    }
    for (archive, path) in files.into_iter().chain(locks) {
        crate::startup_cancel::checkpoint()?;
        validate_external_path(&path).map_err(|error| error.to_string())?;
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => {}
            Ok(_) => continue,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.to_string()),
        }
        let lock_path = downloads.join(format!("{archive}.download.lock"));
        if lock_path != path
            && fs::symlink_metadata(&lock_path).is_ok()
            && open_locked_file(&lock_path).is_err()
        {
            crate::startup_cancel::checkpoint()?;
            continue;
        }
        let Ok(readable) = open_locked_file(&path) else {
            crate::startup_cancel::checkpoint()?;
            continue;
        };
        drop(readable);
        match crate::fs_guard::remove_file_with_retry(&path) {
            Ok(()) => {}
            Err(error) if crate::fs_guard::is_windows_sharing_or_access(&error) => {
                // Best-effort cleanup defers locked/held files instead of aborting active startup.
                crate::startup_cancel::checkpoint()?;
            }
            Err(error) => {
                return Err(format!(
                    "Cannot remove obsolete Prism Inference download at {}: {error}",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

fn validate_obsolete_inference_commit(
    commit_directory: &Path,
    target: &str,
    admitted_files: &BTreeSet<PathBuf>,
) -> crate::Result<()> {
    crate::startup_cancel::checkpoint()?;
    validate_external_path(commit_directory).map_err(|error| error.to_string())?;
    let metadata = fs::symlink_metadata(commit_directory).map_err(|error| error.to_string())?;
    if !metadata.is_dir() || is_redirect(&metadata) {
        return Err("Obsolete inference commit must be an ordinary local directory.".into());
    }
    let target_directory = commit_directory.join(target);
    for entry in fs::read_dir(commit_directory).map_err(|error| error.to_string())? {
        crate::startup_cancel::checkpoint()?;
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        validate_external_path(&path).map_err(|error| error.to_string())?;
        let metadata = fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
        if is_redirect(&metadata) {
            return Err("Obsolete inference commit contains a redirected entry.".into());
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            return Err("Obsolete inference commit contains a non-UTF-8 entry.".into());
        };
        if metadata.is_file() && name == ".chat-runtime-setup.lock" {
            let _readable = open_locked_file(&path).map_err(|error| error.to_string())?;
        } else if metadata.is_dir()
            && (name == target
                || generated_runtime_scratch(&name, &target_directory)
                || generated_inference_staging(&name))
        {
            validate_repair_tree(&path, &path, admitted_files, &BTreeSet::new())?;
        } else {
            return Err("Obsolete inference commit contains an unexpected entry.".into());
        }
    }
    Ok(())
}

pub(crate) fn cleanup_obsolete_inference_installations(
    data_directory: &Path,
    current_commit: &str,
    target: &str,
) -> crate::Result<()> {
    let inference_root = data_directory.join("inference");
    validate_external_path(&inference_root).map_err(|error| error.to_string())?;
    let metadata = match fs::symlink_metadata(&inference_root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.to_string()),
    };
    if !metadata.is_dir() || is_redirect(&metadata) {
        return Err("Inference runtime cache must be an ordinary local directory.".into());
    }
    let admitted_files: BTreeSet<PathBuf> = INFERENCE_REQUIRED
        .into_iter()
        .chain(INFERENCE_OPTIONAL)
        .map(PathBuf::from)
        .collect();
    for entry in fs::read_dir(&inference_root).map_err(|error| error.to_string())? {
        crate::startup_cancel::checkpoint()?;
        let entry = entry.map_err(|error| error.to_string())?;
        let Some(commit) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if commit == current_commit || !is_lower_hex(&commit, 40) {
            continue;
        }
        let path = entry.path();
        if validate_obsolete_inference_commit(&path, target, &admitted_files).is_err() {
            crate::startup_cancel::checkpoint()?;
            continue;
        }
        match crate::fs_guard::remove_dir_all_with_retry(&path) {
            Ok(()) => {}
            Err(error) if crate::fs_guard::is_windows_sharing_or_access(&error) => {
                // Best-effort cleanup defers locked/held obsolete installations instead of aborting active startup.
                crate::startup_cancel::checkpoint()?;
            }
            Err(error) => {
                return Err(format!(
                    "Cannot remove obsolete Prism Inference installation at {}: {error}",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

fn publish_repaired_runtime(
    staging: &Path,
    destination: &Path,
    expected: &[PathBuf],
) -> crate::Result<Option<PathBuf>> {
    crate::startup_cancel::checkpoint()?;
    validate_external_path(staging).map_err(|error| error.to_string())?;
    validate_external_path(destination).map_err(|error| error.to_string())?;
    let (files, directories) = repair_inventory(expected);
    if !destination.exists() {
        crate::fs_guard::rename_with_retry(staging, destination).map_err(|error| {
            format!(
                "Cannot publish verified runtime at {}: {error}",
                destination.display()
            )
        })?;
        return Ok(None);
    }
    validate_repair_tree(destination, destination, &files, &directories)?;
    let parent = destination
        .parent()
        .ok_or("Runtime repair needs a parent directory.")?;
    let previous = parent.join(format!(
        ".invalid-runtime-{}-{}",
        destination
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("Runtime repair needs an ordinary destination name.")?,
        crate::startup_process::unique()
    ));
    validate_external_path(&previous).map_err(|error| error.to_string())?;
    crate::startup_cancel::checkpoint()?;
    crate::fs_guard::rename_with_retry(destination, &previous).map_err(|error| format!("Cannot retain the previous runtime at {}: {error}. Close other apps using Bonsai and select Retry setup.", previous.display()))?;
    // Do not observe cancellation between these two renames: either a verified
    // installation is published or the original directory is restored first.
    if let Err(error) = crate::fs_guard::rename_with_retry(staging, destination) {
        return match crate::fs_guard::rename_with_retry(&previous, destination) {
            Ok(()) => Err(format!(
                "Runtime publication failed and the previous installation was restored: {error}"
            )),
            Err(restore) => Err(format!(
                "Runtime publication failed: {error}. The previous installation is retained at {}; restoration failed: {restore}",
                previous.display()
            )),
        };
    }
    Ok(Some(previous))
}

fn runtime_staging_required(expanded: u64) -> crate::Result<u64> {
    expanded
        .checked_add(16 * 1024 * 1024)
        .ok_or_else(|| "Runtime staging disk-space requirement overflowed.".into())
}

fn require_runtime_staging_space(parent: &Path, expanded: u64) -> crate::Result<()> {
    crate::startup_cancel::checkpoint()?;
    let required = runtime_staging_required(expanded)?;
    #[cfg(windows)]
    {
        let available = bonsai_windows_process::available_disk_bytes(parent).map_err(|error| {
            format!(
                "Cannot check storage for runtime setup in {}: {error}",
                parent.display()
            )
        })?;
        if available < required {
            return Err(format!(
                "Runtime setup needs at least {} MiB of free storage in {} to unpack its verified files; {} MiB is available. Free space and select Retry setup. Existing downloads and runtime files were kept.",
                required.div_ceil(1024 * 1024),
                parent.display(),
                available / (1024 * 1024),
            ));
        }
    }
    #[cfg(not(windows))]
    let _ = (parent, required);
    Ok(())
}

fn repair_inference(
    request: &Request,
    working: &Path,
    observe: &mut (impl FnMut(RepairActivity, Option<(&Path, u64)>) -> crate::Result<()> + ?Sized),
) -> crate::Result<Value> {
    let lock = read_lock(request.lock_path.as_deref(), INFERENCE)?;
    let files = inference_lock(&lock)?;
    let commit = text(&lock, "commit")?;
    let target = text(&lock, "target")?;
    let pin = &lock["asset"];
    let filename = text(pin, "filename")?;
    let destination = request
        .data_directory
        .join("inference")
        .join(commit)
        .join(target);
    validate_external_path(&destination).map_err(|error| error.to_string())?;
    let parent = destination
        .parent()
        .ok_or("Inference repair needs a parent.")?;
    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    validate_external_path(parent).map_err(|error| error.to_string())?;
    let _guard = crate::startup_cache::lock_file(&parent.join(".chat-runtime-setup.lock"))?;
    let expected: Vec<_> = files.iter().map(|file| PathBuf::from(&file.name)).collect();
    observe(RepairActivity::VerifyingExisting, None)?;
    if destination.exists()
        && let Ok(installed) = verify_inference(&lock, &files, &destination)
    {
        cleanup_invalid_runtime_directories(&destination, &expected)?;
        cleanup_obsolete_inference_downloads(&request.data_directory, filename)?;
        cleanup_obsolete_inference_installations(&request.data_directory, commit, target)?;
        return Ok(installed);
    }
    if destination.exists() {
        validate_repair_tree(
            &destination,
            &destination,
            &expected.iter().cloned().collect(),
            &BTreeSet::new(),
        )?;
    }
    let archive = request.data_directory.join("downloads").join(filename);
    let archive_bytes = pin["bytes"]
        .as_u64()
        .ok_or("Missing runtime archive length.")?;
    crate::startup_download::receive_repair_observed(
        text(pin, "url")?,
        &archive,
        archive_bytes,
        text(pin, "sha256")?,
        working,
        &mut |activity| observe(activity, Some((&archive, archive_bytes))),
    )?;
    cleanup_obsolete_inference_downloads(&request.data_directory, filename)?;
    observe(RepairActivity::Publishing, None)?;
    // Available space already excludes the retained invalid installation and
    // the downloaded archive. Only the fresh expanded staging files are added.
    require_runtime_staging_space(parent, files.iter().map(|file| file.bytes).sum())?;
    let staging = parent.join(format!(".staging-{}", crate::startup_process::unique()));
    let mut staging_guard = crate::fs_guard::TempDirGuard::new(staging.clone());
    prepare_inference_stage(&lock, &files, &archive, &staging)?;
    observe(RepairActivity::Publishing, None)?;
    let _previous = publish_repaired_runtime(&staging, &destination, &expected)?;
    staging_guard.disarm();
    observe(RepairActivity::VerifyingExisting, None)?;
    let installed = verify_inference(&lock, &files, &destination)?;
    cleanup_invalid_runtime_directories(&destination, &expected)?;
    cleanup_obsolete_inference_installations(&request.data_directory, commit, target)?;
    Ok(installed)
}

/// Automatic chat setup may restore only its selected locked runtime. The public
/// provisioning API continues to reject changed existing installations.
#[cfg(all(test, windows))]
pub(crate) fn prepare_chat_runtime(value: Value) -> crate::Result<Value> {
    prepare_chat_runtime_observed(value, &mut |_, _| Ok(()))
}

/// Reports selected chat-runtime work without observing unrelated provisioners.
pub(crate) fn prepare_chat_runtime_observed(
    value: Value,
    observe: &mut (impl FnMut(RepairActivity, Option<(&Path, u64)>) -> crate::Result<()> + ?Sized),
) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    validate_external_path(&request.data_directory).map_err(|error| error.to_string())?;
    if request.verify_only
        || request.include_capabilities
        || request.include_help
        || request.model != "All"
        || request.tts_quantization != "Q8_0"
    {
        return Err("Automatic runtime setup received unsupported provisioning options.".into());
    }
    if request.operation != Operation::Inference {
        return Err(
            "Automatic runtime setup requires the selected native inference runtime.".into(),
        );
    }
    let working = working_directory(&request)?;
    repair_inference(&request, &working, observe)
}

#[cfg(windows)]
fn capabilities(data: &Path) -> crate::Result<Value> {
    let (id, creation) = crate::cpu_check::parent_identity(None, None)?;
    crate::inference_capabilities::run(json!({"schemaVersion": 1,
        "dataDirectory": data, "parentProcessId": id, "parentCreationTimeFileTime": creation}))
}

#[cfg(not(windows))]
fn capabilities(_data: &Path) -> crate::Result<Value> {
    Err("Inference capability discovery requires Windows.".into())
}

fn reference_plan(data: &Path, selection: &str) -> crate::Result<Vec<Value>> {
    let selected = selection.to_ascii_lowercase();
    if !["all", "qwentts"].contains(&selected.as_str()) {
        return Err("Unsupported reference speech model selection.".into());
    }
    let model = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign";
    let revision = "5ecdb67327fd37bb2e042aab12ff7391903235d3";
    let names = [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer_config.json",
        "vocab.json",
        "model.safetensors",
        "preprocessor_config.json",
        "speech_tokenizer/config.json",
        "speech_tokenizer/configuration.json",
        "speech_tokenizer/model.safetensors",
        "speech_tokenizer/preprocessor_config.json",
    ];
    let lock: Value = serde_json::from_str(include_str!("../../qwen-tts/model.lock.json"))
        .map_err(|error| error.to_string())?;
    let files = lock["files"]
        .as_object()
        .ok_or("Invalid reference speech file inventory.")?;
    if lock["schema_version"] != 1
        || lock["model"] != model
        || lock["revision"] != revision
        || files.len() != names.len()
        || names.iter().any(|name| !files.contains_key(*name))
    {
        return Err("Invalid immutable reference speech model lock.".into());
    }
    let snapshot = data.join("speech/qwen-tts").join(revision);
    let mut plans = Vec::new();
    for (name, pin) in files {
        let url = format!("https://huggingface.co/{model}/resolve/{revision}/{name}");
        if pin["url"] != url
            || pin["bytes"]
                .as_u64()
                .is_none_or(|bytes| bytes == 0 || bytes > i64::MAX.unsigned_abs())
            || !is_lower_hex(text(pin, "sha256")?, 64)
        {
            return Err(
                "Reference speech artifact differs from its immutable URL, length or SHA-256."
                    .into(),
            );
        }
        plans.push(json!({"Name": name, "Path": snapshot.join(name), "Uri": url, "Bytes": pin["bytes"], "Sha256": pin["sha256"]}));
    }
    Ok(vec![
        json!({"Kind": "QwenTts", "SnapshotPath": snapshot, "Files": plans}),
    ])
}

fn snapshot_entries(snapshot: &Value, partial: bool) -> crate::Result<()> {
    let root = Path::new(text(snapshot, "SnapshotPath")?);
    validate_external_path(root).map_err(|error| error.to_string())?;
    if !root.exists() {
        return Ok(());
    }
    let files = snapshot["Files"]
        .as_array()
        .ok_or("Missing reference speech plan.")?;
    let names = files
        .iter()
        .map(|file| text(file, "Name"))
        .collect::<crate::Result<BTreeSet<_>>>()?;
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let metadata = fs::symlink_metadata(entry.path()).map_err(|error| error.to_string())?;
            if is_redirect(&metadata) {
                return Err("Reference speech snapshots cannot contain redirect entries.".into());
            }
            let path = entry.path();
            let relative = path
                .strip_prefix(root)
                .map_err(|error| error.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            if metadata.is_dir() {
                if !names
                    .iter()
                    .any(|name| name.starts_with(&format!("{relative}/")))
                {
                    return Err("Unexpected reference speech snapshot directory.".into());
                }
                pending.push(path);
            } else if !metadata.is_file()
                || !(names.contains(relative.as_str())
                    || partial
                        && relative
                            .strip_suffix(".partial")
                            .is_some_and(|name| names.contains(name))
                    || relative
                        .strip_suffix(".download.lock")
                        .is_some_and(|name| names.contains(name))
                    || !relative.contains('/')
                        && [
                            "README.md",
                            "LICENSE",
                            "LICENSE.txt",
                            "NOTICE",
                            "NOTICE.txt",
                            ".gitattributes",
                        ]
                        .contains(&relative.as_str()))
            {
                return Err("Unexpected reference speech snapshot file; preserve it outside the snapshot before retrying.".into());
            }
        }
    }
    Ok(())
}

fn reference_speech(request: &Request, working: &Path) -> crate::Result<Value> {
    let snapshots = reference_plan(&request.data_directory, &request.model)?;
    for snapshot in &snapshots {
        snapshot_entries(snapshot, !request.verify_only)?;
    }
    let mut result = json!({"Status": "verified", "TtsSnapshotPath": null, "TotalBytes": 0});
    let mut total = 0_u64;
    for snapshot in &snapshots {
        result["TtsSnapshotPath"] = snapshot["SnapshotPath"].clone();
        for file in snapshot["Files"]
            .as_array()
            .ok_or("Missing reference speech plan.")?
        {
            let pin = json!({"bytes": file["Bytes"], "sha256": file["Sha256"]});
            receive(
                request,
                &pin,
                text(file, "Uri")?,
                Path::new(text(file, "Path")?),
                working,
            )?;
            total = total
                .checked_add(file["Bytes"].as_u64().ok_or("Invalid speech length.")?)
                .ok_or("Reference speech artifact total overflow.")?;
        }
        // Download locks are persistent synchronization files, never model artifacts.
        snapshot_entries(snapshot, false)?;
    }
    result["TotalBytes"] = json!(total);
    Ok(result)
}

/// Provision or verify a selected locked artifact using native ownership and ZIP policy.
///
/// # Errors
/// Rejects unsafe paths, mutable or malformed locks, mismatched existing files,
/// invalid archives, unsupported options and failed bounded downloads/probes.
pub fn run(value: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    validate_external_path(&request.data_directory).map_err(|error| error.to_string())?;
    if request.source_path.is_some()
        && (request.operation != Operation::DaisyroseLora
            || request.lock_path.is_some()
            || request.verify_only)
        || request.lock_path.is_some()
            && !matches!(
                request.operation,
                Operation::Model
                    | Operation::DaisyroseLora
                    | Operation::Engine
                    | Operation::Inference
            )
        || request.include_capabilities
            && (request.operation != Operation::Inference || request.lock_path.is_some())
        || request.include_help && request.operation != Operation::Engine
        || request.model != "All"
            && !matches!(
                request.operation,
                Operation::Speech | Operation::SpeechReference
            )
        || request.tts_quantization != "Q8_0" && request.operation != Operation::Speech
        || request.nariq_variant.is_some() && request.operation != Operation::NariqModel
        || request.bonsai25_variant.is_some() && request.operation != Operation::Bonsai25Model
        || request.vision_projector.is_some() && request.operation != Operation::Mmproj
    {
        return Err("Provisioning options do not apply to the selected operation.".into());
    }
    let working = working_directory(&request)?;
    match request.operation {
        Operation::Model => model(&request, &working),
        Operation::NariqModel => nariq_model(&request, &working),
        Operation::Bonsai25Model => bonsai25_model(&request, &working),
        Operation::Adapter => adapter(&request, &working),
        Operation::DaisyroseLora => daisyrose_lora(&request, &working),
        Operation::ResidualDirection => residual_direction(&request, &working),
        Operation::Mmproj => mmproj(&request, &working),
        Operation::Engine => engine(&request, &working),
        Operation::Inference => inference(&request, &working),
        Operation::Speech => crate::native_startup::prepare_speech_models(
            &request.data_directory,
            &request.model,
            &request.tts_quantization,
            request.verify_only,
            false,
            &working,
        ),
        Operation::SpeechReference => reference_speech(&request, &working),
    }
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum ArtifactRequest {
    Path {
        path: PathBuf,
    },
    Arm64 {
        path: PathBuf,
    },
    Verify {
        path: PathBuf,
        bytes: u64,
        sha256: String,
    },
    #[serde(rename_all = "camelCase")]
    Receive {
        uri: String,
        path: PathBuf,
        bytes: u64,
        sha256: String,
        working_directory: PathBuf,
        timeout_seconds: Option<u64>,
    },
    RuntimeLock {
        path: Option<PathBuf>,
    },
}

/// Validate paths, verify/download a locked file or inspect a runtime lock in Rust.
///
/// # Errors
/// Rejects unsafe storage, unsupported requests, invalid identities and failed
/// bounded artifact transfer or verification. Existing files are never replaced.
pub fn artifact_run(value: Value) -> crate::Result<Value> {
    match serde_json::from_value(value).map_err(|error| error.to_string())? {
        ArtifactRequest::Path { path } => {
            validate_external_path(&path).map_err(|error| error.to_string())?;
            Ok(json!({"Path": path}))
        }
        ArtifactRequest::Arm64 { path } => {
            crate::startup_cache::assert_arm64(&path)?;
            Ok(json!({"Status": "verified", "Path": path, "Architecture": "Arm64"}))
        }
        ArtifactRequest::Verify {
            path,
            bytes,
            sha256,
        } => {
            crate::startup_download::verify(&path, bytes, &sha256)?;
            Ok(json!({"Status": "verified", "Path": path, "Bytes": bytes, "Sha256": sha256}))
        }
        ArtifactRequest::Receive {
            uri,
            path,
            bytes,
            sha256,
            working_directory,
            timeout_seconds,
        } => {
            let timeout = timeout_seconds.unwrap_or(7200);
            if !(1..=86400).contains(&timeout) {
                return Err("Artifact timeout must be between one and 86400 seconds.".into());
            }
            crate::startup_download::receive_with_timeout(
                &uri,
                &path,
                bytes,
                &sha256,
                &working_directory,
                std::time::Duration::from_secs(timeout),
            )?;
            Ok(json!({"Status": "verified", "Path": path, "Bytes": bytes, "Sha256": sha256}))
        }
        ArtifactRequest::RuntimeLock { path } => {
            let lock = read_lock(path.as_deref(), REFERENCE)?;
            model_lock(&lock)?;
            Ok(lock)
        }
    }
}

#[cfg(test)]
pub(super) fn build_synthetic_lora_gguf(target_base: &str, rank: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        let len = u64::try_from(s.len()).unwrap_or(0);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, key: &str, val: &str| {
        push_str(buf, key);
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(buf, val);
    };
    let push_kv_f32 = |buf: &mut Vec<u8>, key: &str, val: f32| {
        push_str(buf, key);
        buf.extend_from_slice(&6_u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, key: &str, val: u32| {
        push_str(buf, key);
        buf.extend_from_slice(&4_u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };

    let mut kv = Vec::new();
    push_kv_str(&mut kv, "general.architecture", "qwen35");
    push_kv_str(&mut kv, "general.type", "adapter");
    push_kv_str(&mut kv, "adapter.type", "lora");
    push_kv_f32(&mut kv, "adapter.lora.alpha", 16.0);
    push_kv_f32(&mut kv, "adapter.lora_alpha", 16.0);
    push_kv_u32(&mut kv, "general.alignment", 32);

    let a_name = format!("{target_base}.lora_a");
    let b_name = format!("{target_base}.lora_b");
    let elems_a = usize::try_from(4 * rank).unwrap_or(0);
    let elems_b = usize::try_from(rank * 3).unwrap_or(0);
    let a_bytes: Vec<u8> = std::iter::repeat_n(0x3c00_u16.to_le_bytes(), elems_a)
        .flatten()
        .collect();
    let b_bytes: Vec<u8> = std::iter::repeat_n(0x3800_u16.to_le_bytes(), elems_b)
        .flatten()
        .collect();

    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&2_u64.to_le_bytes());
    out.extend_from_slice(&6_u64.to_le_bytes());
    out.extend_from_slice(&kv);

    let a_offset = 0_u64;
    let b_offset = u64::try_from(a_bytes.len().next_multiple_of(32)).unwrap_or(0);
    for (name, dims, offset) in [
        (&a_name, [4_u64, rank], a_offset),
        (&b_name, [rank, 3_u64], b_offset),
    ] {
        push_str(&mut out, name);
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&dims[0].to_le_bytes());
        out.extend_from_slice(&dims[1].to_le_bytes());
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    let header_padded = out.len().next_multiple_of(32);
    out.resize(header_padded, 0);
    for data in [&a_bytes, &b_bytes] {
        out.extend_from_slice(data);
        let padded = data.len().next_multiple_of(32);
        out.resize(out.len() + (padded - data.len()), 0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_reference_metadata_and_memory_estimates_reconcile_with_artifact_lock()
    -> crate::Result<()> {
        let lock = read_lock(None, REFERENCE)?;
        let metadata: Value =
            serde_json::from_str(include_str!("../../../config/model.metadata.json"))
                .map_err(|error| error.to_string())?;
        let profile: Value =
            serde_json::from_str(include_str!("../../../config/profiles/reference-cpu.json"))
                .map_err(|error| error.to_string())?;
        assert_eq!(metadata["ModelRevision"], lock["model"]["revision"]);
        assert_eq!(metadata["ArtifactSha256"], lock["model"]["sha256"]);
        assert_eq!(metadata["FileBytes"], lock["model"]["bytes"]);
        assert_eq!(metadata["TensorPayloadRead"], false);
        let count = metadata["TensorTypeHistogram"]
            .as_array()
            .ok_or("Missing tensor histogram.")?
            .iter()
            .map(|row| {
                row["Count"]
                    .as_u64()
                    .ok_or_else(|| "Invalid tensor count.".to_owned())
            })
            .collect::<crate::Result<Vec<_>>>()?
            .iter()
            .sum::<u64>();
        assert_eq!(metadata["TensorCount"], count);
        assert_eq!(profile["launchEnabled"], false);
        assert_eq!(profile["estimatedWeightBytes"], lock["model"]["bytes"]);
        let ceiling = [
            "estimatedWeightBytes",
            "estimatedKvBytes",
            "estimatedRecurrentBytes",
            "estimatedRuntimeHeadroomBytes",
        ]
        .iter()
        .map(|name| {
            profile[*name]
                .as_u64()
                .ok_or_else(|| "Missing memory estimate.".to_owned())
        })
        .collect::<crate::Result<Vec<_>>>()?
        .iter()
        .sum::<u64>();
        assert_eq!(profile["serviceCeilingBytes"], ceiling);
        Ok(())
    }

    #[test]
    fn provisioning_rejects_inapplicable_and_custom_capability_options_before_io() {
        let data = std::env::temp_dir().join(format!(
            "Bonsai-Provision-RejectedOptions-{}",
            crate::startup_process::unique()
        ));
        for extra in [
            json!({"operation": "inference", "includeCapabilities": true, "lockPath": data.join("untrusted.json")}),
            json!({"operation": "model", "includeHelp": true}),
            json!({"operation": "adapter", "lockPath": data.join("untrusted.json")}),
            json!({"operation": "mmproj", "lockPath": data.join("untrusted.json")}),
            json!({"operation": "speech", "model": "Arbitrary"}),
            json!({"operation": "inference", "arguments": ["--tools"]}),
        ] {
            let mut request = extra;
            request["dataDirectory"] = json!(data);
            assert!(run(request).is_err());
        }
        assert!(!data.exists());
    }

    #[test]
    fn immutable_provisioning_locks_reject_mutable_and_unsafe_identities() -> crate::Result<()> {
        let original: Value = serde_json::from_str(REFERENCE).map_err(|error| error.to_string())?;
        model_lock(&original)?;
        for (pointer, value) in [
            ("/model/revision", json!("main")),
            ("/runtime/commit", json!("HEAD")),
            ("/model/filename", json!("../model.gguf")),
            (
                "/runtime/asset/url",
                json!("https://github.com/other/release.zip"),
            ),
            ("/model/bytes", json!(1.5)),
            ("/model/sha256", json!("bad")),
        ] {
            let mut invalid = original.clone();
            *invalid
                .pointer_mut(pointer)
                .ok_or("Missing lock fixture field.")? = value;
            assert!(model_lock(&invalid).is_err(), "{pointer}");
        }
        for invalid in [json!([]), json!(null), json!(true)] {
            assert!(model_lock(&invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn mmproj_provisioning_verifies_pin_and_rejects_missing_or_mismatched_file() -> crate::Result<()>
    {
        let data = std::env::temp_dir().join(format!(
            "Bonsai-Provision-Mmproj-{}",
            crate::startup_process::unique()
        ));
        for (projector, explicit) in [
            (bonsai_cpu_policy::default_vision_projector()?, None),
            (bonsai_cpu_policy::VisionProjector::Bonsai, Some("bonsai")),
            (bonsai_cpu_policy::VisionProjector::Zwz2, Some("zwz2")),
        ] {
            let artifact = bonsai_cpu_policy::vision_projector_artifact(&data, projector)?;
            let mut missing_req = json!({
                "operation": "mmproj",
                "dataDirectory": data,
                "verifyOnly": true,
            });
            if let Some(name) = explicit {
                missing_req["visionProjector"] = json!(name);
            }
            assert!(run(missing_req).is_err());
            fs::create_dir_all(artifact.path.parent().ok_or("Missing mmproj parent.")?)
                .map_err(|error| error.to_string())?;
            fs::write(&artifact.path, b"not a valid mmproj gguf")
                .map_err(|error| error.to_string())?;
            let mut mismatched_req = json!({
                "operation": "mmproj",
                "dataDirectory": data,
                "verifyOnly": true,
            });
            if let Some(name) = explicit {
                mismatched_req["visionProjector"] = json!(name);
            }
            assert!(run(mismatched_req).is_err());
        }
        assert!(
            run(json!({
                "operation": "model",
                "dataDirectory": data,
                "visionProjector": "zwz2",
                "verifyOnly": true,
            }))
            .is_err()
        );
        fs::remove_dir_all(&data).map_err(|error| error.to_string())
    }

    #[test]
    fn mmproj_short_circuits_verified_cache_without_acquiring_download_lock() -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-Mmproj-ShortCircuit-{}",
            crate::startup_process::unique()
        ));
        let data = root.join("data");
        let working = root.join("working");
        fs::create_dir_all(&data).map_err(|error| error.to_string())?;
        fs::create_dir_all(&working).map_err(|error| error.to_string())?;
        let _cleanup = crate::fs_guard::TempDirGuard::new(root);

        let default_projector = bonsai_cpu_policy::default_vision_projector()?;
        let default_artifact =
            bonsai_cpu_policy::vision_projector_artifact(&data, default_projector)?;
        fs::create_dir_all(
            default_artifact
                .path
                .parent()
                .ok_or("Missing mmproj parent.")?,
        )
        .map_err(|error| error.to_string())?;
        let download_lock = default_artifact.path.with_added_extension("download.lock");
        let _held_lock = crate::startup_cache::lock_file(&download_lock)?;

        let request = Request {
            operation: Operation::Mmproj,
            data_directory: data.clone(),
            lock_path: None,
            source_path: None,
            working_directory: Some(working.clone()),
            verify_only: false,
            include_capabilities: false,
            include_help: false,
            model: "All".into(),
            tts_quantization: "Q8_0".into(),
            nariq_variant: None,
            bonsai25_variant: None,
            vision_projector: None,
        };

        // When verify succeeds (even while `.download.lock` is held), receive is never invoked.
        let mut received = false;
        let receipt = mmproj_with(
            &request,
            &working,
            |path, bytes, sha| {
                assert_eq!(path, default_artifact.path);
                assert_eq!(bytes, default_artifact.bytes);
                assert_eq!(sha, default_artifact.sha256);
                Ok(())
            },
            |_, _, _, _, _| {
                received = true;
                Ok(())
            },
        )?;
        assert!(!received);
        assert_eq!(receipt["Status"], "verified");
        assert_eq!(receipt["VisionProjector"], default_projector.as_str());
        assert_eq!(receipt["MmprojPath"], json!(default_artifact.path));
        assert_eq!(receipt["Sha256"], default_artifact.sha256);

        // When verify fails and verify_only is false, receive IS invoked (and real receive contends on lock).
        let mut receive_calls = 0_usize;
        let zwz2_request = Request {
            vision_projector: Some(bonsai_cpu_policy::VisionProjector::Zwz2),
            ..request
        };
        let zwz2_artifact = bonsai_cpu_policy::vision_projector_artifact(
            &data,
            bonsai_cpu_policy::VisionProjector::Zwz2,
        )?;
        let zwz2_receipt = mmproj_with(
            &zwz2_request,
            &working,
            |_, _, _| Err("missing".into()),
            |url, path, bytes, sha, work| {
                receive_calls += 1;
                assert_eq!(url, zwz2_artifact.url);
                assert_eq!(path, zwz2_artifact.path);
                assert_eq!(bytes, zwz2_artifact.bytes);
                assert_eq!(sha, zwz2_artifact.sha256);
                assert_eq!(work, working);
                Ok(())
            },
        )?;
        assert_eq!(receive_calls, 1);
        assert_eq!(zwz2_receipt["VisionProjector"], "zwz2");

        // Verify-only propagates verification failure without calling receive.
        let verify_only_request = Request {
            verify_only: true,
            ..zwz2_request
        };
        let mut verify_only_received = false;
        assert!(
            mmproj_with(
                &verify_only_request,
                &working,
                |_, _, _| Err("missing".into()),
                |_, _, _, _, _| {
                    verify_only_received = true;
                    Ok(())
                },
            )
            .is_err()
        );
        assert!(!verify_only_received);

        Ok(())
    }

    #[test]
    fn inference_release_lock_rejects_missing_duplicate_and_unbound_files() -> crate::Result<()> {
        let original: Value = serde_json::from_str(INFERENCE).map_err(|error| error.to_string())?;
        assert_eq!(
            inference_lock(&original)?.len(),
            original["files"]
                .as_array()
                .ok_or("Missing inventory.")?
                .len()
        );
        for change in 0..5 {
            let mut invalid = original.clone();
            match change {
                0 => invalid["commit"] = json!("main"),
                1 => invalid["files"][0]["name"] = json!("../escape.exe"),
                2 => invalid["files"][0] = invalid["files"][1].clone(),
                3 => invalid["asset"]["url"] = json!("https://example.invalid/archive.zip"),
                _ => invalid["files"][0]["bytes"] = json!(536_870_913_u64),
            }
            assert!(inference_lock(&invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn reference_speech_selection_keeps_only_the_current_tts_reference() -> crate::Result<()> {
        let root = std::env::temp_dir().join("Bonsai-reference-plan-only");
        let all = reference_plan(&root, "All")?;
        assert_eq!(all.len(), 1);
        assert_eq!(all[0]["Kind"], "QwenTts");
        assert_eq!(all, reference_plan(&root, "QwenTts")?);
        assert!(reference_plan(&root, "Canary").is_err());
        assert!(reference_plan(&root, "CanaryTokenizer").is_err());
        Ok(())
    }

    #[cfg(windows)]
    fn repair_from_cached_archive_with_progress(request: Value) -> crate::Result<Value> {
        let mut activities = Vec::new();
        let repaired =
            prepare_chat_runtime_observed(request.clone(), &mut |activity, artifact| {
                activities.push((activity, artifact.is_some()));
                Ok(())
            })?;
        assert!(activities.contains(&(RepairActivity::VerifyingExisting, true)));
        assert!(activities.contains(&(RepairActivity::Publishing, false)));
        assert!(
            !activities
                .iter()
                .any(|(activity, _)| matches!(activity, RepairActivity::Downloading { .. })),
            "Repair from a cached archive must report local preparation without a download"
        );
        activities.clear();
        prepare_chat_runtime_observed(request, &mut |activity, artifact| {
            activities.push((activity, artifact.is_some()));
            Ok(())
        })?;
        assert_eq!(activities, [(RepairActivity::VerifyingExisting, false)]);
        Ok(repaired)
    }

    #[cfg(windows)]
    #[test]
    fn inference_installation_verifies_cached_archive_and_rejects_changed_workers()
    -> crate::Result<()> {
        use sha2::{Digest as _, Sha256};
        use std::io::Cursor;
        use zip::{ZipWriter, write::SimpleFileOptions};

        let root = std::env::temp_dir().join(format!(
            "Bonsai-InferenceInstall-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir_all(root.join("downloads")).map_err(|error| error.to_string())?;
        let mut image = vec![0; 128];
        image[..2].copy_from_slice(b"MZ");
        image[60..64].copy_from_slice(&64_u32.to_le_bytes());
        image[64..70].copy_from_slice(&[b'P', b'E', 0, 0, 0x64, 0xaa]);
        let names = [
            "prism-inference.exe",
            "bonsai-token-worker.exe",
            "bonsai-swift-worker.exe",
            "prism-inference-server.exe",
        ];
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        for name in names {
            zip.start_file(name, SimpleFileOptions::default())
                .map_err(|error| error.to_string())?;
            zip.write_all(&image).map_err(|error| error.to_string())?;
        }
        let bytes = zip
            .finish()
            .map_err(|error| error.to_string())?
            .into_inner();
        let filename = "prism-inference-0.1.0-aarch64-pc-windows-msvc.zip";
        let old_archive = root
            .join("downloads")
            .join("prism-inference-0.0.9-aarch64-pc-windows-msvc.zip");
        let old_partial = root
            .join("downloads")
            .join("prism-inference-0.0.9-aarch64-pc-windows-msvc.zip.partial");
        let old_lock = root
            .join("downloads")
            .join("prism-inference-0.0.9-aarch64-pc-windows-msvc.zip.download.lock");
        let publisher_archive = root
            .join("downloads")
            .join("llama-prism-b10787-73bfe6c-bin-win-cpu-arm64.zip");
        fs::write(&old_archive, b"old archive").map_err(|error| error.to_string())?;
        fs::write(&old_partial, b"old partial").map_err(|error| error.to_string())?;
        fs::write(&old_lock, []).map_err(|error| error.to_string())?;
        fs::write(&publisher_archive, b"publisher archive").map_err(|error| error.to_string())?;
        fs::write(root.join("downloads").join(filename), &bytes)
            .map_err(|error| error.to_string())?;
        let lock = json!({"schemaVersion": 1, "package": "prism-inference", "version": "0.1.0",
            "repository": "https://github.com/symbiogenesis/prism-inference", "release": "v0.1.0",
            "commit": "1234567890123456789012345678901234567890", "target": "aarch64-pc-windows-msvc",
            "asset": {"filename": filename, "bytes": bytes.len(), "sha256": crate::identity::hex(&Sha256::digest(&bytes)),
                "url": format!("https://github.com/symbiogenesis/prism-inference/releases/download/v0.1.0/{filename}")},
            "files": names.iter().map(|name| json!({"name": name, "bytes": image.len(), "sha256": crate::identity::hex(&Sha256::digest(&image))})).collect::<Vec<_>>()});
        let lock_path = root.join("lock.json");
        fs::write(
            &lock_path,
            serde_json::to_vec(&lock).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let mut request = json!({"operation": "inference", "dataDirectory": root, "lockPath": lock_path, "verifyOnly": true});
        assert!(run(request.clone()).is_err());
        assert!(!root.join("inference").exists());
        assert!(old_archive.is_file());
        request["verifyOnly"] = json!(false);
        let installed = run(request.clone())?;
        assert_eq!(installed["Verified"], true);
        assert!(!old_archive.exists());
        assert!(!old_partial.exists());
        assert!(!old_lock.exists());
        assert!(root.join("downloads").join(filename).is_file());
        assert!(publisher_archive.is_file());
        request["verifyOnly"] = json!(true);
        assert_eq!(run(request.clone())?["Directory"], installed["Directory"]);
        let worker = Path::new(text(&installed, "SwiftWorker")?);
        fs::write(worker, b"changed worker").map_err(|error| error.to_string())?;
        assert!(run(request.clone()).is_err());
        assert_eq!(
            fs::read(worker).map_err(|error| error.to_string())?,
            b"changed worker"
        );
        request["verifyOnly"] = json!(false);
        let repaired = repair_from_cached_archive_with_progress(request.clone())?;
        assert_eq!(repaired["Verified"], true);
        assert_eq!(fs::read(worker).map_err(|error| error.to_string())?, image);
        assert!(
            fs::read_dir(
                worker
                    .parent()
                    .ok_or("Worker has no parent.")?
                    .parent()
                    .ok_or("Runtime has no parent.")?
            )
            .map_err(|error| error.to_string())?
            .all(|entry| entry.is_ok_and(|entry| !entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with(".invalid-runtime-"))))
        );

        fs::remove_file(worker).map_err(|error| error.to_string())?;
        assert_eq!(prepare_chat_runtime(request.clone())?["Verified"], true);
        fs::write(worker, b"changed again").map_err(|error| error.to_string())?;
        let unexpected = worker.with_file_name("owner-notes.txt");
        fs::write(&unexpected, b"keep owner data").map_err(|error| error.to_string())?;
        let error = prepare_chat_runtime(request)
            .err()
            .ok_or("Unexpected runtime data was replaced.")?;
        assert!(error.contains("unexpected entry"));
        assert_eq!(
            fs::read(worker).map_err(|error| error.to_string())?,
            b"changed again"
        );
        assert_eq!(
            fs::read(unexpected).map_err(|error| error.to_string())?,
            b"keep owner data"
        );
        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn runtime_setup_publication_rejects_unknown_entries_and_restores_on_publish_failure()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-RuntimeRepair-{}",
            crate::startup_process::unique()
        ));
        let destination = root.join("runtime");
        let staging = root.join("verified-stage");
        fs::create_dir_all(&destination).map_err(|error| error.to_string())?;
        fs::create_dir(&staging).map_err(|error| error.to_string())?;
        fs::write(destination.join("engine.exe"), b"old").map_err(|error| error.to_string())?;
        fs::write(destination.join("owner.txt"), b"preserve").map_err(|error| error.to_string())?;
        fs::write(staging.join("engine.exe"), b"verified").map_err(|error| error.to_string())?;
        let expected = [PathBuf::from("engine.exe")];
        let error = publish_repaired_runtime(&staging, &destination, &expected)
            .err()
            .ok_or("Unexpected file did not block replacement.")?;
        assert!(error.contains("unexpected entry"));
        assert_eq!(
            fs::read(destination.join("owner.txt")).map_err(|error| error.to_string())?,
            b"preserve"
        );
        fs::remove_file(destination.join("owner.txt")).map_err(|error| error.to_string())?;
        let error = publish_repaired_runtime(&root.join("missing-stage"), &destination, &expected)
            .err()
            .ok_or("Missing staging unexpectedly published.")?;
        assert!(error.contains("previous installation was restored"));
        assert_eq!(
            fs::read(destination.join("engine.exe")).map_err(|error| error.to_string())?,
            b"old"
        );
        let previous = publish_repaired_runtime(&staging, &destination, &expected)?
            .ok_or("Previous runtime was not retained.")?;
        assert_eq!(
            fs::read(destination.join("engine.exe")).map_err(|error| error.to_string())?,
            b"verified"
        );
        assert_eq!(
            fs::read(previous.join("engine.exe")).map_err(|error| error.to_string())?,
            b"old"
        );
        assert!(!staging.exists());
        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn invalid_runtime_cleanup_removes_known_backups_and_preserves_other_data() -> crate::Result<()>
    {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-RuntimeCleanup-{}",
            crate::startup_process::unique()
        ));
        let destination = root.join("current");
        let scoped = root.join(".invalid-runtime-current-123-456-1");
        let other_scope = root.join(".invalid-runtime-other-123-456-2");
        let unrelated = root.join(".invalid-runtime-owner-notes");
        let older = root.join("other-immutable-commit");
        for path in [&destination, &scoped, &other_scope, &unrelated, &older] {
            fs::create_dir_all(path).map_err(|error| error.to_string())?;
            fs::write(path.join("engine.exe"), b"keep").map_err(|error| error.to_string())?;
        }
        let expected = [PathBuf::from("engine.exe")];
        cleanup_invalid_runtime_directories(&destination, &expected)?;
        assert!(!scoped.exists());
        assert!(other_scope.join("engine.exe").is_file());
        assert!(destination.join("engine.exe").is_file());
        assert!(unrelated.join("engine.exe").is_file());
        assert!(older.join("engine.exe").is_file());

        fs::create_dir(&scoped).map_err(|error| error.to_string())?;
        fs::write(scoped.join("owner.txt"), b"keep owner data")
            .map_err(|error| error.to_string())?;
        // Unknown files must not block this verified runtime's startup.
        cleanup_invalid_runtime_directories(&destination, &expected)?;
        assert_eq!(
            fs::read(scoped.join("owner.txt")).map_err(|error| error.to_string())?,
            b"keep owner data"
        );
        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn inference_staging_space_includes_reserve_and_rejects_overflow() -> crate::Result<()> {
        let expanded = 1024;
        assert_eq!(
            runtime_staging_required(expanded)?,
            expanded + 16 * 1024 * 1024
        );
        assert!(runtime_staging_required(u64::MAX).is_err());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn inference_archive_rejects_traversal_nested_entries_and_duplicate_inventory()
    -> crate::Result<()> {
        use sha2::{Digest as _, Sha256};
        use std::io::Cursor;
        use zip::{ZipWriter, write::SimpleFileOptions};

        let root = std::env::temp_dir().join(format!(
            "Bonsai-InferenceArchive-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let names = [
            "prism-inference.exe",
            "bonsai-token-worker.exe",
            "bonsai-swift-worker.exe",
            "prism-inference-server.exe",
        ];
        let files = names
            .iter()
            .map(|name| InferenceFile {
                name: (*name).into(),
                bytes: 1,
                sha256: crate::identity::hex(&Sha256::digest([0])),
            })
            .collect::<Vec<_>>();
        for (index, first) in [
            "../escape.exe",
            "bonsai-token-worker.exe",
            "nested/prism-inference.exe",
        ]
        .iter()
        .enumerate()
        {
            let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
            // ZIP 9 rejects duplicate names when writing. Corrupt a same-size
            // alias after finishing to exercise duplicate intake explicitly.
            let alias = "xonsai-token-worker.exe";
            let first_name = if *first == names[1] { alias } else { *first };
            for name in [first_name, names[1], names[2], names[3]] {
                archive
                    .start_file(name, SimpleFileOptions::default())
                    .map_err(|error| error.to_string())?;
                archive.write_all(&[0]).map_err(|error| error.to_string())?;
            }
            let mut bytes = archive
                .finish()
                .map_err(|error| error.to_string())?
                .into_inner();
            if *first == names[1] {
                let mut offset = 0;
                while let Some(position) = bytes[offset..]
                    .windows(alias.len())
                    .position(|part| part == alias.as_bytes())
                {
                    let start = offset + position;
                    bytes[start..start + alias.len()].copy_from_slice(names[1].as_bytes());
                    offset = start + alias.len();
                }
            }
            let archive_path = root.join(format!("archive-{index}.zip"));
            fs::write(&archive_path, &bytes).map_err(|error| error.to_string())?;
            let pin = json!({"bytes": bytes.len(), "sha256": crate::identity::hex(&Sha256::digest(&bytes))});
            assert!(
                prepare_inference_stage(
                    &json!({"asset": pin}),
                    &files,
                    &archive_path,
                    &root.join(format!("staging-{index}")),
                )
                .is_err()
            );
            assert!(!root.join("escape.exe").exists());
            assert!(!root.join(format!("staging-{index}")).exists());
        }
        // Reject duplicate central-directory names even when the coalesced count matches `files.len()`.
        let mut coalesced_dup = ZipWriter::new(Cursor::new(Vec::new()));
        let alias = "xonsai-token-worker.exe";
        for name in [alias, names[0], names[1], names[2], names[3]] {
            coalesced_dup
                .start_file(name, SimpleFileOptions::default())
                .map_err(|error| error.to_string())?;
            coalesced_dup
                .write_all(&[0])
                .map_err(|error| error.to_string())?;
        }
        let mut coalesced_bytes = coalesced_dup
            .finish()
            .map_err(|error| error.to_string())?
            .into_inner();
        let central_name = coalesced_bytes
            .windows(alias.len())
            .rposition(|part| part == alias.as_bytes())
            .ok_or("Missing fixture central directory name.")?;
        coalesced_bytes[central_name..central_name + alias.len()]
            .copy_from_slice(names[1].as_bytes());
        let dup_archive =
            ZipArchive::new(Cursor::new(&coalesced_bytes)).map_err(|error| error.to_string())?;
        assert!(dup_archive.has_duplicate_names());
        assert_eq!(dup_archive.len(), files.len());
        let dup_path = root.join("archive-coalesced-dup.zip");
        fs::write(&dup_path, &coalesced_bytes).map_err(|error| error.to_string())?;
        let dup_pin = json!({
            "bytes": coalesced_bytes.len(),
            "sha256": crate::identity::hex(&Sha256::digest(&coalesced_bytes))
        });
        assert!(
            prepare_inference_stage(
                &json!({"asset": dup_pin}),
                &files,
                &dup_path,
                &root.join("staging-coalesced-dup"),
            )
            .is_err()
        );
        assert!(!root.join("staging-coalesced-dup").exists());
        // Reject corrupt entry hash and non-ARM64 executable bytes during inline stage extraction.
        let mut wrong_hash_zip = ZipWriter::new(Cursor::new(Vec::new()));
        let mut non_arm64_image = vec![0; 128];
        non_arm64_image[..2].copy_from_slice(b"MZ");
        non_arm64_image[60..64].copy_from_slice(&64_u32.to_le_bytes());
        non_arm64_image[64..70].copy_from_slice(&[b'P', b'E', 0, 0, 0x64, 0x86]);
        for name in names {
            wrong_hash_zip
                .start_file(name, SimpleFileOptions::default())
                .map_err(|error| error.to_string())?;
            wrong_hash_zip
                .write_all(&non_arm64_image)
                .map_err(|error| error.to_string())?;
        }
        let non_arm64_bytes = wrong_hash_zip
            .finish()
            .map_err(|error| error.to_string())?
            .into_inner();
        let non_arm64_archive = root.join("non-arm64.zip");
        fs::write(&non_arm64_archive, &non_arm64_bytes).map_err(|error| error.to_string())?;
        let non_arm64_pin = json!({
            "bytes": non_arm64_bytes.len(),
            "sha256": crate::identity::hex(&Sha256::digest(&non_arm64_bytes))
        });
        // First reject hash mismatch against expected[0].
        let mismatch_files = names
            .iter()
            .map(|name| InferenceFile {
                name: (*name).into(),
                bytes: u64::try_from(non_arm64_image.len()).unwrap_or(0),
                sha256: "0".repeat(64),
            })
            .collect::<Vec<_>>();
        let mismatch_stage = root.join("staging-mismatch");
        assert!(
            prepare_inference_stage(
                &json!({"asset": non_arm64_pin}),
                &mismatch_files,
                &non_arm64_archive,
                &mismatch_stage,
            )
            .is_err()
        );
        assert!(!mismatch_stage.exists());
        // Now match hash but fail ARM64 PE machine check.
        let bad_arch_files = names
            .iter()
            .map(|name| InferenceFile {
                name: (*name).into(),
                bytes: u64::try_from(non_arm64_image.len()).unwrap_or(0),
                sha256: crate::identity::hex(&Sha256::digest(&non_arm64_image)),
            })
            .collect::<Vec<_>>();
        let bad_arch_stage = root.join("staging-bad-arch");
        assert!(
            prepare_inference_stage(
                &json!({"asset": non_arm64_pin}),
                &bad_arch_files,
                &non_arm64_archive,
                &bad_arch_stage,
            )
            .is_err()
        );
        assert!(!bad_arch_stage.exists());
        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[cfg(windows)]
    #[test]
    fn reference_speech_snapshot_rejects_extra_files_and_incomplete_cache_entries()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-ReferenceInventory-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let snapshot = json!({"SnapshotPath": root, "Files": [{"Name": "model.bin"}, {"Name": "codec/config.json"}]});
        fs::write(root.join("model.bin.partial"), b"partial").map_err(|error| error.to_string())?;
        snapshot_entries(&snapshot, true)?;
        assert!(snapshot_entries(&snapshot, false).is_err());
        fs::remove_file(root.join("model.bin.partial")).map_err(|error| error.to_string())?;
        fs::write(root.join("model.bin.download.lock"), []).map_err(|error| error.to_string())?;
        snapshot_entries(&snapshot, false)?;
        fs::write(root.join("unreviewed.bin"), []).map_err(|error| error.to_string())?;
        assert!(snapshot_entries(&snapshot, true).is_err());
        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[cfg(windows)]
    #[test]
    fn obsolete_prism_inference_downloads_and_installations_are_cleared_after_verified_upgrade()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-ObsoleteInferenceCleanup-{}",
            crate::startup_process::unique()
        ));
        let downloads = root.join("downloads");
        let inference = root.join("inference");
        fs::create_dir_all(&downloads).map_err(|error| error.to_string())?;
        fs::create_dir_all(&inference).map_err(|error| error.to_string())?;

        let current_archive = "prism-inference-0.1.41-aarch64-pc-windows-msvc.zip";
        let old_archive = downloads.join("prism-inference-0.1.27-aarch64-pc-windows-msvc.zip");
        let old_partial =
            downloads.join("prism-inference-0.1.27-aarch64-pc-windows-msvc.zip.partial");
        let old_lock =
            downloads.join("prism-inference-0.1.27-aarch64-pc-windows-msvc.zip.download.lock");
        let locked_archive = downloads.join("prism-inference-0.1.26-aarch64-pc-windows-msvc.zip");
        let locked_sentinel =
            downloads.join("prism-inference-0.1.26-aarch64-pc-windows-msvc.zip.download.lock");
        let directory_at_archive_name =
            downloads.join("prism-inference-0.1.25-aarch64-pc-windows-msvc.zip");
        let publisher = downloads.join("llama-prism-b10787-73bfe6c-bin-win-cpu-arm64.zip");
        let current = downloads.join(current_archive);
        let current_lock = downloads.join(format!("{current_archive}.download.lock"));

        for path in [
            &old_archive,
            &old_partial,
            &old_lock,
            &locked_archive,
            &publisher,
            &current,
            &current_lock,
        ] {
            fs::write(path, b"archive").map_err(|error| error.to_string())?;
        }
        fs::create_dir(&directory_at_archive_name).map_err(|error| error.to_string())?;
        let held_download_lock = crate::startup_cache::lock_file(&locked_sentinel)?;

        cleanup_obsolete_inference_downloads(&root, current_archive)?;
        assert!(!old_archive.exists());
        assert!(!old_partial.exists());
        assert!(!old_lock.exists());
        assert!(locked_archive.is_file());
        assert!(locked_sentinel.is_file());
        assert!(directory_at_archive_name.is_dir());
        assert!(publisher.is_file());
        assert!(current.is_file());
        assert!(current_lock.is_file());

        drop(held_download_lock);
        cleanup_obsolete_inference_downloads(&root, current_archive)?;
        assert!(!locked_archive.exists());
        assert!(!locked_sentinel.exists());

        let current_commit = "3bc76f135bf23c538b3bb789aef382143ff36839";
        let old_commit = "1429a33772089dfd3a50a96c698b9dbe0b36836a";
        let owner_commit = "abcdef0123456789abcdef0123456789abcdef01";
        let target = "aarch64-pc-windows-msvc";

        let current_dir = inference.join(current_commit).join(target);
        let old_dir = inference.join(old_commit).join(target);
        let owner_dir = inference.join(owner_commit).join(target);
        for dir in [&current_dir, &old_dir, &owner_dir] {
            fs::create_dir_all(dir).map_err(|error| error.to_string())?;
            fs::write(dir.join("prism-inference.exe"), b"exe")
                .map_err(|error| error.to_string())?;
        }
        fs::write(
            inference.join(old_commit).join(".chat-runtime-setup.lock"),
            [],
        )
        .map_err(|error| error.to_string())?;
        fs::write(owner_dir.join("owner.txt"), b"keep").map_err(|error| error.to_string())?;

        cleanup_obsolete_inference_installations(&root, current_commit, target)?;
        assert!(current_dir.join("prism-inference.exe").is_file());
        assert!(!inference.join(old_commit).exists());
        assert!(owner_dir.join("owner.txt").is_file());

        // Read-only obsolete installation is cleaned up instead of failing startup.
        let ro_commit = "2429a33772089dfd3a50a96c698b9dbe0b36836b";
        let ro_dir = inference.join(ro_commit).join(target);
        fs::create_dir_all(&ro_dir).map_err(|error| error.to_string())?;
        let ro_exe = ro_dir.join("prism-inference.exe");
        fs::write(&ro_exe, b"exe").map_err(|error| error.to_string())?;
        #[cfg(windows)]
        {
            let mut perms = fs::metadata(&ro_exe)
                .map_err(|error| error.to_string())?
                .permissions();
            perms.set_readonly(true);
            fs::set_permissions(&ro_exe, perms).map_err(|error| error.to_string())?;
        }
        cleanup_obsolete_inference_installations(&root, current_commit, target)?;
        assert!(!inference.join(ro_commit).exists());

        // Actively open/locked obsolete download and installation exe are deferred (Ok(())),
        // while unlocked obsolete siblings are removed.
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            let locked_dl = downloads.join("prism-inference-0.1.24-aarch64-pc-windows-msvc.zip");
            let unlocked_dl = downloads.join("prism-inference-0.1.23-aarch64-pc-windows-msvc.zip");
            fs::write(&locked_dl, b"dl").map_err(|e| e.to_string())?;
            fs::write(&unlocked_dl, b"dl").map_err(|e| e.to_string())?;
            let dl_guard = OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&locked_dl)
                .map_err(|e| e.to_string())?;

            let locked_commit = "3429a33772089dfd3a50a96c698b9dbe0b36836c";
            let unlocked_commit = "4429a33772089dfd3a50a96c698b9dbe0b36836d";
            let locked_exe = inference
                .join(locked_commit)
                .join(target)
                .join("prism-inference.exe");
            let unlocked_exe = inference
                .join(unlocked_commit)
                .join(target)
                .join("prism-inference.exe");
            fs::create_dir_all(locked_exe.parent().ok_or("missing parent")?)
                .map_err(|e| e.to_string())?;
            fs::create_dir_all(unlocked_exe.parent().ok_or("missing parent")?)
                .map_err(|e| e.to_string())?;
            fs::write(&locked_exe, b"exe").map_err(|e| e.to_string())?;
            fs::write(&unlocked_exe, b"exe").map_err(|e| e.to_string())?;
            let exe_guard = OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&locked_exe)
                .map_err(|e| e.to_string())?;

            cleanup_obsolete_inference_downloads(&root, current_archive)?;
            cleanup_obsolete_inference_installations(&root, current_commit, target)?;
            assert!(locked_dl.exists());
            assert!(!unlocked_dl.exists());
            assert!(locked_exe.exists());
            assert!(!inference.join(unlocked_commit).exists());

            drop(dl_guard);
            drop(exe_guard);
        }

        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn working_directory_drops_generated_temp_and_preserves_explicit_dir() -> crate::Result<()> {
        let explicit = std::env::temp_dir().join(format!(
            "Bonsai-ExplicitWork-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&explicit).map_err(|error| error.to_string())?;
        let mut _explicit_cleanup = crate::fs_guard::TempDirGuard::new(explicit.clone());

        let base_request = Request {
            operation: Operation::Inference,
            data_directory: explicit.clone(),
            lock_path: None,
            source_path: None,
            working_directory: None,
            verify_only: true,
            include_capabilities: false,
            include_help: false,
            model: "All".into(),
            tts_quantization: "Q8_0".into(),
            nariq_variant: None,
            bonsai25_variant: None,
            vision_projector: None,
        };
        let generated_path = {
            let working = working_directory(&base_request)?;
            fs::create_dir(&*working).map_err(|error| error.to_string())?;
            fs::write(working.join("scratch.tmp"), b"temp").map_err(|error| error.to_string())?;
            assert!(working.exists());
            working.to_path_buf()
        };
        assert!(!generated_path.exists());

        let mut explicit_request = base_request;
        explicit_request.working_directory = Some(explicit.clone());
        {
            let working = working_directory(&explicit_request)?;
            assert_eq!(&*working, explicit.as_path());
        }
        assert!(explicit.is_dir());
        _explicit_cleanup
            .cleanup()
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn daisyrose_lora_provisioning_rejects_absent_default_and_verifies_candidate_locks()
    -> crate::Result<()> {
        use sha2::{Digest as _, Sha256};

        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-DaisyRose-{}",
            crate::startup_process::unique()
        ));
        let data = root.join("data");

        // Verify-only in a clean directory cannot create or download an adapter,
        // regardless of whether the compiled lock contains a hosted source.
        assert!(
            run(json!({
                "operation": "daisyrose-lora",
                "dataDirectory": data,
                "verifyOnly": true,
            }))
            .is_err()
        );
        assert!(!data.exists());

        // Reject inapplicable provisioning options for daisyrose-lora.
        for bad in [
            json!({"operation": "daisyrose-lora", "dataDirectory": data, "includeHelp": true}),
            json!({"operation": "daisyrose-lora", "dataDirectory": data, "includeCapabilities": true}),
            json!({"operation": "daisyrose-lora", "dataDirectory": data, "model": "QwenTts"}),
            json!({"operation": "daisyrose-lora", "dataDirectory": data, "ttsQuantization": "Q4_K_M"}),
        ] {
            assert!(run(bad).is_err());
        }

        fs::create_dir_all(&data).map_err(|error| error.to_string())?;
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let filename = "daisyrose-candidate.gguf";
        let adapter_dir = data.join("adapters").join(rev);
        fs::create_dir_all(&adapter_dir).map_err(|error| error.to_string())?;
        let adapter_path = adapter_dir.join(filename);
        let gguf_bytes = build_synthetic_lora_gguf("blk.0.ffn_down.weight", 4);
        fs::write(&adapter_path, &gguf_bytes).map_err(|error| error.to_string())?;
        let sha = crate::identity::hex(&Sha256::digest(&gguf_bytes));
        let swift_model_sha = "5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5";
        let url = format!(
            "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/{rev}/gguf/{filename}"
        );
        let candidate_lock = json!({
            "schemaVersion": 1,
            "envelope": "npu-friendly",
            "dtype": "f16",
            "maxRank": 4,
            "targetCount": 1,
            "bytes": gguf_bytes.len(),
            "sha256": sha,
            "baseModelSha256": swift_model_sha,
            "source": {
                "host": "huggingface",
                "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                "revision": rev,
                "path": format!("gguf/{filename}"),
                "filename": filename,
                "url": url,
                "license": "Apache-2.0"
            },
            "defaultEnabled": false
        });
        let lock_path = root.join("daisyrose.lock.json");
        fs::write(
            &lock_path,
            serde_json::to_vec(&candidate_lock).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;

        let receipt = run(json!({
            "operation": "daisyrose-lora",
            "dataDirectory": data,
            "lockPath": lock_path,
            "verifyOnly": true,
        }))?;
        assert_eq!(receipt["Status"], "verified");
        assert_eq!(receipt["Envelope"], "npu-friendly");
        assert_eq!(receipt["MaxRank"], 4);
        assert_eq!(receipt["TargetCount"], 1);
        assert_eq!(receipt["Sha256"], sha);

        let mut pq2_lock = candidate_lock.clone();
        let pq2_sha256 = bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256();
        pq2_lock["baseModelSha256"] = json!(pq2_sha256);
        let pq2_lock_path = root.join("daisyrose-pq2.lock.json");
        fs::write(&pq2_lock_path, pq2_lock.to_string()).map_err(|error| error.to_string())?;
        let pq2_request = json!({
            "operation": "daisyrose-lora",
            "dataDirectory": data,
            "lockPath": pq2_lock_path,
            "verifyOnly": true,
        });
        let pq2_receipt = run(pq2_request.clone())?;
        assert_eq!(pq2_receipt["BaseModelSha256"], pq2_sha256);
        assert_eq!(pq2_receipt["Bytes"], gguf_bytes.len());
        assert_eq!(pq2_receipt["Sha256"], sha);
        let mut cached_request = pq2_request.clone();
        cached_request["verifyOnly"] = json!(false);
        assert_eq!(run(cached_request)?, pq2_receipt);

        pq2_lock["defaultEnabled"] = json!(true);
        pq2_lock["defaultScaleTenths"] = json!(10);
        fs::write(&pq2_lock_path, pq2_lock.to_string()).map_err(|error| error.to_string())?;
        assert_eq!(run(pq2_request.clone())?, pq2_receipt);

        pq2_lock["baseModelSha256"] = json!(bonsai_cpu_policy::Bonsai25Variant::Ptq1.sha256());
        fs::write(&pq2_lock_path, pq2_lock.to_string()).map_err(|error| error.to_string())?;
        assert!(run(pq2_request).is_err());

        // Verify immutable github-release lock provenance without requiring HF tokens.
        let gh_rel_tag = "v0.1.0-daisyrose-r4";
        let gh_rel_url = format!(
            "https://github.com/symbiogenesis/DaisyRose-Swift-LoRA/releases/download/{gh_rel_tag}/{filename}"
        );
        let gh_rel_lock = json!({
            "schemaVersion": 1,
            "envelope": "npu-friendly",
            "dtype": "f16",
            "maxRank": 4,
            "targetCount": 1,
            "bytes": gguf_bytes.len(),
            "sha256": sha,
            "baseModelSha256": swift_model_sha,
            "source": {
                "host": "github-release",
                "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                "release": gh_rel_tag,
                "revision": rev,
                "path": filename,
                "filename": filename,
                "url": gh_rel_url,
                "license": "Apache-2.0"
            },
            "defaultEnabled": false
        });
        let gh_rel_lock_path = root.join("daisyrose-gh-release.lock.json");
        fs::write(
            &gh_rel_lock_path,
            serde_json::to_vec(&gh_rel_lock).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let gh_rel_receipt = run(json!({
            "operation": "daisyrose-lora",
            "dataDirectory": data,
            "lockPath": gh_rel_lock_path,
            "verifyOnly": true,
        }))?;
        assert_eq!(gh_rel_receipt["Status"], "verified");
        assert_eq!(gh_rel_receipt["Release"], gh_rel_tag);
        assert_eq!(gh_rel_receipt["Sha256"], sha);

        // Reject lock metadata mismatches even when length and digest match.
        let wrong_metadata_path = root.join("daisyrose-wrong-metadata.lock.json");
        for (field, value) in [
            ("targetCount", json!(2)),
            ("maxRank", json!(5)),
            ("dtype", json!("f32")),
        ] {
            let mut wrong_metadata = candidate_lock.clone();
            wrong_metadata["baseModelSha256"] = json!(pq2_sha256);
            wrong_metadata[field] = value;
            fs::write(&wrong_metadata_path, wrong_metadata.to_string())
                .map_err(|error| error.to_string())?;
            let error = run(json!({
                "operation": "daisyrose-lora",
                "dataDirectory": data,
                "lockPath": wrong_metadata_path,
                "verifyOnly": true,
            }))
            .err()
            .ok_or("Expected DaisyRose lock metadata mismatch to reject.")?;
            assert!(error.contains("GGUF metadata disagrees"), "{error}");
        }

        // Reject ffn_gate target under npu-friendly envelope even when file hash/bytes match lock.
        let gate_bytes = build_synthetic_lora_gguf("blk.0.ffn_gate.weight", 4);
        fs::write(&adapter_path, &gate_bytes).map_err(|error| error.to_string())?;
        let gate_sha = crate::identity::hex(&Sha256::digest(&gate_bytes));
        let mut gate_lock = candidate_lock;
        gate_lock["bytes"] = json!(gate_bytes.len());
        gate_lock["sha256"] = json!(gate_sha);
        let gate_lock_path = root.join("daisyrose-gate.lock.json");
        fs::write(
            &gate_lock_path,
            serde_json::to_vec(&gate_lock).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        assert!(
            run(json!({
                "operation": "daisyrose-lora",
                "dataDirectory": data,
                "lockPath": gate_lock_path,
                "verifyOnly": true,
            }))
            .is_err()
        );

        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn daisyrose_lora_equal_length_corrupt_cache_fails_closed_without_mutating_bytes()
    -> crate::Result<()> {
        use sha2::{Digest as _, Sha256};

        struct TempCleanup(std::path::PathBuf);
        impl Drop for TempCleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-DaisyRose-Corrupt-{}",
            crate::startup_process::unique()
        ));
        let _cleanup = TempCleanup(root.clone());
        let data = root.join("data");
        let rev = "fedcba9876543210fedcba9876543210fedcba98";
        let filename = "daisyrose-npu-r16-drw1.gguf";
        let adapter_dir = data.join("adapters").join(rev);
        fs::create_dir_all(&adapter_dir).map_err(|error| error.to_string())?;
        let adapter_path = adapter_dir.join(filename);
        let valid_bytes = build_synthetic_lora_gguf("blk.0.ffn_down.weight", 16);
        fs::write(&adapter_path, &valid_bytes).map_err(|error| error.to_string())?;
        let sha = crate::identity::hex(&Sha256::digest(&valid_bytes));
        let pq2_sha = bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256();
        let ptq1_sha = bonsai_cpu_policy::Bonsai25Variant::Ptq1.sha256();

        let make_lock = |base_sha: &str| {
            json!({
                "schemaVersion": 1,
                "envelope": "npu-friendly",
                "dtype": "f16",
                "maxRank": 16,
                "targetCount": 1,
                "bytes": valid_bytes.len(),
                "sha256": sha,
                "baseModelSha256": base_sha,
                "source": {
                    "host": "huggingface",
                    "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                    "revision": rev,
                    "path": format!("gguf/{filename}"),
                    "filename": filename,
                    "url": format!("https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/{rev}/gguf/{filename}"),
                    "license": "Apache-2.0"
                },
                "defaultEnabled": false
            })
        };

        let pq2_lock_path = root.join("daisyrose-pq2.lock.json");
        fs::write(&pq2_lock_path, make_lock(pq2_sha).to_string())
            .map_err(|error| error.to_string())?;

        // 1. Seeded copy passes verifyOnly=true and verifyOnly=false (cache hit).
        let verify_req = json!({
            "operation": "daisyrose-lora",
            "dataDirectory": data,
            "lockPath": pq2_lock_path,
            "verifyOnly": true,
        });
        let verified = run(verify_req.clone())?;
        assert_eq!(verified["Status"], "verified");
        assert_eq!(verified["BaseModelSha256"], pq2_sha);
        assert_eq!(verified["Bytes"], valid_bytes.len());
        assert_eq!(verified["Sha256"], sha);
        assert_eq!(verified["MaxRank"], 16);
        assert_eq!(verified["TargetCount"], 1);

        let cache_hit = run(json!({
            "operation": "daisyrose-lora",
            "dataDirectory": data,
            "lockPath": pq2_lock_path,
            "verifyOnly": false,
        }))?;
        assert_eq!(cache_hit, verified);

        // 2. Equal-length single-byte corruption inside final tensor payload fails closed
        //    and preserves on-disk bytes without mutating or deleting the staged file.
        let mut corrupt_bytes = valid_bytes.clone();
        let tail = corrupt_bytes
            .last_mut()
            .ok_or("Synthetic GGUF unexpectedly empty.")?;
        *tail ^= 0x01;
        assert_eq!(corrupt_bytes.len(), valid_bytes.len());
        fs::write(&adapter_path, &corrupt_bytes).map_err(|error| error.to_string())?;
        assert!(run(verify_req.clone()).is_err());
        assert_eq!(
            fs::read(&adapter_path).map_err(|error| error.to_string())?,
            corrupt_bytes
        );

        // A completed partial from an interrupted publication repairs this cache without transfer.
        let partial_path = adapter_path.with_added_extension("partial");
        fs::write(&partial_path, &valid_bytes).map_err(|error| error.to_string())?;
        let mut repair_req = verify_req;
        repair_req["verifyOnly"] = json!(false);

        #[cfg(windows)]
        {
            // A hash-valid replacement must still match its complete GGUF lock.
            let wrong_lock_path = root.join("daisyrose-wrong-repair-metadata.lock.json");
            let mut wrong_lock = make_lock(pq2_sha);
            wrong_lock["targetCount"] = json!(2);
            fs::write(&wrong_lock_path, wrong_lock.to_string())
                .map_err(|error| error.to_string())?;
            let mut wrong_repair = repair_req.clone();
            wrong_repair["lockPath"] = json!(wrong_lock_path);
            let error = run(wrong_repair)
                .err()
                .ok_or("Expected mismatched GGUF metadata to reject DaisyRose repair.")?;
            assert!(error.contains("GGUF metadata disagrees"), "{error}");
            assert_eq!(
                fs::read(&adapter_path).map_err(|error| error.to_string())?,
                corrupt_bytes
            );
            assert_eq!(
                fs::read(&partial_path).map_err(|error| error.to_string())?,
                valid_bytes
            );
        }

        assert_eq!(run(repair_req)?, verified);
        assert_eq!(
            fs::read(&adapter_path).map_err(|error| error.to_string())?,
            valid_bytes
        );
        assert!(!partial_path.exists());

        // A mismatched baseModelSha256 still rejects the verified adapter.
        let ptq1_lock_path = root.join("daisyrose-ptq1.lock.json");
        fs::write(&ptq1_lock_path, make_lock(ptq1_sha).to_string())
            .map_err(|error| error.to_string())?;
        assert!(
            run(json!({
                "operation": "daisyrose-lora",
                "dataDirectory": data,
                "lockPath": ptq1_lock_path,
                "verifyOnly": true,
            }))
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn nariq_model_provisioning_validates_variant_and_option_isolation() -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-NariQ-{}",
            crate::startup_process::unique()
        ));
        let data = root.join("data");
        fs::create_dir_all(&data).map_err(|error| error.to_string())?;

        // Reject `nariqVariant` on every non-`nariq-model` operation.
        for op in ["model", "daisyrose-lora", "mmproj", "engine", "inference"] {
            assert!(
                run(json!({
                    "operation": op,
                    "dataDirectory": data,
                    "nariqVariant": "2.5bpw",
                    "verifyOnly": true,
                }))
                .is_err()
            );
        }

        // Reject inapplicable options or bogus variants on `nariq-model`.
        for bad in [
            json!({"operation": "nariq-model", "dataDirectory": data, "nariqVariant": "4.0bpw", "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "lockPath": root.join("x.json"), "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "includeHelp": true, "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "includeCapabilities": true, "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "model": "QwenTts", "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "ttsQuantization": "Q4_K_M", "verifyOnly": true}),
        ] {
            assert!(run(bad).is_err());
        }

        // Verify-only on absent 2.5bpw (default), 3.0bpw, and 2.0bpw rejects cleanly without network I/O.
        for payload in [
            json!({"operation": "nariq-model", "dataDirectory": data, "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "nariqVariant": "3.0bpw", "verifyOnly": true}),
            json!({"operation": "nariq-model", "dataDirectory": data, "nariqVariant": "2.0bpw", "verifyOnly": true}),
        ] {
            assert!(run(payload).is_err());
        }

        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn bonsai25_model_provisioning_validates_variant_and_option_isolation() -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-Bonsai25-{}",
            crate::startup_process::unique()
        ));
        let data = root.join("data");
        fs::create_dir_all(&data).map_err(|error| error.to_string())?;

        // Reject `bonsai25Variant` on every non-`bonsai-2.5-model` operation.
        for op in [
            "model",
            "nariq-model",
            "daisyrose-lora",
            "residual-direction",
            "mmproj",
            "engine",
            "inference",
        ] {
            assert!(
                run(json!({
                    "operation": op,
                    "dataDirectory": data,
                    "bonsai25Variant": "pq2",
                    "verifyOnly": true,
                }))
                .is_err()
            );
        }

        // Reject inapplicable options or bogus variants on `bonsai-2.5-model`.
        for bad in [
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "bonsai25Variant": "q4", "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "nariqVariant": "2.5bpw", "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "lockPath": root.join("x.json"), "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "includeHelp": true, "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "includeCapabilities": true, "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "model": "QwenTts", "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "ttsQuantization": "Q4_K_M", "verifyOnly": true}),
        ] {
            assert!(run(bad).is_err());
        }

        // Verify-only on absent pq2 (default) and ptq1 rejects cleanly without network I/O.
        for payload in [
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "bonsai25Variant": "pq2", "verifyOnly": true}),
            json!({"operation": "bonsai-2.5-model", "dataDirectory": data, "bonsai25Variant": "ptq1", "verifyOnly": true}),
        ] {
            assert!(run(payload).is_err());
        }

        fs::remove_dir_all(root).map_err(|error| error.to_string())
    }

    #[test]
    fn publish_repaired_runtime_swaps_and_restores_on_staging_rename_failure() -> crate::Result<()>
    {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-PublishRepair-{}",
            crate::startup_process::unique()
        ));
        let staging = root.join("staging");
        let destination = root.join("destination");
        fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
        fs::create_dir_all(&destination).map_err(|e| e.to_string())?;
        let rel = PathBuf::from("llama.dll");
        fs::write(destination.join(&rel), b"old-runtime").map_err(|e| e.to_string())?;
        fs::write(staging.join(&rel), b"new-runtime").map_err(|e| e.to_string())?;

        // 1. Swapping over existing destination retains previous and publishes new runtime.
        let expected = [rel.clone()];
        let previous = publish_repaired_runtime(&staging, &destination, &expected)?
            .ok_or("expected previous backup directory")?;
        assert_eq!(
            fs::read(destination.join(&rel)).map_err(|e| e.to_string())?,
            b"new-runtime"
        );
        assert_eq!(
            fs::read(previous.join(&rel)).map_err(|e| e.to_string())?,
            b"old-runtime"
        );

        // 2. Missing staging during second swap restores destination from backup.
        let err = publish_repaired_runtime(&staging, &destination, &expected)
            .err()
            .ok_or("expected missing staging publish failure")?;
        assert!(err.contains("previous installation was restored"));
        assert_eq!(
            fs::read(destination.join(&rel)).map_err(|e| e.to_string())?,
            b"new-runtime"
        );

        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|e| e.to_string())
    }

    #[test]
    fn residual_direction_provisioning_verifies_policy_and_rejects_inapplicable_options()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Provision-ResidualDir-{}",
            crate::startup_process::unique()
        ));
        let data = root.join("data");
        fs::create_dir_all(&data).map_err(|e| e.to_string())?;
        for bad in [
            json!({"operation": "residual-direction", "dataDirectory": data, "lockPath": root.join("x.json"), "verifyOnly": true}),
            json!({"operation": "residual-direction", "dataDirectory": data, "includeHelp": true, "verifyOnly": true}),
            json!({"operation": "residual-direction", "dataDirectory": data, "includeCapabilities": true, "verifyOnly": true}),
            json!({"operation": "residual-direction", "dataDirectory": data, "nariqVariant": "2.5bpw", "verifyOnly": true}),
            json!({"operation": "residual-direction", "dataDirectory": data, "bonsai25Variant": "pq2", "verifyOnly": true}),
        ] {
            assert!(run(bad).is_err());
        }
        let expected = bonsai_cpu_policy::pinned_residual_projection_artifact(&data)?;
        assert_eq!(expected.bytes, 20_480);
        // Missing artifact rejects verifyOnly without hitting the network.
        assert!(
            run(json!({"operation": "residual-direction", "dataDirectory": data, "verifyOnly": true}))
                .is_err()
        );
        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|e| e.to_string())
    }
}
