//! Native package assembly, activation, rollback and verified application launch.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read as _, Seek as _},
    path::{Path, PathBuf},
};

use bonsai_artifacts::{is_redirect, validate_external_path};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_METADATA_BYTES: u64 = 32_768;
const FILES: &[&str] = &[
    "bin/bonsai-chat.exe",
    "bin/bonsai-broker.exe",
    "bin/bonsai-asr.exe",
    "bin/bonsai-tts.exe",
    "bin/bonsai-tools.exe",
    "LICENSE",
    "NOTICE",
    "THIRD-PARTY-NOTICES.txt",
];
// Retained version-1 packages remain inspectable and eligible for explicit rollback.
const LEGACY_FILES: &[&str] = &[
    "bin/bonsai-chat.exe",
    "bin/bonsai-broker.exe",
    "bin/bonsai-asr.exe",
    "bin/bonsai-tts.exe",
    "bin/bonsai-tools.exe",
    "LICENSE",
    "NOTICE",
    "THIRD-PARTY-NOTICES.txt",
    "scripts/Start-Chat.ps1",
    "scripts/Start-InstalledChat.ps1",
    "scripts/Install-ChatPackage.ps1",
    "scripts/Bonsai.ChatPackage.psm1",
    "scripts/Bonsai.Common.psm1",
    "scripts/Bonsai.Native.psm1",
    "scripts/Bonsai.Tools.psm1",
    "scripts/Bonsai.NativeSpeech.psm1",
    "scripts/Get-NativeSpeechModels.ps1",
    "scripts/New-DevelopmentKeys.ps1",
];

mod management;
mod portable;

/// Single-file executable assembly, verified extraction and portable launch.
pub mod bundle;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    #[serde(rename_all = "camelCase")]
    Create(management::Create),
    #[serde(rename_all = "camelCase")]
    Inspect {
        package_directory: PathBuf,
        manifest_sha256: String,
    },
    #[serde(rename_all = "camelCase")]
    Install {
        installation_directory: PathBuf,
        package_directory: PathBuf,
        manifest_sha256: String,
    },
    #[serde(rename_all = "camelCase")]
    Rollback { installation_directory: PathBuf },
    #[serde(rename_all = "camelCase")]
    Installed { installation_directory: PathBuf },
    #[serde(rename_all = "camelCase")]
    Start {
        installation_directory: PathBuf,
        options: Value,
    },
    #[serde(rename_all = "camelCase")]
    Launch {
        installation_directory: PathBuf,
        expected_directory: PathBuf,
        expected_id: String,
        expected_manifest_sha256: String,
        options: Value,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Selection {
    schema_version: u64,
    #[serde(deserialize_with = "nullable")]
    active: Option<Selected>,
    #[serde(deserialize_with = "nullable")]
    previous: Option<Selected>,
}

fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Selected {
    id: String,
    manifest_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u64,
    kind: String,
    version: String,
    source_revision: String,
    target: String,
    files: Vec<PackageFile>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PackageFile {
    name: String,
    bytes: u64,
    sha256: String,
}

struct CheckedPackage {
    directory: PathBuf,
    manifest_sha256: String,
    manifest: Manifest,
    id: String,
    _files: Vec<File>,
    _directories: BTreeMap<PathBuf, File>,
}

impl CheckedPackage {
    fn receipt(&self) -> Value {
        json!({
            "Directory": self.directory, "ManifestSha256": self.manifest_sha256,
            "Manifest": self.manifest, "Id": self.id,
        })
    }

    fn matches(&self, selected: &Selected) -> bool {
        self.id == selected.id && self.manifest_sha256 == selected.manifest_sha256
    }
}

fn open(path: &Path) -> crate::Result<File> {
    validate_external_path(path).map_err(|error| error.to_string())?;
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(1).custom_flags(0x0820_0000);
    }
    let file = options.open(path).map_err(|error| error.to_string())?;
    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_file() || is_redirect(&metadata) {
        return Err("Package inputs must be ordinary files.".into());
    }
    Ok(file)
}

fn metadata(file: &mut File) -> crate::Result<Vec<u8>> {
    if file.metadata().map_err(|error| error.to_string())?.len() > MAX_METADATA_BYTES {
        return Err("Package metadata exceeds its byte limit.".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_METADATA_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? > MAX_METADATA_BYTES {
        return Err("Package metadata exceeds its byte limit.".into());
    }
    Ok(bytes)
}

fn json_bytes(bytes: &[u8]) -> &[u8] {
    // PowerShell's existing metadata reader accepts a UTF-8 BOM.
    bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes)
}

fn version(text: &str) -> bool {
    let parts: Vec<_> = text.split('.').collect();
    text.len() <= 32
        && parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}

fn selected(item: &Selected) -> crate::Result<()> {
    let mut parts = item.id.split('-');
    let valid = item.id.len() <= 138
        && parts.next().is_some_and(version)
        && parts
            .next()
            .is_some_and(|part| crate::identity::is_lower_hex(part, 40))
        && parts.next() == Some(item.manifest_sha256.as_str())
        && parts.next().is_none()
        && crate::identity::is_lower_hex(&item.manifest_sha256, 64);
    if !valid {
        return Err("Invalid installed package selection.".into());
    }
    Ok(())
}

fn verify_file(directory: &Path, entry: &PackageFile) -> crate::Result<File> {
    let limit = if entry.name.starts_with("bin/") {
        512 * 1024 * 1024
    } else {
        16 * 1024 * 1024
    };
    if entry.bytes == 0 || entry.bytes > limit || !crate::identity::is_lower_hex(&entry.sha256, 64)
    {
        return Err("Invalid package file identity or byte bounds.".into());
    }
    let path = directory.join(&entry.name);
    let mut file = open(&path)?;
    if file.metadata().map_err(|error| error.to_string())?.len() != entry.bytes {
        return Err(format!("Package byte length mismatch: {}", entry.name));
    }
    #[cfg(windows)]
    let mapped = bonsai_windows_credentials::try_hash_locked_file_mapped(
        &file,
        entry.bytes,
        &mut crate::startup_cancel::checkpoint,
        |error| error.to_string(),
    )?;
    #[cfg(not(windows))]
    let mapped: Option<[u8; 32]> = None;
    let matched = if let Some(digest) = mapped {
        crate::identity::hex(&digest) == entry.sha256
    } else {
        let (_, digest) = crate::identity::hash_reader_checked(
            &mut file,
            Some(entry.bytes),
            None,
            &mut crate::startup_cancel::checkpoint,
        )?;
        digest == entry.sha256
    };
    if !matched {
        return Err(format!("Package SHA-256 mismatch: {}", entry.name));
    }
    if entry.name.starts_with("bin/") {
        file.rewind().map_err(|error| error.to_string())?;
        crate::startup_cache::assert_arm64_file(&mut file, entry.bytes)?;
    }
    Ok(file)
}

fn verify_files_parallel(directory: &Path, files: &[PackageFile]) -> crate::Result<Vec<File>> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    // Both supported schemas have a fixed inventory with at least two files.
    let workers = files.len().min(4);
    let next = AtomicUsize::new(0);
    let peer_cancelled = Arc::new(AtomicBool::new(false));
    let worker_task = || -> Vec<(usize, crate::Result<File>)> {
        crate::startup_cancel::with_peer_cancellation(&peer_cancelled, || {
            let mut local = Vec::new();
            loop {
                if peer_cancelled.load(Ordering::Acquire) {
                    break;
                }
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(entry) = files.get(index) else {
                    break;
                };
                let result = verify_file(directory, entry);
                let failed = result.is_err();
                local.push((index, result));
                if failed {
                    peer_cancelled.store(true, Ordering::Release);
                    break;
                }
            }
            local
        })
    };
    let groups = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        for worker in 1..workers {
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("package-verify-{worker}"))
                .spawn_scoped(scope, worker_task)
            {
                handles.push(handle);
            }
        }
        let mut results = Vec::with_capacity(handles.len() + 1);
        results.push(worker_task());
        for handle in handles {
            match handle.join() {
                Ok(items) => results.push(items),
                Err(_) => {
                    peer_cancelled.store(true, Ordering::Release);
                    results.push(vec![(
                        0,
                        Err("Package verification worker stopped unexpectedly.".into()),
                    )]);
                }
            }
        }
        results
    });
    let mut ordered: [Option<crate::Result<File>>; LEGACY_FILES.len()] =
        [const { None }; LEGACY_FILES.len()];
    for items in groups {
        for (index, result) in items {
            if let Some(slot) = ordered.get_mut(index)
                && slot.as_ref().is_none_or(|existing| {
                    existing
                        .as_ref()
                        .is_err_and(|msg| msg == "Startup operation cancelled after a peer failed.")
                })
            {
                *slot = Some(result);
            }
        }
    }
    for entry in &ordered {
        if let Some(Err(error)) = entry
            && error != "Startup operation cancelled after a peer failed."
        {
            return Err(error.clone());
        }
    }
    let mut verified = Vec::with_capacity(files.len() + 1);
    for entry in ordered.into_iter().take(files.len()) {
        match entry {
            Some(Ok(file)) => verified.push(file),
            Some(Err(error)) => return Err(error),
            None => return Err("Package verification was cancelled.".into()),
        }
    }
    crate::startup_cancel::checkpoint()?;
    Ok(verified)
}

fn filenames(schema: u64) -> crate::Result<&'static [&'static str]> {
    match schema {
        1 => Ok(LEGACY_FILES),
        2 => Ok(FILES),
        _ => Err("Unsupported package schema.".into()),
    }
}

fn inventory(directory: &Path, names: &[&str]) -> crate::Result<()> {
    let mut count = 0;
    let mut containers = vec![directory.to_path_buf(), directory.join("bin")];
    if names == LEGACY_FILES {
        containers.push(directory.join("scripts"));
    }
    for container in &containers {
        validate_external_path(container).map_err(|error| error.to_string())?;
        for entry in fs::read_dir(container).map_err(|error| error.to_string())? {
            let path = entry.map_err(|error| error.to_string())?.path();
            validate_external_path(&path).map_err(|error| error.to_string())?;
            let relative = path
                .strip_prefix(directory)
                .map_err(|error| error.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            let metadata = fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
            if is_redirect(&metadata) {
                return Err("Package links are unsupported.".into());
            }
            if metadata.is_dir() {
                if !containers.contains(&path) {
                    return Err("Unexpected directory in chat package.".into());
                }
            } else if metadata.is_file()
                && (relative == "package.json" || names.contains(&relative.as_str()))
            {
                count += 1;
            } else {
                return Err("Unexpected files in chat package.".into());
            }
        }
    }
    if count != names.len() + 1 {
        return Err("Unexpected files in chat package.".into());
    }
    Ok(())
}

fn selection(root: &Path) -> crate::Result<Selection> {
    validate_external_path(root).map_err(|error| error.to_string())?;
    let mut file = open(&root.join("active.json"))?;
    let selection: Selection = serde_json::from_slice(json_bytes(&metadata(&mut file)?))
        .map_err(|error| error.to_string())?;
    if selection.schema_version != 1 {
        return Err("Unsupported package selection.".into());
    }
    selected(
        selection
            .active
            .as_ref()
            .ok_or("An active package is required.")?,
    )?;
    if let Some(previous) = &selection.previous {
        selected(previous)?;
    }
    Ok(selection)
}

fn installed(root: &Path) -> crate::Result<Value> {
    Ok(installed_package(root, checked_package)?.receipt())
}

fn installed_package(
    root: &Path,
    check: impl FnOnce(&Path, &str) -> crate::Result<CheckedPackage>,
) -> crate::Result<CheckedPackage> {
    let active = selection(root)?
        .active
        .ok_or("An active package is required.")?;
    let package = check(
        &root.join("versions").join(&active.id),
        &active.manifest_sha256,
    )?;
    if !package.matches(&active) {
        return Err("Selected package identity disagrees with its manifest.".into());
    }
    Ok(package)
}

fn checked(directory: &Path, manifest_sha256: &str) -> crate::Result<Value> {
    Ok(checked_package(directory, manifest_sha256)?.receipt())
}

fn checked_package(directory: &Path, manifest_sha256: &str) -> crate::Result<CheckedPackage> {
    let manifest_sha256 = manifest_sha256.to_ascii_lowercase();
    if !crate::identity::is_lower_hex(&manifest_sha256, 64) {
        return Err("Invalid package manifest SHA-256.".into());
    }
    let path = directory.join("package.json");
    // Hash and parse the same bounded bytes, including a BOM in the digest.
    let mut manifest_file = open(&path)?;
    let bytes = metadata(&mut manifest_file)?;
    if crate::identity::sha256(&bytes) != manifest_sha256 {
        return Err("Package manifest SHA-256 mismatch.".into());
    }
    let manifest: Manifest =
        serde_json::from_slice(json_bytes(&bytes)).map_err(|error| error.to_string())?;
    let names = filenames(manifest.schema_version)?;
    if manifest.kind != "bonsai-chat-package"
        || manifest.target != "aarch64-pc-windows-msvc"
        || !version(&manifest.version)
        || !crate::identity::is_lower_hex(&manifest.source_revision, 40)
        || manifest.files.len() != names.len()
    {
        return Err("Unsupported chat package identity or inventory.".into());
    }
    let id = format!(
        "{}-{}-{}",
        manifest.version, manifest.source_revision, manifest_sha256
    );
    let mut seen = BTreeSet::new();
    for entry in &manifest.files {
        if !names.contains(&entry.name.as_str()) || !seen.insert(&entry.name) {
            return Err("Invalid or repeated package filename.".into());
        }
    }
    let mut files = verify_files_parallel(directory, &manifest.files)?;
    inventory(directory, names)?;
    files.push(manifest_file);
    Ok(CheckedPackage {
        directory: directory.to_owned(),
        manifest_sha256,
        manifest,
        id,
        _files: files,
        _directories: BTreeMap::new(),
    })
}

/// Rejects any option outside the installed-package launch allowlist.
pub(crate) fn check_launch_option_names(
    options: &serde_json::Map<String, Value>,
) -> crate::Result<()> {
    for name in options.keys() {
        if !matches!(
            name.as_str(),
            "DataDirectory"
                | "NoSpeechModels"
                | "NoTts"
                | "DaisyRoseLora"
                | "NoDaisyRoseLora"
                | "ExtraLoras"
                | "CompactedFfnPlan"
                | "FfnCompensation"
                | "ResidualDirection"
                | "NoResidualDirection"
                | "NoMmproj"
                | "VisionProjector"
                | "NariqVariant"
                | "Bonsai25Variant"
                | "NativeEngine"
                | "RequireBrokerPipe"
                | "NativeRowWorkers"
                | "PromptReuse"
                | "PromptReuseCheckpoints"
                | "PromptReuseCheckpointBytes"
                | "KvCache"
                | "CpuPrefillTokens"
                | "CpuPrefillGdn"
                | "SpecType"
                | "DraftMax"
                | "CpuFamily"
                | "Placement"
                | "HexagonPollMs"
                | "TtsQuantization"
                | "TtsThreads"
                | "NoTtsWeightEdit"
                | "TtsWeightEdit"
                | "NoAsrWeightEdit"
                | "AsrWeightEdit"
                | "FrontendPort"
                | "BackendPort"
                | "CanaryPort"
                | "TtsPort"
        ) {
            return Err(format!("Unsupported installed launch option: {name}"));
        }
    }
    Ok(())
}

fn launch_options(directory: &Path, options: Value) -> crate::Result<Value> {
    let Value::Object(mut options) = options else {
        return Err("Installed launch options must be an object.".into());
    };
    check_launch_option_names(&options)?;
    if options.get("NativeEngine").and_then(Value::as_bool) == Some(false) {
        return Err(crate::chat_launch::PUBLISHER_ENGINE_RETIRED.into());
    }
    options.insert("RepositoryRoot".into(), json!(directory));
    for (name, executable) in [("ChatPath", "bonsai-chat"), ("BrokerPath", "bonsai-broker")] {
        options.insert(
            name.into(),
            json!(directory.join(format!("bin/{executable}.exe"))),
        );
    }
    if options.get("NoSpeechModels").and_then(Value::as_bool) != Some(true) {
        options.insert(
            "AsrPath".into(),
            json!(directory.join("bin/bonsai-asr.exe")),
        );
        if options.get("NoTts").and_then(Value::as_bool) != Some(true) {
            options.insert(
                "TtsPath".into(),
                json!(directory.join("bin/bonsai-tts.exe")),
            );
        }
    }
    Ok(Value::Object(options))
}

fn checked_launch(
    root: &Path,
    expected_directory: &Path,
    expected_id: &str,
    expected_manifest_sha256: &str,
    options: Value,
    launch: impl FnOnce(Value) -> crate::Result<Value>,
) -> crate::Result<Value> {
    let package = installed_package(root, checked_package)?;
    if package.directory != expected_directory
        || package.id != expected_id
        || package.manifest_sha256 != expected_manifest_sha256
    {
        return Err("The verified installed package selection changed during launch.".into());
    }
    let options = launch_options(&package.directory, options)?;
    drop(package);
    launch(options)
}

/// Assemble, inspect, install, roll back or launch a fixed native package.
///
/// # Errors
/// Rejects unsafe paths, malformed or oversized metadata, changed package bytes,
/// non-ARM64 executables, any inventory outside the fixed package layout, changed
/// bootstrap selections, unsupported launch options and native startup failures.
pub fn run(value: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    match request {
        Request::Create(request) => management::create(request),
        Request::Inspect {
            package_directory,
            manifest_sha256,
        } => checked(&package_directory, &manifest_sha256),
        Request::Install {
            installation_directory,
            package_directory,
            manifest_sha256,
        } => management::activate(
            &installation_directory,
            Some((&package_directory, &manifest_sha256)),
        ),
        Request::Rollback {
            installation_directory,
        } => management::activate(&installation_directory, None),
        Request::Installed {
            installation_directory,
        } => installed(&installation_directory),
        Request::Start {
            installation_directory,
            options,
        } => {
            let package = installed_package(&installation_directory, checked_package)?;
            let options = launch_options(&package.directory, options)?;
            drop(package);
            crate::chat_launch::run_packaged(options)
        }
        Request::Launch {
            installation_directory,
            expected_directory,
            expected_id,
            expected_manifest_sha256,
            options,
        } => checked_launch(
            &installation_directory,
            &expected_directory,
            &expected_id,
            &expected_manifest_sha256,
            options,
            crate::chat_launch::run_packaged,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(super) fn fixture() -> crate::Result<PathBuf> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("Bonsai-package-{}-{nonce}", std::process::id()));
        let stage = root.join("stage");
        let mut files = Vec::new();
        for name in FILES {
            let path = stage.join(name);
            fs::create_dir_all(path.parent().ok_or("Missing package parent.")?)
                .map_err(|error| error.to_string())?;
            let bytes = if name.starts_with("bin/") {
                let mut pe = vec![0; 512];
                pe[..2].copy_from_slice(b"MZ");
                pe[60..64].copy_from_slice(&128_u32.to_le_bytes());
                pe[128..134].copy_from_slice(&[b'P', b'E', 0, 0, 0x64, 0xaa]);
                pe[148..150].copy_from_slice(&240_u16.to_le_bytes());
                pe[152..154].copy_from_slice(&0x020b_u16.to_le_bytes());
                pe[212..216].copy_from_slice(&512_u32.to_le_bytes());
                pe[220..222].copy_from_slice(&2_u16.to_le_bytes());
                if *name == "bin/bonsai-tools.exe" {
                    let marker = bundle::LAUNCHER_PROTOCOL.as_bytes();
                    pe[400..400 + marker.len()].copy_from_slice(marker);
                }
                pe
            } else {
                b"fixture".to_vec()
            };
            fs::write(path, &bytes).map_err(|error| error.to_string())?;
            files.push(PackageFile {
                name: (*name).into(),
                bytes: u64::try_from(bytes.len()).map_err(|error| error.to_string())?,
                sha256: crate::identity::sha256(&bytes),
            });
        }
        let manifest = Manifest {
            schema_version: 2,
            kind: "bonsai-chat-package".into(),
            version: "0.1.0".into(),
            source_revision: "a".repeat(40),
            target: "aarch64-pc-windows-msvc".into(),
            files,
        };
        let bytes = serde_json::to_vec(&manifest).map_err(|error| error.to_string())?;
        let digest = crate::identity::sha256(&bytes);
        fs::write(stage.join("package.json"), bytes).map_err(|error| error.to_string())?;
        let id = format!("0.1.0-{}-{digest}", "a".repeat(40));
        fs::create_dir(root.join("versions")).map_err(|error| error.to_string())?;
        fs::rename(stage, root.join("versions").join(&id)).map_err(|error| error.to_string())?;
        fs::write(root.join("active.json"), json!({
            "schemaVersion": 1, "active": {"id": id, "manifestSha256": digest}, "previous": null,
        }).to_string()).map_err(|error| error.to_string())?;
        Ok(root)
    }

    #[test]
    fn installed_package_rejects_tampering_extras_and_pointer_traversal() -> crate::Result<()> {
        let root = fixture()?;
        let result = installed(&root)?;
        let directory = PathBuf::from(result["Directory"].as_str().ok_or("Missing directory.")?);
        let notice = directory.join("NOTICE");
        fs::write(&notice, b"changed").map_err(|error| error.to_string())?;
        assert!(installed(&root).is_err());
        fs::write(&notice, b"fixture").map_err(|error| error.to_string())?;
        fs::create_dir(directory.join("extra")).map_err(|error| error.to_string())?;
        assert!(installed(&root).is_err());
        fs::remove_dir(directory.join("extra")).map_err(|error| error.to_string())?;
        assert!(installed(&root).is_ok());
        fs::write(
            root.join("active.json"),
            json!({
                "schemaVersion": 1, "active": {"id": "../escape", "manifestSha256": "a".repeat(64)},
                "previous": null,
            })
            .to_string(),
        )
        .map_err(|error| error.to_string())?;
        assert!(installed(&root).is_err());
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn package_metadata_rejects_duplicate_unknown_missing_and_oversized_fields() -> crate::Result<()>
    {
        for text in [
            r#"{"schemaVersion":1,"schemaVersion":1,"active":null,"previous":null}"#,
            r#"{"schemaVersion":1,"active":null}"#,
            r#"{"schemaVersion":1,"active":null,"previous":null,"extra":0}"#,
        ] {
            assert!(serde_json::from_str::<Selection>(text).is_err());
        }
        let root = fixture()?;
        fs::write(root.join("active.json"), vec![b' '; 32_769])
            .map_err(|error| error.to_string())?;
        assert!(installed(&root).is_err());
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn combined_launch_verifies_selection_and_fixed_paths_before_handoff() -> crate::Result<()> {
        let root = fixture()?;
        let package = installed(&root)?;
        let directory = PathBuf::from(package["Directory"].as_str().ok_or("Missing directory.")?);
        let id = package["Id"].as_str().ok_or("Missing identity.")?;
        let digest = package["ManifestSha256"]
            .as_str()
            .ok_or("Missing manifest digest.")?;
        let adapter = root.join("data/adapters/daisyrose.gguf");
        let options = json!({"DataDirectory": root.join("data"), "NoTts": true,
            "Bonsai25Variant": "pq2", "DaisyRoseLora": adapter, "TtsThreads": 0});
        let result = checked_launch(&root, &directory, id, digest, options.clone(), |request| {
            assert_eq!(request["RepositoryRoot"], json!(directory));
            assert_eq!(
                request["ChatPath"],
                json!(directory.join("bin/bonsai-chat.exe"))
            );
            assert_eq!(
                request["BrokerPath"],
                json!(directory.join("bin/bonsai-broker.exe"))
            );
            assert_eq!(
                request["AsrPath"],
                json!(directory.join("bin/bonsai-asr.exe"))
            );
            assert!(request.get("TtsPath").is_none());
            assert_eq!(request["Bonsai25Variant"], "pq2");
            assert_eq!(request["DaisyRoseLora"], json!(adapter));
            Ok(json!({"Status": "handed-off"}))
        })?;
        assert_eq!(result["Status"], "handed-off");
        let text_only = launch_options(&directory, json!({"NoSpeechModels": true}))?;
        assert!(text_only.get("AsrPath").is_none() && text_only.get("TtsPath").is_none());
        let native = launch_options(
            &directory,
            json!({
                "NoSpeechModels": true,
                "NativeEngine": true,
                "NariqVariant": "2.0bpw",
                "NoMmproj": true,
                "RequireBrokerPipe": true,
                "NativeRowWorkers": 4,
                "NoDaisyRoseLora": true,
                "PromptReuse": "prompt-end-and-latest",
                "PromptReuseCheckpoints": 4,
                "CpuPrefillTokens": 16,
                "SpecType": "suffix",
                "DraftMax": 6,
                "CpuFamily": "x2",
                "Placement": "cpu"
            }),
        )?;
        assert_eq!(native["NativeEngine"], true);
        assert_eq!(native["NariqVariant"], "2.0bpw");
        assert_eq!(native["NoMmproj"], true);
        assert_eq!(native["RequireBrokerPipe"], true);
        assert_eq!(native["NativeRowWorkers"], 4);
        assert_eq!(native["NoDaisyRoseLora"], true);
        assert_eq!(native["PromptReuse"], "prompt-end-and-latest");
        assert_eq!(native["PromptReuseCheckpoints"], 4);
        assert_eq!(native["CpuPrefillTokens"], 16);
        assert_eq!(native["SpecType"], "suffix");
        assert_eq!(native["DraftMax"], 6);
        assert_eq!(native["CpuFamily"], "x2");
        assert_eq!(native["Placement"], "cpu");
        let recovery = launch_options(
            &directory,
            json!({
                "Bonsai25Variant": "pq2",
                "Placement": "cpu",
                "NoDaisyRoseLora": true,
                "NoResidualDirection": true,
                "DataDirectory": root.join("data")
            }),
        )?;
        assert_eq!(recovery["Bonsai25Variant"], "pq2");
        assert_eq!(recovery["Placement"], "cpu");
        assert_eq!(recovery["NoDaisyRoseLora"], true);
        assert_eq!(recovery["NoResidualDirection"], true);
        assert_eq!(recovery["DataDirectory"], json!(root.join("data")));
        assert_eq!(
            launch_options(&directory, json!({"NativeEngine": false})),
            Err(crate::chat_launch::PUBLISHER_ENGINE_RETIRED.into())
        );
        for legacy in ["UseRepackedPtq1", "UseAbliterateLora", "NoAbliterateLora"] {
            assert!(launch_options(&directory, json!({ legacy: true })).is_err());
        }
        assert!(launch_options(&directory, json!({"ChatPath": "outside.exe"})).is_err());
        assert!(launch_options(&directory, json!({"ForceBuild": true})).is_err());
        for (expected_directory, expected_id, expected_digest) in [
            (root.as_path(), id, digest),
            (directory.as_path(), "changed", digest),
            (directory.as_path(), id, "changed"),
        ] {
            let mut launched = false;
            assert!(
                checked_launch(
                    &root,
                    expected_directory,
                    expected_id,
                    expected_digest,
                    options.clone(),
                    |_| {
                        launched = true;
                        Ok(json!({}))
                    }
                )
                .is_err()
            );
            assert!(!launched);
        }
        fs::write(directory.join("NOTICE"), b"tampered").map_err(|error| error.to_string())?;
        let mut launched = false;
        assert!(
            checked_launch(&root, &directory, id, digest, options, |_| {
                launched = true;
                Ok(json!({}))
            })
            .is_err()
        );
        assert!(!launched);
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn vision_projector_launch_option_is_admitted() -> crate::Result<()> {
        let root = fixture()?;
        let package = installed(&root)?;
        let directory = PathBuf::from(package["Directory"].as_str().ok_or("Missing directory.")?);
        for projector in ["bonsai", "zwz2"] {
            let options = launch_options(&directory, json!({"VisionProjector": projector}))?;
            assert_eq!(options["VisionProjector"], projector);
        }
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }
}
