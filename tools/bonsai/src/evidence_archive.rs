//! Offline preservation and retrieval of an explicitly reviewed evidence selection.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
};

use bonsai_artifacts::{
    VerifiedFile, open_locked_file, open_locked_file_sequential, validate_external_path,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::identity::{hash_reader_checked, is_lower_hex, sha256};

mod replay;

const MANIFEST: &str = "evidence-manifest.json";
const MANIFEST_LIMIT: u64 = 1024 * 1024;
const FILE_LIMIT: u64 = 64 * 1024 * 1024;
const TOTAL_LIMIT: u64 = 256 * 1024 * 1024;
const ENTRY_LIMIT: usize = 4096;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Select {
        #[serde(rename = "sourceDirectory")]
        source: PathBuf,
        #[serde(rename = "credentialFreeSelectionReviewed")]
        reviewed: bool,
        identities: Value,
        paths: Vec<String>,
    },
    Seal {
        #[serde(rename = "sourceDirectory")]
        source: PathBuf,
        #[serde(rename = "outputDirectory")]
        output: PathBuf,
        #[serde(rename = "credentialFreeSelectionReviewed")]
        reviewed: bool,
        identities: Value,
        files: Vec<Entry>,
    },
    Verify {
        #[serde(rename = "directory")]
        directory: PathBuf,
        #[serde(rename = "manifestSha256")]
        digest: String,
    },
    Restore {
        #[serde(rename = "directory")]
        directory: PathBuf,
        #[serde(rename = "manifestSha256")]
        digest: String,
        #[serde(rename = "outputDirectory")]
        output: PathBuf,
    },
    #[serde(rename = "offline-replay")]
    OfflineReplay(replay::OfflineReplayRequest),
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Entry {
    path: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    kind: String,
    credential_free_selection_reviewed: bool,
    identities: Value,
    files: Vec<Entry>,
}

fn file_objects(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|files| files.iter().all(Value::is_object))
}

fn contains_local_path_text(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (index, _) in bytes.iter().enumerate() {
        let tail = &bytes[index..];
        let prev = index.checked_sub(1).map(|i| bytes[i]);
        let drive = tail.len() >= 3
            && tail[0].is_ascii_alphabetic()
            && tail[1] == b':'
            && matches!(tail[2], b'\\' | b'/')
            && prev.is_none_or(|byte| !byte.is_ascii_alphanumeric());
        let file_url = tail.len() >= 7 && tail[..7].eq_ignore_ascii_case(b"file://");
        let path_start = prev.is_none_or(|byte| {
            matches!(
                byte,
                b' ' | b'\t'
                    | b'\n'
                    | b'\r'
                    | b'"'
                    | b'\''
                    | b'`'
                    | b'='
                    | b'('
                    | b'['
                    | b'<'
                    | b','
                    | b';'
                    | b':'
            )
        });
        let unc = tail.len() >= 3
            && match &tail[..2] {
                b"\\\\" | b"\\/" | b"/\\" => true,
                // Keep the authority separator of an absolute URL valid.
                b"//" => path_start && prev != Some(b':'),
                _ => false,
            }
            && !tail[2].is_ascii_whitespace()
            && !tail[2].is_ascii_control()
            && !matches!(tail[2], b'\\' | b'/');
        let posix_home = path_start
            && ((tail.len() >= 7 && tail[..7].eq_ignore_ascii_case(b"/users/"))
                || (tail.len() >= 6 && tail[..6].eq_ignore_ascii_case(b"/home/")));
        if drive || unc || file_url || posix_home {
            return true;
        }
    }
    false
}

fn contains_local_path(value: &Value) -> bool {
    match value {
        Value::String(text) => contains_local_path_text(text),
        Value::Array(items) => items.iter().any(contains_local_path),
        Value::Object(map) => map
            .iter()
            .any(|(key, item)| contains_local_path_text(key) || contains_local_path(item)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

fn safe_error(error: impl std::fmt::Display) -> String {
    let message = error.to_string();
    if contains_local_path_text(&message) {
        "Evidence archive operation failed without disclosing local paths.".into()
    } else {
        message
    }
}

fn external(path: &Path) -> crate::Result<()> {
    validate_external_path(path).map_err(safe_error)
}

fn safe_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 240 {
        return false;
    }
    let parts = name.split('/').collect::<Vec<_>>();
    parts.len() <= 16
        && parts
            .first()
            .is_some_and(|part| !part.eq_ignore_ascii_case(MANIFEST))
        && parts.iter().all(|part| {
            let stem = part
                .split('.')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            !part.is_empty()
                && !part.starts_with('.')
                && !part.ends_with(['.', ' '])
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
                && !matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
                && !(stem.len() == 4
                    && (stem.starts_with("com") || stem.starts_with("lpt"))
                    && matches!(stem.as_bytes()[3], b'1'..=b'9'))
                && !matches!(
                    stem.as_str(),
                    "credentials" | "keys" | "conversations" | "models" | "adapters"
                )
        })
        && !matches!(
            name.rsplit('.')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "gguf" | "safetensors" | "exe" | "dll" | "key" | "pem" | "pfx" | "wav" | "flac"
        )
}

fn validate_review(reviewed: bool, identities: &Value) -> crate::Result<()> {
    if !reviewed
        || identities.as_object().is_none_or(serde_json::Map::is_empty)
        || contains_local_path(identities)
    {
        return Err(
            "A reviewed credential-free selection and path-free capture identities are required."
                .into(),
        );
    }
    Ok(())
}

fn validate_paths<'a>(names: impl ExactSizeIterator<Item = &'a str> + Clone) -> crate::Result<()> {
    if !(1..=ENTRY_LIMIT).contains(&names.len()) {
        return Err("Evidence selection requires a bounded nonempty path inventory.".into());
    }
    let mut paths = BTreeSet::new();
    for name in names.clone() {
        if !safe_name(name) || !paths.insert(name.to_ascii_lowercase()) {
            return Err("Evidence selection contains an unsafe or duplicate file path.".into());
        }
    }
    // Directory components use one spelling across the complete selection.
    let mut directories = BTreeMap::new();
    for name in names {
        for (index, _) in name.match_indices('/') {
            let directory = &name[..index];
            let key = directory.to_ascii_lowercase();
            if paths.contains(&key) {
                return Err("Evidence file and directory names conflict.".into());
            }
            if directories
                .insert(key, directory)
                .is_some_and(|previous| previous != directory)
            {
                return Err("Evidence directory spelling differs across selected files.".into());
            }
        }
    }
    Ok(())
}

fn add_extent(total: u64, bytes: u64) -> crate::Result<u64> {
    if bytes > FILE_LIMIT {
        return Err("Evidence selection contains an oversized file.".into());
    }
    total
        .checked_add(bytes)
        .filter(|total| *total <= TOTAL_LIMIT)
        .ok_or_else(|| "Evidence selection exceeds the aggregate byte bound.".into())
}

fn validate(manifest: &Manifest) -> crate::Result<u64> {
    if manifest.schema_version != 1 || manifest.kind != "bonsai-qualification-evidence" {
        return Err("Invalid evidence manifest schema or kind.".into());
    }
    validate_review(
        manifest.credential_free_selection_reviewed,
        &manifest.identities,
    )?;
    validate_paths(manifest.files.iter().map(|entry| entry.path.as_str()))?;
    let mut total = 0;
    for entry in &manifest.files {
        if !is_lower_hex(&entry.sha256, 64) {
            return Err("Evidence selection requires a lowercase SHA-256 for each file.".into());
        }
        total = add_extent(total, entry.bytes)?;
    }
    Ok(total)
}

fn manifest_bytes(manifest: &Manifest) -> crate::Result<Vec<u8>> {
    let bytes = serde_json::to_vec(manifest).map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).map_err(|_| "Evidence manifest length overflow.")?
        > MANIFEST_LIMIT
    {
        return Err("Evidence manifest exceeds its byte bound.".into());
    }
    Ok(bytes)
}

struct ManifestGuard {
    _file: File,
    _directories: BTreeMap<PathBuf, File>,
}

fn read_manifest(
    directory: &Path,
    digest: &str,
) -> crate::Result<(Vec<u8>, Manifest, ManifestGuard)> {
    if !is_lower_hex(digest, 64) {
        return Err("The independently retained manifest SHA-256 is required.".into());
    }
    let mut directories = BTreeMap::new();
    hold_directories(directory, &mut directories)?;
    let path = directory.join(MANIFEST);
    let mut input = open_locked_file(&path).map_err(safe_error)?;
    let bytes =
        crate::bounded_input::read(&mut input, MANIFEST_LIMIT).map_err(|error| match error {
            crate::bounded_input::Error::Bound => {
                "Evidence manifest differs from its independently retained identity.".into()
            }
            crate::bounded_input::Error::Io(error) => safe_error(error),
        })?;
    if sha256(&bytes) != digest {
        return Err("Evidence manifest differs from its independently retained identity.".into());
    }
    let value = crate::strict_json::decode(&bytes).map_err(|_| "Invalid evidence manifest.")?;
    if !value.is_object() || !file_objects(&value["files"]) {
        return Err("Evidence manifest and file entries must be objects.".into());
    }
    let manifest = serde_json::from_value(value).map_err(|_| "Invalid evidence manifest.")?;
    Ok((
        bytes,
        manifest,
        ManifestGuard {
            _file: input,
            _directories: directories,
        },
    ))
}

fn inventory(directory: &Path, manifest: &Manifest, sealed: bool) -> crate::Result<()> {
    let mut expected = BTreeSet::new();
    if sealed {
        expected.insert(MANIFEST.to_owned());
    }
    for entry in &manifest.files {
        expected.insert(entry.path.clone());
        for (index, _) in entry.path.match_indices('/') {
            expected.insert(entry.path[..index].to_owned());
        }
    }
    let mut seen = BTreeSet::new();
    let mut pending = vec![PathBuf::new()];
    while let Some(relative) = pending.pop() {
        external(&directory.join(&relative))?;
        for entry in fs::read_dir(directory.join(&relative)).map_err(safe_error)? {
            let entry = entry.map_err(safe_error)?;
            let path = relative.join(entry.file_name());
            let name = path
                .to_str()
                .ok_or("Evidence paths must be Unicode.")?
                .replace('\\', "/");
            if !expected.contains(&name) || !seen.insert(name) {
                return Err("Evidence archive contains unexpected or duplicate entries.".into());
            }
            let metadata = fs::symlink_metadata(entry.path()).map_err(safe_error)?;
            if bonsai_artifacts::is_redirect(&metadata) {
                return Err("Evidence archive contains a redirected path.".into());
            }
            if metadata.is_dir() {
                pending.push(path);
            } else if !metadata.is_file() {
                return Err("Evidence archive contains a special file.".into());
            }
        }
    }
    if seen != expected {
        return Err("Evidence archive inventory is incomplete.".into());
    }
    Ok(())
}

struct SelectionGuards<'a> {
    directory: &'a Path,
    manifest: &'a Manifest,
    files: Vec<VerifiedFile>,
    _directories: BTreeMap<PathBuf, File>,
}

fn guards<'a>(directory: &'a Path, manifest: &'a Manifest) -> crate::Result<SelectionGuards<'a>> {
    let mut directories = BTreeMap::new();
    hold_directories(directory, &mut directories)?;
    let mut files = Vec::new();
    for entry in &manifest.files {
        let path = directory.join(&entry.path);
        hold_directories(
            path.parent().ok_or("Missing evidence parent.")?,
            &mut directories,
        )?;
        files.push(VerifiedFile::verify(&path, entry.bytes, &entry.sha256).map_err(safe_error)?);
    }
    Ok(SelectionGuards {
        directory,
        manifest,
        files,
        _directories: directories,
    })
}

fn create(path: &Path) -> crate::Result<File> {
    external(path)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(0).custom_flags(0x0020_0000);
    }
    options.open(path).map_err(safe_error)
}

fn hold_directories(path: &Path, handles: &mut BTreeMap<PathBuf, File>) -> crate::Result<()> {
    external(path)?;
    // Hold ancestors from the root down before opening each descendant.
    crate::bounded_input::hold_directory_chain(path, handles, true, 1).map_err(safe_error)?;
    external(path)?;
    Ok(())
}

fn select(
    source: &Path,
    reviewed: bool,
    identities: Value,
    paths: Vec<String>,
) -> crate::Result<Value> {
    validate_review(reviewed, &identities)?;
    validate_paths(paths.iter().map(String::as_str))?;
    let mut directories = BTreeMap::new();
    hold_directories(source, &mut directories)?;
    let mut files = Vec::with_capacity(paths.len());
    let mut total = 0;
    for path in paths {
        let input = source.join(&path);
        hold_directories(
            input.parent().ok_or("Missing evidence parent.")?,
            &mut directories,
        )?;
        let mut file = open_locked_file_sequential(&input).map_err(safe_error)?;
        let bytes = file.metadata().map_err(safe_error)?.len();
        total = add_extent(total, bytes)?;
        let (_, sha256) = hash_reader_checked(&mut file, Some(bytes), None, &mut || Ok(()))
            .map_err(safe_error)?;
        files.push(Entry {
            path,
            bytes,
            sha256,
        });
    }
    let manifest = Manifest {
        schema_version: 1,
        kind: "bonsai-qualification-evidence".into(),
        credential_free_selection_reviewed: reviewed,
        identities,
        files,
    };
    // Reject selections that would exceed the size bound when sealed.
    manifest_bytes(&manifest)?;
    Ok(
        json!({"schemaVersion":1,"kind":"bonsai-qualification-evidence-selection",
        "credentialFreeSelectionReviewed":reviewed,"identities":manifest.identities,
        "files":manifest.files,"bytes":total}),
    )
}

fn separate_trees(source: &Path, output: &Path) -> bool {
    let parts = |path: &Path| {
        path.components()
            .map(|part| part.as_os_str().to_string_lossy().to_ascii_lowercase())
            .collect::<Vec<_>>()
    };
    let source = parts(source);
    let output = parts(output);
    !source.starts_with(&output) && !output.starts_with(&source)
}

fn copy(
    selection: &SelectionGuards<'_>,
    output: &Path,
    bytes: &[u8],
    digest: &str,
) -> crate::Result<()> {
    let directory = selection.directory;
    let manifest = selection.manifest;
    external(directory)?;
    external(output)?;
    let parent = output.parent().ok_or("Missing output parent.")?;
    let mut directory_guards = BTreeMap::new();
    hold_directories(parent, &mut directory_guards)?;
    // Resolve existing ancestry before comparison, including Windows short-name
    // aliases and the actual filesystem's case spelling. The output leaf is new.
    let source_identity = fs::canonicalize(directory).map_err(safe_error)?;
    let output_identity = fs::canonicalize(parent)
        .map_err(safe_error)?
        .join(output.file_name().ok_or("Missing output directory name.")?);
    if !separate_trees(&source_identity, &output_identity) {
        return Err("Evidence source and destination must be separate directory trees.".into());
    }
    // A fresh directory and create_new files preserve every existing backup.
    fs::create_dir(output).map_err(safe_error)?;
    hold_directories(output, &mut directory_guards)?;
    let mut buffer = vec![0_u8; 64 * 1024];
    for (entry, verified) in manifest.files.iter().zip(&selection.files) {
        let mut parent = output.to_owned();
        let parts = entry.path.split('/').collect::<Vec<_>>();
        for part in &parts[..parts.len() - 1] {
            parent.push(part);
            external(&parent)?;
            match fs::create_dir(&parent) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(safe_error(error)),
            }
            // Hold every new level before creating its descendants.
            hold_directories(&parent, &mut directory_guards)?;
        }
        let path = output.join(&entry.path);
        // Verification rewinds this handle and retains it for the full copy.
        let mut source = verified.file().ok_or("Missing verified evidence file.")?;
        let mut destination = create(&path)?;
        let mut remaining = entry.bytes;
        loop {
            let count = source.read(&mut buffer).map_err(safe_error)?;
            if count == 0 {
                break;
            }
            remaining = remaining
                .checked_sub(u64::try_from(count).map_err(|_| "Evidence read length overflow.")?)
                .ok_or("Evidence input grew during copying.")?;
            destination
                .write_all(&buffer[..count])
                .map_err(safe_error)?;
        }
        if remaining != 0 {
            return Err("Evidence copy differs from the selected identity.".into());
        }
        destination.sync_all().map_err(safe_error)?;
    }
    // Callers hold verified source files. Hash the flushed copies independently
    // and check their inventory while holding the verified destination handles.
    // A failed payload copy never reaches the manifest write.
    let _copied = guards(output, manifest)?;
    inventory(output, manifest, false)?;
    let mut destination = create(&output.join(MANIFEST))?;
    destination.write_all(bytes).map_err(safe_error)?;
    destination.sync_all().map_err(safe_error)?;
    drop(destination);
    let (_bytes, _manifest, _manifest_guard) = read_manifest(output, digest)?;
    inventory(output, manifest, true)
}

fn restore_verified(directory: &Path, digest: &str, output: &Path) -> crate::Result<Manifest> {
    let (bytes, manifest, _manifest_guard) = read_manifest(directory, digest)?;
    validate(&manifest)?;
    let selection = guards(directory, &manifest)?;
    inventory(directory, &manifest, true)?;
    copy(&selection, output, &bytes, digest)?;
    Ok(manifest)
}

fn receipt(digest: &str, manifest: &Manifest) -> crate::Result<Value> {
    Ok(
        json!({"schemaVersion":1,"kind":"bonsai-qualification-evidence-integrity",
        "manifestSha256":digest,"files":manifest.files.len(),
        "bytes":validate(manifest)?,"identities":manifest.identities,"integrityVerified":true,
        "qualificationGranted":false,"defaultPromotionQualified":false,
        "scope":"Exact selected bytes and archive inventory only. The caller must retain this digest separately and arrange durable storage; this is no execution, provenance, independent review or promotion verdict."}),
    )
}

/// Select, seal, verify or restore explicit credential-free qualification evidence.
///
/// No capture is downloaded and no directory is selected recursively. Verification
/// requires a separately retained manifest digest. Failed writes leave an unsealed
/// new directory; existing archives are never replaced or removed.
///
/// # Errors
/// Rejects unreviewed selections, unsafe or Git paths, missing/changed bytes,
/// unanchored manifests, extra files, oversized inputs and existing destinations.
pub fn run(request: Value) -> crate::Result<Value> {
    if !cfg!(windows) {
        return Err("Evidence archival requires Windows file and ancestor guards.".into());
    }
    if request["operation"] == "seal" && !file_objects(&request["files"]) {
        return Err("Evidence selection requires an array of file objects.".into());
    }
    match serde_json::from_value(request).map_err(|error| crate::cli::bounded_json_error(&error))? {
        Request::Select {
            source,
            reviewed,
            identities,
            paths,
        } => select(&source, reviewed, identities, paths),
        Request::Seal {
            source,
            output,
            reviewed,
            identities,
            files,
        } => {
            let manifest = Manifest {
                schema_version: 1,
                kind: "bonsai-qualification-evidence".into(),
                credential_free_selection_reviewed: reviewed,
                identities,
                files,
            };
            validate(&manifest)?;
            let bytes = manifest_bytes(&manifest)?;
            let selection = guards(&source, &manifest)?;
            let digest = sha256(&bytes);
            copy(&selection, &output, &bytes, &digest)?;
            receipt(&digest, &manifest)
        }
        Request::Verify { directory, digest } => {
            let (_bytes, manifest, _manifest_guard) = read_manifest(&directory, &digest)?;
            validate(&manifest)?;
            let _guards = guards(&directory, &manifest)?;
            inventory(&directory, &manifest, true)?;
            receipt(&digest, &manifest)
        }
        Request::Restore {
            directory,
            digest,
            output,
        } => {
            let manifest = restore_verified(&directory, &digest, &output)?;
            receipt(&digest, &manifest)
        }
        Request::OfflineReplay(replay_request) => replay::run(replay_request),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evidence_selection_rejects_aliases_credentials_and_conflicts() {
        for name in [
            "../capture.json",
            "a\\b",
            "a//b",
            "a/./b",
            "a/../b",
            "C:/a",
            ".git/a",
            "NUL.txt",
            "a/COM1.log",
            "evidence-manifest.json",
            "EVIDENCE-MANIFEST.JSON",
            "Evidence-Manifest.json/payload.json",
            "a./b",
            "keys/private.json",
            "conversations/a.json",
            "model.gguf",
            "x.safetensors",
            "x.key",
        ] {
            assert!(!safe_name(name), "{name}");
        }
        for names in [
            ["a.json", "A.json"],
            ["a", "A/b.json"],
            ["Observations/a.json", "observations/b.json"],
            ["observations/First/a.json", "observations/first/b.json"],
        ] {
            let manifest = Manifest {
                schema_version: 1,
                kind: "bonsai-qualification-evidence".into(),
                credential_free_selection_reviewed: true,
                identities: json!({"source":"retained"}),
                files: names
                    .into_iter()
                    .map(|path| Entry {
                        path: path.into(),
                        bytes: 0,
                        sha256: sha256(b""),
                    })
                    .collect(),
            };
            assert!(validate(&manifest).is_err());
        }
    }

    #[test]
    #[cfg(windows)]
    fn evidence_archive_rejects_overlapping_trees_with_windows_path_aliases() {
        for source in [
            r"C:\scratch\source",
            r"C:\scratch\source\",
            r"C:\scratch\\source\\",
            "C:/scratch/source/",
        ] {
            for output in [
                r"C:\scratch\source\archive",
                r"c:\SCRATCH\SOURCE",
                r"C:\scratch",
            ] {
                assert!(!separate_trees(Path::new(source), Path::new(output)));
            }
        }
        assert!(separate_trees(
            Path::new(r"C:\scratch\source"),
            Path::new(r"C:\scratch\archive")
        ));
    }

    #[cfg(windows)]
    fn seal(root: &Path) -> crate::Result<Value> {
        let source = root.join("source");
        fs::create_dir(&source).map_err(|error| error.to_string())?;
        fs::create_dir(source.join("observations")).map_err(|error| error.to_string())?;
        fs::write(
            source.join("observations/no-go.json"),
            b"{\"passed\":false}\r\n",
        )
        .map_err(|error| error.to_string())?;
        fs::write(source.join("empty.log"), []).map_err(|error| error.to_string())?;
        // An unselected file is never discovered or copied, even in the source root.
        fs::write(source.join("not-selected.txt"), b"unselected")
            .map_err(|error| error.to_string())?;
        run(
            json!({"operation":"seal","sourceDirectory":source,"outputDirectory":root.join("archive"),
            "credentialFreeSelectionReviewed":true,
            "identities":{"repositoryRevision":"frozen-source","runUrl":"retained-run","result":"no-go"},
            "files":[{"path":"observations/no-go.json","bytes":18,"sha256":sha256(b"{\"passed\":false}\r\n")},
                {"path":"empty.log","bytes":0,"sha256":sha256(b"")}]}),
        )
    }

    #[test]
    #[cfg(windows)]
    fn evidence_archive_output_directory_guards_deny_replacement() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("Bonsai-Evidence")?;
        let child = root.join("destination");
        fs::create_dir(&child).map_err(|error| error.to_string())?;
        let mut guards = BTreeMap::new();
        hold_directories(&child, &mut guards)?;
        assert!(fs::rename(&child, root.join("replaced")).is_err());
        drop(guards);
        fs::rename(child, root.join("replaced")).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn evidence_archive_retrieves_exact_losing_bytes_without_original_runner() -> crate::Result<()>
    {
        let root = crate::bounded_input::ScratchDir::new("Bonsai-Evidence")?;
        let report = seal(root.path())?;
        let digest = report["manifestSha256"]
            .as_str()
            .ok_or("Missing manifest digest.")?;
        assert_eq!(report["integrityVerified"], true);
        assert_eq!(report["qualificationGranted"], false);
        assert_eq!(report["files"], 2);
        assert!(!root.join("archive/not-selected.txt").exists());
        // Retrieval starts after the original capture directory is gone.
        fs::rename(root.join("source"), root.join("unavailable-source"))
            .map_err(|error| error.to_string())?;
        let restored = run(
            json!({"operation":"restore","directory":root.join("archive"),
            "manifestSha256":digest,"outputDirectory":root.join("retrieved")}),
        )?;
        assert_eq!(restored["identities"], report["identities"]);
        assert_eq!(
            run(
                json!({"operation":"verify","directory":root.join("retrieved"),
            "manifestSha256":digest})
            )?["manifestSha256"],
            digest
        );
        assert_eq!(
            fs::read(root.join("retrieved/observations/no-go.json"))
                .map_err(|error| error.to_string())?,
            b"{\"passed\":false}\r\n"
        );
        assert_eq!(
            fs::read(root.join("archive").join(MANIFEST)).map_err(|error| error.to_string())?,
            fs::read(root.join("retrieved").join(MANIFEST)).map_err(|error| error.to_string())?
        );
        assert!(
            run(
                json!({"operation":"restore","directory":root.join("archive"),
            "manifestSha256":digest,"outputDirectory":root.join("retrieved")})
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn evidence_archive_rejects_changed_missing_extra_and_unanchored_bytes() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("Bonsai-Evidence")?;
        let report = seal(root.path())?;
        let archive = root.join("archive");
        let digest = report["manifestSha256"]
            .as_str()
            .ok_or("Missing manifest digest.")?;
        let request = json!({"operation":"verify","directory":archive,"manifestSha256":digest});
        let manifest = archive.join(MANIFEST);
        let (mut bytes, _manifest, guard) = read_manifest(&archive, digest)?;
        assert!(fs::write(&manifest, &bytes).is_err());
        assert!(fs::rename(&manifest, archive.join("rename.json")).is_err());
        assert!(fs::rename(&archive, root.join("renamed-archive")).is_err());
        drop(guard);
        let path = root.join("archive/observations/no-go.json");
        fs::write(&path, b"{\"passed\":true }\r\n").map_err(|error| error.to_string())?;
        assert!(run(request.clone()).is_err());
        fs::write(&path, b"{\"passed\":false}\r\n").map_err(|error| error.to_string())?;
        fs::write(root.join("archive/extra.json"), []).map_err(|error| error.to_string())?;
        assert!(run(request.clone()).is_err());
        fs::remove_file(root.join("archive/extra.json")).map_err(|error| error.to_string())?;
        fs::remove_file(root.join("archive/empty.log")).map_err(|error| error.to_string())?;
        assert!(run(request.clone()).is_err());
        fs::write(root.join("archive/empty.log"), []).map_err(|error| error.to_string())?;
        assert!(run(json!({"operation":"verify","directory":root.join("archive"),"manifestSha256":"0".repeat(64)})).is_err());

        let text = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
        let duplicate = text.replace(r#""result":"no-go""#, r#""result":"go","result":"no-go""#);
        assert_ne!(duplicate, text);
        let mut positional: Value =
            serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        let first_file = &positional["files"][0];
        positional["files"][0] = json!([
            first_file["path"],
            first_file["bytes"],
            first_file["sha256"]
        ]);
        for changed in [duplicate, positional.to_string()] {
            fs::write(&manifest, &changed).map_err(|error| error.to_string())?;
            assert!(
                run(json!({
                    "operation":"verify", "directory":archive,
                    "manifestSha256":sha256(changed.as_bytes())
                }))
                .is_err()
            );
        }

        bytes.push(b' ');
        fs::write(manifest, bytes).map_err(|error| error.to_string())?;
        assert!(run(request).is_err());
        Ok(())
    }

    #[test]
    fn evidence_archive_rejects_local_user_and_unc_paths_in_identities_and_errors() {
        for bad_identity in [
            json!({"source": r"C:\Users\alice\evidence"}),
            json!({"nested": ["ok", r"\\server\share\logs"]}),
            json!({"nested": ["ok", "//server/share/logs"]}),
            json!({"source": r"retained at /\server/share/logs"}),
            json!({"macPath": "/Users/alice/tmp/run.json"}),
            json!({"linuxPath": "/home/bob/.cache/model"}),
            json!({r"C:\Users\alice": "ok"}),
            json!({"url": "file:///Users/alice/archive.json"}),
        ] {
            let manifest = Manifest {
                schema_version: 1,
                kind: "bonsai-qualification-evidence".into(),
                credential_free_selection_reviewed: true,
                identities: bad_identity,
                files: vec![Entry {
                    path: "summary.json".into(),
                    bytes: 0,
                    sha256: sha256(b""),
                }],
            };
            assert!(validate(&manifest).is_err());
        }

        let valid_url = Manifest {
            schema_version: 1,
            kind: "bonsai-qualification-evidence".into(),
            credential_free_selection_reviewed: true,
            identities: json!({"runUrl": "https://github.com/org/repo/actions/runs/123"}),
            files: vec![Entry {
                path: "summary.json".into(),
                bytes: 0,
                sha256: sha256(b""),
            }],
        };
        assert!(validate(&valid_url).is_ok());

        let receipt_value = receipt(&sha256(b""), &valid_url).ok();
        assert!(receipt_value.is_some());
        if let Some(value) = receipt_value {
            assert!(
                value
                    .as_object()
                    .is_some_and(|obj| !obj.contains_key("directory"))
            );
        }

        for message in [
            r"open failed at C:\Users\alice\secret.json",
            "open failed at //server/users/alice/secret.json",
        ] {
            let redacted = safe_error(message);
            assert!(!redacted.contains("alice"));
            assert!(!redacted.contains("secret.json"));
        }

        if cfg!(windows) {
            let err = run(json!({
                "operation": "bad-op-C:\\Users\\alice\\secret",
                "directory": r"C:\Temp\x"
            }))
            .err()
            .unwrap_or_default();
            assert!(!err.contains("alice"));
        }
    }
}
