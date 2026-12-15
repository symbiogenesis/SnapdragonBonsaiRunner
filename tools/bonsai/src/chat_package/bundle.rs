//! Single-file distributions use the existing ZIP and verified package contracts.
use super::{
    CheckedPackage, FILES,
    management::{Stage, create_file},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs::{self, File},
    io::{Read, Seek as _, Write},
    path::{Path, PathBuf},
};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

/// Exact compatibility marker retained by the maintenance version receipt.
pub const LAUNCHER_PROTOCOL: &str = "Bonsai executable bundle launcher protocol 1";
const MAX_IMAGE_BYTES: u64 = 512 * 1024 * 1024;
const COPY_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    #[serde(rename_all = "camelCase")]
    Create {
        package_directory: PathBuf,
        manifest_sha256: String,
        output_path: PathBuf,
    },
    #[serde(rename_all = "camelCase")]
    Inspect { executable_path: PathBuf },
    #[serde(rename_all = "camelCase")]
    Extract {
        executable_path: PathBuf,
        installation_directory: PathBuf,
    },
}

fn archive(executable: &Path) -> crate::Result<(ZipArchive<File>, String)> {
    let file = super::open(executable)?;
    if file.metadata().map_err(|error| error.to_string())?.len()
        > 6 * MAX_IMAGE_BYTES + 50 * 1024 * 1024
    {
        return Err("Executable bundle exceeds its byte limit.".into());
    }
    let mut archive = ZipArchive::new(file).map_err(|error| error.to_string())?;
    let comment = std::str::from_utf8(archive.comment()).map_err(|error| error.to_string())?;
    let digest = comment
        .strip_prefix(&format!("{LAUNCHER_PROTOCOL}:"))
        .filter(|digest| crate::identity::is_lower_hex(digest, 64))
        .ok_or("Invalid bundle identity.")?
        .to_owned();
    if archive.has_duplicate_names() {
        return Err("Duplicate bundled package central directory entries.".into());
    }
    if archive.len() != FILES.len() + 1 {
        return Err("Unexpected bundled package inventory.".into());
    }
    let mut names = std::collections::BTreeSet::new();
    for index in 0..archive.len() {
        let entry = archive.by_index(index).map_err(|error| error.to_string())?;
        let limit = {
            let name = entry.name().map_err(|error| error.to_string())?;
            if !(FILES.contains(&name.as_ref()) || name == "package.json") {
                return Err("Invalid bundled package entry.".into());
            }
            if name == "package.json" {
                super::MAX_METADATA_BYTES
            } else if name.starts_with("bin/") {
                MAX_IMAGE_BYTES
            } else {
                16 * 1024 * 1024
            }
        };
        let name = crate::zip_entry::validate_zip_entry(
            &entry,
            &crate::zip_entry::ZipEntryPolicy {
                allow_directories: false,
                min_size: 1,
                max_size: limit,
                error: "Invalid bundled package entry.",
            },
        )?;
        if !names.insert(name) {
            return Err("Invalid bundled package entry.".into());
        }
    }
    Ok((archive, digest))
}

pub(crate) fn require_windowless(file: &mut File) -> crate::Result<()> {
    crate::pe_format::require_arm64_gui_subsystem(file)
}

fn supports_bundle(file: &mut File) -> crate::Result<bool> {
    file.rewind().map_err(|error| error.to_string())?;
    let marker = LAUNCHER_PROTOCOL.as_bytes();
    let mut buffer = vec![0; COPY_CHUNK_BYTES + marker.len()];
    let mut overlap = 0;
    loop {
        crate::startup_cancel::checkpoint()?;
        let count = file
            .read(&mut buffer[overlap..overlap + COPY_CHUNK_BYTES])
            .map_err(|error| error.to_string())?;
        if count == 0 {
            return Ok(false);
        }
        let end = overlap + count;
        if buffer[..end]
            .windows(marker.len())
            .any(|window| window == marker)
        {
            return Ok(true);
        }
        overlap = (marker.len() - 1).min(end);
        buffer.copy_within(end - overlap..end, 0);
    }
}

fn verify_launcher_prefix_with(
    mut archive: ZipArchive<File>,
    package: &CheckedPackage,
) -> crate::Result<()> {
    let launcher = package
        .manifest
        .files
        .iter()
        .find(|entry| entry.name == "bin/bonsai-tools.exe")
        .ok_or("Missing verified launcher identity.")?;
    let prefix = archive
        .by_index(0)
        .map_err(|error| error.to_string())?
        .header_start();
    if launcher.bytes != prefix {
        return Err("Bundle launcher length differs.".into());
    }
    let mut image = archive.into_inner();
    image.rewind().map_err(|error| error.to_string())?;
    let mut image = image.take(prefix);
    let (_, launcher_digest) = crate::identity::hash_reader_checked(
        &mut image,
        Some(prefix),
        None,
        &mut crate::startup_cancel::checkpoint,
    )?;
    if launcher.sha256 != launcher_digest {
        return Err("Bundle launcher differs from its embedded maintenance executable.".into());
    }
    Ok(())
}

fn copy_payload(
    source: impl Read,
    destination: &mut (impl Write + ?Sized),
    size: u64,
    buffer: &mut [u8],
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<()> {
    let mut source = source.take(size.saturating_add(1));
    let mut remaining = size;
    loop {
        checkpoint()?;
        let count = match source.read(buffer) {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.to_string()),
        };
        checkpoint()?;
        if count == 0 {
            break;
        }
        remaining = remaining
            .checked_sub(u64::try_from(count).map_err(|error| error.to_string())?)
            .ok_or("Bundled package entry length differs.")?;
        destination
            .write_all(&buffer[..count])
            .map_err(|error| error.to_string())?;
    }
    if remaining != 0 {
        return Err("Bundled package entry length differs.".into());
    }
    Ok(())
}

fn unpack(
    mut archive: ZipArchive<File>,
    digest: &str,
    directory: &Path,
) -> crate::Result<CheckedPackage> {
    fs::create_dir(directory.join("bin")).map_err(|error| error.to_string())?;
    let mut buffer = vec![0; COPY_CHUNK_BYTES];
    for index in 0..archive.len() {
        crate::startup_cancel::checkpoint()?;
        let entry = archive.by_index(index).map_err(|error| error.to_string())?;
        let size = entry.size();
        let mut output = create_file(
            &directory.join(entry.name().map_err(|error| error.to_string())?.as_ref()),
        )?;
        copy_payload(
            entry,
            &mut output,
            size,
            &mut buffer,
            crate::startup_cancel::checkpoint,
        )?;
        output.sync_all().map_err(|error| error.to_string())?;
    }
    crate::startup_cancel::checkpoint()?;
    let package = super::checked_package(directory, digest)?;
    if package.manifest.schema_version != 2 {
        return Err("Bundling requires a schema-2 package.".into());
    }
    verify_launcher_prefix_with(archive, &package)?;
    Ok(package)
}

fn inspect(executable: &Path) -> crate::Result<Value> {
    let stage = Stage::new(&std::env::temp_dir())?;
    let (archive, digest) = archive(executable)?;
    let mut package = unpack(archive, &digest, &stage.0)?.receipt();
    package
        .as_object_mut()
        .ok_or("Invalid package receipt.")?
        .remove("Directory");
    package["ExecutablePath"] = json!(executable);
    Ok(package)
}

fn create(directory: &Path, digest: &str, output: &Path) -> crate::Result<Value> {
    if !output
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
    {
        return Err("Bundle output must use the .exe extension.".into());
    }
    let package = super::checked_package(directory, digest)?;
    if package.manifest.schema_version != 2 {
        return Err("Bundling requires a schema-2 package.".into());
    }
    for name in FILES.iter().filter(|name| name.starts_with("bin/")) {
        super::portable::verify(&directory.join(name))?;
    }
    bonsai_artifacts::validate_external_path(output).map_err(|error| error.to_string())?;
    if fs::exists(output).map_err(|error| error.to_string())? {
        return Err("Executable bundle output already exists.".into());
    }
    let stage = Stage::new(output.parent().ok_or("Missing bundle output parent.")?)?;
    let path = stage.0.join("application.exe");
    let mut image = super::open(&directory.join("bin/bonsai-tools.exe"))?;
    require_windowless(&mut image)?;
    if !supports_bundle(&mut image)? {
        return Err("Maintenance executable does not support the bundle launcher protocol.".into());
    }
    image.rewind().map_err(|error| error.to_string())?;
    let mut destination = create_file(&path)?;
    let size = image.metadata().map_err(|error| error.to_string())?.len();
    let mut buffer = vec![0; COPY_CHUNK_BYTES];
    copy_payload(
        image,
        &mut destination,
        size,
        &mut buffer,
        crate::startup_cancel::checkpoint,
    )?;
    let mut writer = ZipWriter::new(destination);
    writer
        .set_comment(format!("{LAUNCHER_PROTOCOL}:{}", package.manifest_sha256))
        .map_err(|error| error.to_string())?;
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for name in FILES.iter().copied().chain(std::iter::once("package.json")) {
        crate::startup_cancel::checkpoint()?;
        let input = super::open(&directory.join(name))?;
        let size = input.metadata().map_err(|error| error.to_string())?.len();
        writer
            .start_file(name, options)
            .map_err(|error| error.to_string())?;
        copy_payload(
            input,
            &mut writer,
            size,
            &mut buffer,
            crate::startup_cancel::checkpoint,
        )?;
    }
    writer
        .finish()
        .and_then(|file| file.sync_all().map_err(Into::into))
        .map_err(|error| error.to_string())?;
    let mut receipt = inspect(&path)?;
    crate::startup_cancel::checkpoint()?;
    publish_bundle(&path, output)?;
    receipt["ExecutablePath"] = json!(output);
    Ok(receipt)
}

fn publish_bundle(staged: &Path, output: &Path) -> crate::Result<()> {
    #[cfg(windows)]
    let published = bonsai_windows_credentials::rename_external_noreplace(staged, output);
    // The private Stage removes the original staging name after publication.
    #[cfg(not(windows))]
    let published = fs::hard_link(staged, output);
    published.map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            "Executable bundle output already exists.".into()
        } else {
            error.to_string()
        }
    })
}

fn extract(executable: &Path, installation: &Path) -> crate::Result<Value> {
    let (archive, digest) = archive(executable)?;
    let mut receipt =
        extract_archive(archive, &digest, installation, super::checked_package)?.receipt();
    receipt["InstallationDirectory"] = json!(installation);
    Ok(receipt)
}

fn extract_archive(
    archive: ZipArchive<File>,
    digest: &str,
    installation: &Path,
    check: impl Fn(&Path, &str) -> crate::Result<CheckedPackage>,
) -> crate::Result<CheckedPackage> {
    bonsai_artifacts::validate_external_path(installation).map_err(|error| error.to_string())?;
    fs::create_dir_all(installation).map_err(|error| error.to_string())?;
    let _guard = crate::startup_cache::lock_file_waiting(
        &installation.join("package.lock"),
        std::time::Duration::from_secs(30),
    )
    .map_err(|error| format!("Cannot own package installation: {error}"))?;
    if fs::exists(installation.join("active.json")).map_err(|error| error.to_string())? {
        let package = super::installed_package(installation, &check)?;
        if package.manifest_sha256 == digest {
            verify_launcher_prefix_with(archive, &package)?;
            return Ok(package);
        }
    }
    let stage = Stage::new(&installation.join("versions"))?;
    let package = unpack(archive, digest, &stage.0)?;
    crate::startup_cancel::checkpoint()?;
    super::management::activate_staged_locked(installation, &stage, package, check)
}

/// Pre-extracts a verified staged portable bundle into its versioned cache
/// directory so restarting to apply the update can reuse the verified files.
///
/// # Errors
/// Rejects invalid bundle archives, tampered cache entries, and extraction failures.
pub fn preextract_staged_bundle(executable: &Path) -> crate::Result<String> {
    let (archive, digest) = archive(executable)?;
    let installation = crate::data_dir::default_subpath("application-bundles")
        .map_err(|_| "Bundled chat requires LOCALAPPDATA.".to_owned())?
        .join(&digest[..24]);
    extract_archive(archive, &digest, &installation, super::checked_package)?;
    Ok(digest)
}

/// Returns the 24-character bundle directory prefix for a staged portable bundle,
/// if it can be inspected cleanly.
#[must_use]
pub fn bundle_prefix(executable: &Path) -> Option<String> {
    archive(executable)
        .ok()
        .map(|(_, digest)| digest[..24].to_owned())
}

/// Creates, inspects or extracts a verified single-file distribution.
///
/// # Errors
/// Rejects unsafe paths, changed bytes, invalid inventories and unsupported images.
pub fn run(value: Value) -> crate::Result<Value> {
    match serde_json::from_value(value).map_err(|error| error.to_string())? {
        Request::Create {
            package_directory,
            manifest_sha256,
            output_path,
        } => create(&package_directory, &manifest_sha256, &output_path),
        Request::Inspect { executable_path } => inspect(&executable_path),
        Request::Extract {
            executable_path,
            installation_directory,
        } => extract(&executable_path, &installation_directory),
    }
}

/// Reports whether the current image has a recognized bundle comment.
///
/// # Errors
/// Rejects an unavailable running executable.
pub fn current_is_bundled() -> crate::Result<bool> {
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let file = super::open(&executable)?;
    Ok(ZipArchive::new(file)
        .is_ok_and(|archive| archive.comment().starts_with(LAUNCHER_PROTOCOL.as_bytes())))
}

pub(crate) fn update_identity() -> crate::Result<(PathBuf, String)> {
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let (_, digest) = archive(&executable)?;
    let root = crate::data_dir::default_subpath("application-bundles")
        .map_err(|_| "Bundled chat requires LOCALAPPDATA.".to_owned())?
        .join(&digest[..24]);
    Ok((root, digest))
}

fn check_bundle_package(directory: &Path, digest: &str) -> crate::Result<CheckedPackage> {
    crate::startup_cancel::checkpoint()?;
    let bin = directory.join("bin");
    bonsai_artifacts::validate_external_path(&bin).map_err(|error| error.to_string())?;
    let mut directories = std::collections::BTreeMap::new();
    // Deny directory replacement while allowing sibling writes, including
    // atomic updates to active.json and extraction of other bundle versions.
    crate::bounded_input::hold_directory_chain(&bin, &mut directories, true, 3)?;
    let mut package = super::checked_package(directory, digest)?;
    if package.manifest.schema_version != 2 {
        return Err("Bundling requires a schema-2 package.".into());
    }
    package._directories = directories;
    Ok(package)
}

fn launch_extracted(
    installation: &Path,
    package: CheckedPackage,
    options: Value,
    launch: impl FnOnce(Value) -> crate::Result<Value>,
) -> crate::Result<Value> {
    // Extraction releases the package lock. Resolve the selection again while
    // the verified package paths and bytes are still held for the launch.
    let selection = super::selection(installation)?;
    if !selection
        .active
        .as_ref()
        .is_some_and(|item| package.matches(item))
    {
        return Err("The verified installed package selection changed during launch.".into());
    }
    super::inventory(&package.directory, FILES)?;
    let options = super::launch_options(&package.directory, options)?;
    let result = launch(options);
    drop(package);
    result
}

/// Extracts the current distribution and enters the existing owned chat launcher.
///
/// # Errors
/// Rejects invalid bundle bytes, cached-package corruption and unsafe launch options.
pub fn launch(arguments: &[OsString]) -> crate::Result<Value> {
    if arguments
        .iter()
        .any(|argument| argument == "--installation-directory")
    {
        return Err("Bundled chat owns its application cache directory.".into());
    }
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let (archive, digest) = archive(&executable)?;
    let installation = crate::data_dir::default_subpath("application-bundles")
        .map_err(|_| "Bundled chat requires LOCALAPPDATA.".to_owned())?
        .join(&digest[..24]);
    if !installation.is_absolute() {
        return Err("Installation directory must be expanded and absolute.".into());
    }
    let options = crate::cli::installed_chat_options(arguments)?;
    let package = extract_archive(
        archive,
        &digest,
        &installation,
        |directory, selected_digest| {
            if selected_digest == digest {
                check_bundle_package(directory, selected_digest)
            } else {
                super::checked_package(directory, selected_digest)
            }
        },
    )?;
    launch_extracted(
        &installation,
        package,
        options,
        crate::chat_launch::run_packaged,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_payload_copy_checks_cancellation_before_each_write() {
        let mut output = Vec::new();
        let mut buffer = [0; 4];
        let mut checkpoints = 0;
        let result = copy_payload(
            b"abcdefghijkl".as_slice(),
            &mut output,
            12,
            &mut buffer,
            || {
                checkpoints += 1;
                if checkpoints == 4 {
                    Err("Bundle copy cancelled.".into())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(result, Err("Bundle copy cancelled.".into()));
        assert_eq!(output, b"abcd");
        for declared in [11, 13] {
            assert_eq!(
                copy_payload(
                    b"abcdefghijkl".as_slice(),
                    &mut Vec::new(),
                    declared,
                    &mut buffer,
                    || Ok(()),
                ),
                Err("Bundled package entry length differs.".into())
            );
        }
    }

    #[test]
    fn bundle_publication_preserves_the_first_completed_output() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("bundle-create-race")?;
        let output = root.join("résumé.exe");
        let first = Stage::new(&root)?;
        let second = Stage::new(&root)?;
        let paths = [
            first.0.join("application.exe"),
            second.0.join("application.exe"),
        ];
        let contents: [&[u8]; 2] = [b"first complete image", b"second complete image"];
        for (path, bytes) in paths.iter().zip(contents) {
            fs::write(path, bytes).map_err(|error| error.to_string())?;
        }
        let ready = std::sync::Barrier::new(2);
        let publish = |path: &Path| {
            ready.wait();
            publish_bundle(path, &output)
        };
        let results = std::thread::scope(|scope| -> crate::Result<_> {
            let first = scope.spawn(|| publish(&paths[0]));
            let second = publish(&paths[1]);
            Ok([
                first.join().map_err(|_| "bundle publisher panicked")?,
                second,
            ])
        })?;
        let successful = results
            .iter()
            .position(Result::is_ok)
            .ok_or("No bundle published.")?;
        assert_eq!(
            results[1 - successful].as_ref().err().map(String::as_str),
            Some("Executable bundle output already exists.")
        );
        assert_eq!(
            fs::read(&paths[1 - successful]).map_err(|error| error.to_string())?,
            contents[1 - successful]
        );
        drop((first, second));
        assert_eq!(
            fs::read(&output).map_err(|error| error.to_string())?,
            contents[successful]
        );
        assert_eq!(
            fs::read_dir(&root)
                .map_err(|error| error.to_string())?
                .count(),
            1
        );
        Ok(())
    }

    fn fixture() -> crate::Result<(PathBuf, PathBuf, String)> {
        let root = super::super::tests::fixture()?;
        let package = super::super::installed(&root)?;
        Ok((
            root,
            PathBuf::from(package["Directory"].as_str().ok_or("Missing directory.")?),
            package["ManifestSha256"]
                .as_str()
                .ok_or("Missing digest.")?
                .into(),
        ))
    }

    fn assert_no_extraction_stage(installation: &Path) -> crate::Result<()> {
        for directory in [installation.to_path_buf(), installation.join("versions")] {
            for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
                assert!(
                    !entry
                        .map_err(|error| error.to_string())?
                        .file_name()
                        .to_string_lossy()
                        .starts_with("package-stage-")
                );
            }
        }
        Ok(())
    }

    #[test]
    fn zip_bundle_roundtrip_and_cached_tampering() -> crate::Result<()> {
        let (root, directory, digest) = fixture()?;
        let executable = root.join("one application.exe");
        assert_eq!(
            create(&directory, &digest.to_ascii_uppercase(), &executable)?,
            inspect(&executable)?
        );
        let installation = root.join("new installation");
        let receipt = extract(&executable, &installation)?;
        assert_eq!(extract(&executable, &installation)?, receipt);
        assert_no_extraction_stage(&installation)?;
        // Tampering with the executable's launcher prefix must still be rejected
        // on the already-extracted fast path.
        let mut modified_launcher = fs::read(&executable).map_err(|error| error.to_string())?;
        modified_launcher[200] ^= 1;
        let altered = root.join("altered-launcher.exe");
        fs::write(&altered, modified_launcher).map_err(|error| error.to_string())?;
        assert!(extract(&altered, &installation).is_err());
        let cached = PathBuf::from(receipt["Directory"].as_str().ok_or("Missing directory.")?);
        fs::write(cached.join("NOTICE"), b"tampered").map_err(|error| error.to_string())?;
        assert!(extract(&executable, &installation).is_err());
        assert!(create(&directory, &digest, &executable).is_err());
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn stored_bundle_and_deflated_bundle_enforce_the_expanded_manifest_limit()
    -> Result<(), Box<dyn std::error::Error>> {
        let (root, directory, _) = fixture()?;
        let limit = usize::try_from(super::super::MAX_METADATA_BYTES)?;
        let mut manifest = fs::read(directory.join("package.json"))?;
        assert!(manifest.len() < limit);
        for (format, method) in [
            ("stored", CompressionMethod::Stored),
            ("deflated", CompressionMethod::Deflated),
        ] {
            for length in [limit, limit + 1] {
                manifest.resize(length, b' ');
                let digest = crate::identity::sha256(&manifest);
                let executable = root.join(format!("{format}-{length}.exe"));
                let mut output = create_file(&executable)?;
                output.write_all(&fs::read(directory.join("bin/bonsai-tools.exe"))?)?;
                let mut writer = ZipWriter::new(output);
                writer.set_comment(format!("{LAUNCHER_PROTOCOL}:{digest}"))?;
                let options = SimpleFileOptions::default().compression_method(method);
                for name in FILES {
                    writer.start_file(*name, options)?;
                    writer.write_all(&fs::read(directory.join(name))?)?;
                }
                writer.start_file("package.json", options)?;
                writer.write_all(&manifest)?;
                drop(writer.finish()?);

                let installation = root.join(format!("install-{format}-{length}"));
                if length == limit {
                    assert_eq!(inspect(&executable)?["ManifestSha256"], digest);
                    assert_eq!(
                        extract(&executable, &installation)?["ManifestSha256"],
                        digest
                    );
                    assert_eq!(
                        super::super::installed(&installation)?["ManifestSha256"],
                        digest
                    );
                } else {
                    assert_eq!(
                        inspect(&executable),
                        Err("Invalid bundled package entry.".into())
                    );
                    assert_eq!(
                        extract(&executable, &installation),
                        Err("Invalid bundled package entry.".into())
                    );
                    assert!(!installation.exists());
                }
            }
        }
        crate::fs_guard::remove_dir_all_with_retry(&root)?;
        Ok(())
    }

    #[test]
    fn bundled_launch_holds_verified_paths_and_rejects_a_changed_selection() -> crate::Result<()> {
        let (root, directory, digest) = fixture()?;
        let executable = root.join("application.exe");
        create(&directory, &digest, &executable)?;
        let installation = root.join("installation");
        let extract_for_launch = || {
            let (archive, digest) = archive(&executable)?;
            extract_archive(archive, &digest, &installation, check_bundle_package)
        };
        let first = extract_for_launch()?;
        let directory = first.directory.clone();
        launch_extracted(
            &installation,
            first,
            json!({"NoSpeechModels": true}),
            |options| {
                assert_eq!(
                    options["ChatPath"],
                    json!(directory.join("bin/bonsai-chat.exe"))
                );
                #[cfg(windows)]
                {
                    assert!(fs::write(directory.join("NOTICE"), b"changed").is_err());
                    assert!(fs::rename(directory.join("bin"), directory.join("moved")).is_err());
                }
                Ok(Value::Null)
            },
        )?;
        let cached = extract_for_launch()?;
        let mut selection = super::super::selection(&installation)?;
        selection
            .active
            .as_mut()
            .ok_or("Missing active package.")?
            .id = format!("0.2.0-{}-{digest}", "a".repeat(40));
        fs::write(
            installation.join("active.json"),
            serde_json::to_vec(&selection).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let mut launched = false;
        let result = launch_extracted(&installation, cached, json!({}), |_| {
            launched = true;
            Ok(Value::Null)
        });
        assert!(!launched);
        assert_eq!(
            result,
            Err("The verified installed package selection changed during launch.".into())
        );
        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
    }

    #[test]
    fn bundle_rejects_console_launcher_before_publication() -> crate::Result<()> {
        let (root, directory, _) = fixture()?;
        let image_path = directory.join("bin/bonsai-tools.exe");
        let mut image = fs::read(&image_path).map_err(|error| error.to_string())?;
        image[220..222].copy_from_slice(&3_u16.to_le_bytes());
        fs::write(&image_path, &image).map_err(|error| error.to_string())?;
        let manifest_path = directory.join("package.json");
        let mut manifest: Value =
            serde_json::from_slice(&fs::read(&manifest_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        let files = manifest["files"].as_array_mut().ok_or("Missing files.")?;
        let entry = files
            .iter_mut()
            .find(|entry| entry["name"] == "bin/bonsai-tools.exe")
            .ok_or("Missing launcher.")?;
        entry["sha256"] = json!(crate::identity::sha256(&image));
        let bytes = serde_json::to_vec(&manifest).map_err(|error| error.to_string())?;
        fs::write(manifest_path, &bytes).map_err(|error| error.to_string())?;
        let output = root.join("console.exe");
        let error = create(&directory, &crate::identity::sha256(&bytes), &output)
            .err()
            .ok_or("A console launcher was accepted.")?;
        assert!(error.contains("GUI-subsystem"));
        assert!(!output.exists());
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn extraction_rejects_a_tampered_unselected_version_without_replacing_it() -> crate::Result<()>
    {
        let (root, directory, digest) = fixture()?;
        let executable = root.join("application.exe");
        create(&directory, &digest, &executable)?;
        let installation = root.join("installation");
        let receipt = extract(&executable, &installation)?;
        let active = installation.join("active.json");
        fs::remove_file(&active).map_err(|error| error.to_string())?;
        let notice =
            Path::new(receipt["Directory"].as_str().ok_or("Missing directory.")?).join("NOTICE");
        fs::write(&notice, b"changed").map_err(|error| error.to_string())?;

        assert!(extract(&executable, &installation).is_err());
        assert_eq!(
            fs::read(notice).map_err(|error| error.to_string())?,
            b"changed"
        );
        assert!(!active.exists());
        assert_no_extraction_stage(&installation)?;
        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
    }

    #[test]
    fn cancelled_bundle_activation_preserves_the_active_selection() -> crate::Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let (root, directory, digest) = fixture()?;
        let _root_guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let executable = root.join("application.exe");
        create(&directory, &digest, &executable)?;
        let installation = root.join("installation");
        let original = extract(&executable, &installation)?;
        let active = installation.join("active.json");
        let original_selection = fs::read(&active).map_err(|error| error.to_string())?;

        let manifest = directory.join("package.json");
        let mut bytes = fs::read(&manifest).map_err(|error| error.to_string())?;
        bytes.push(b' ');
        fs::write(&manifest, &bytes).map_err(|error| error.to_string())?;
        let replacement = root.join("replacement.exe");
        create(&directory, &crate::identity::sha256(&bytes), &replacement)?;
        let (archive, replacement_digest) = archive(&replacement)?;

        let cancelled = Arc::new(AtomicBool::new(false));
        let result = crate::startup_cancel::with_peer_cancellation(&cancelled, || {
            extract_archive(
                archive,
                &replacement_digest,
                &installation,
                |path, digest| {
                    let checked = super::super::checked_package(path, digest)?;
                    if digest == replacement_digest {
                        cancelled.store(true, Ordering::Release);
                    }
                    Ok(checked)
                },
            )
        });
        assert_eq!(
            result.err().as_deref(),
            Some("Startup operation cancelled after a peer failed.")
        );
        assert_eq!(
            fs::read(&active).map_err(|error| error.to_string())?,
            original_selection
        );
        assert_eq!(
            super::super::installed(&installation)?["Id"],
            original["Id"]
        );
        assert_no_extraction_stage(&installation)?;
        assert_eq!(
            extract(&replacement, &installation)?["ManifestSha256"],
            replacement_digest
        );
        assert_eq!(
            super::super::installed(&installation)?["ManifestSha256"],
            replacement_digest
        );
        assert_ne!(
            fs::read(&active).map_err(|error| error.to_string())?,
            original_selection
        );
        assert_no_extraction_stage(&installation)?;
        Ok(())
    }

    #[test]
    fn zip_bundle_rejects_corruption_truncation_and_unsafe_inventory() -> crate::Result<()> {
        let (root, directory, digest) = fixture()?;
        let executable = root.join("application.exe");
        create(&directory, &digest, &executable)?;
        let original = fs::read(&executable).map_err(|error| error.to_string())?;
        let (mut archive, _) = archive(&executable)?;
        let data = usize::try_from(
            archive
                .by_index(0)
                .map_err(|error| error.to_string())?
                .data_start()
                .ok_or("Missing ZIP data offset.")?,
        )
        .map_err(|error| error.to_string())?;
        drop(archive);
        for position in [200, data, original.len() - 1] {
            let mut changed = original.clone();
            if position == data {
                // BTYPE=3 is reserved; changing BFINAL alone can preserve decoded bytes.
                changed[position] = (changed[position] & !0x06) | 0x06;
            } else {
                changed[position] ^= 1;
            }
            fs::write(&executable, changed).map_err(|error| error.to_string())?;
            assert!(inspect(&executable).is_err());
            assert!(extract(&executable, &root.join("rejected")).is_err());
        }
        fs::write(&executable, &original[..original.len() - 1])
            .map_err(|error| error.to_string())?;
        assert!(inspect(&executable).is_err());
        assert!(create(&directory, &digest, Path::new("relative.exe")).is_err());
        let manifest_path = directory.join("package.json");
        let mut manifest: Value =
            serde_json::from_slice(&fs::read(&manifest_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        manifest["files"][0]["name"] = json!("../outside.exe");
        let bytes = serde_json::to_vec(&manifest).map_err(|error| error.to_string())?;
        fs::write(&manifest_path, &bytes).map_err(|error| error.to_string())?;
        assert!(
            create(
                &directory,
                &crate::identity::sha256(&bytes),
                &root.join("rejected.exe")
            )
            .is_err()
        );
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn zip_bundle_rejects_duplicate_central_directory_entries()
    -> Result<(), Box<dyn std::error::Error>> {
        let (root, directory, digest) = fixture()?;
        let _root_guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let executable = root.join("application.exe");
        let mut output = create_file(&executable)?;
        output.write_all(&fs::read(directory.join("bin/bonsai-tools.exe"))?)?;
        let mut writer = ZipWriter::new(output);
        writer.set_comment(format!("{LAUNCHER_PROTOCOL}:{digest}"))?;
        for name in FILES.iter().copied().chain(["package.json"]) {
            writer.start_file(name, SimpleFileOptions::default())?;
            writer.write_all(&fs::read(directory.join(name))?)?;
        }
        let extra = "NOTlCE";
        writer.start_file(extra, SimpleFileOptions::default())?;
        writer.write_all(&fs::read(directory.join("NOTICE"))?)?;
        drop(writer.finish()?);

        let mut bytes = fs::read(&executable)?;
        // The ZIP index has the expected unique-name count after coalescing.
        let central_name = bytes
            .windows(extra.len())
            .rposition(|name| name == extra.as_bytes())
            .ok_or("Missing fixture central directory name.")?;
        bytes[central_name..central_name + extra.len()].copy_from_slice(b"NOTICE");
        let fixture_archive = ZipArchive::new(std::io::Cursor::new(&bytes))?;
        assert!(fixture_archive.has_duplicate_names());
        assert_eq!(fixture_archive.len(), FILES.len() + 1);
        fs::write(&executable, bytes)?;

        let expected = "Duplicate bundled package central directory entries.";
        let installation = root.join("rejected-installation");
        assert_eq!(inspect(&executable), Err(expected.into()));
        assert_eq!(extract(&executable, &installation), Err(expected.into()));
        assert!(!installation.exists());
        Ok(())
    }

    #[test]
    fn concurrent_extract_serializes_on_package_lock_and_returns_identical_receipts()
    -> crate::Result<()> {
        let (root, directory, digest) = fixture()?;
        let executable = root.join("concurrent-bundle.exe");
        create(&directory, &digest, &executable)?;
        let installation = root.join("shared-installation");

        let (r1, r2) = std::thread::scope(|scope| -> crate::Result<(Value, Value)> {
            let h1 = scope.spawn(|| extract(&executable, &installation));
            let h2 = scope.spawn(|| extract(&executable, &installation));
            let r1 = h1.join().map_err(|_| "worker 1 panicked".to_owned())??;
            let r2 = h2.join().map_err(|_| "worker 2 panicked".to_owned())??;
            Ok((r1, r2))
        })?;
        assert_eq!(r1, r2);
        assert_no_extraction_stage(&installation)?;
        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
    }
}
