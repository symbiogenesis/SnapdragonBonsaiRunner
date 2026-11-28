//! Bounded release discovery, verified portable replacement and legacy MSI handoff.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use bonsai_artifacts::validate_external_path;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

mod policy;
mod portable;
mod transfer;

use policy::{Candidate, Version};

const REPOSITORY: &str = "symbiogenesis/SnapdragonBonsaiRunner";
const LEGACY_REPOSITORY: &str = "symbiogenesis/SwiftBonsai2Runner";
const TARGET: &str = "aarch64-pc-windows-msvc";
const MAX_METADATA: u64 = 2 * 1024 * 1024;
const MAX_INSTALLER: u64 = 512 * 1024 * 1024;
pub(crate) const UPDATE_EXIT_CODE: u32 = 42;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    #[serde(rename_all = "camelCase")]
    PortableCheck {
        #[serde(default)]
        manual: bool,
    },
    #[serde(rename_all = "camelCase")]
    PortableDownload {
        version: String,
        #[serde(default)]
        progress_path: Option<PathBuf>,
    },
    #[serde(rename_all = "camelCase")]
    PortableInstall {
        version: String,
        handoff_path: PathBuf,
        release_identity: String,
        #[serde(default = "restart_by_default")]
        restart: bool,
    },
    ReplacePortable(portable::Replacement),
    #[serde(rename_all = "camelCase")]
    Check {
        installation_directory: PathBuf,
        #[serde(default)]
        manual: bool,
    },
    #[serde(rename_all = "camelCase")]
    Download {
        installation_directory: PathBuf,
        version: String,
        #[serde(default)]
        progress_path: Option<PathBuf>,
    },
    #[serde(rename_all = "camelCase")]
    Install {
        installation_directory: PathBuf,
        version: String,
        handoff_path: PathBuf,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Handoff {
    schema_version: u32,
    installation_directory: PathBuf,
    version: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PortableHandoff {
    schema_version: u32,
    distribution: String,
    version: String,
    release_identity: String,
    #[serde(default = "restart_by_default")]
    restart: bool,
}

const fn restart_by_default() -> bool {
    true
}

impl PortableHandoff {
    fn verify(&self, published: &policy::Installer) -> crate::Result<()> {
        if self.schema_version != 2
            || self.distribution != "portable-executable"
            || published.distribution() != policy::Distribution::Portable
        {
            return Err("Unsupported or changed portable update handoff.".into());
        }
        published.validate(&self.version)?;
        published.verify_release_identity(&self.release_identity)
    }
}

fn external(path: &Path) -> crate::Result<()> {
    validate_external_path(path).map_err(|error| error.to_string())
}

fn installation(root: &Path, require_current_exe: bool) -> crate::Result<Value> {
    external(root)?;
    let maintenance = root.join("maintenance/bonsai-tools.exe");
    external(&maintenance)?;
    if require_current_exe
        && std::env::current_exe().map_err(|error| error.to_string())? != maintenance
    {
        return Err("Automatic updates require the installed MSI maintenance executable.".into());
    }
    let selected =
        crate::chat_package::run(json!({"operation": "installed", "installationDirectory": root}))?;
    if selected["Manifest"]["schemaVersion"] != 2
        || selected["Manifest"]["version"] != env!("CARGO_PKG_VERSION")
        || selected["Manifest"]["target"] != TARGET
    {
        return Err("The active MSI package does not match this updater build.".into());
    }
    let package_directory = PathBuf::from(
        selected["Directory"]
            .as_str()
            .ok_or("Missing installed package directory.")?,
    );
    if crate::startup_cache::digest_file(&maintenance)?
        != crate::startup_cache::digest_file(&package_directory.join("bin/bonsai-tools.exe"))?
    {
        return Err("Installed maintenance and package identities disagree.".into());
    }
    Ok(selected)
}

fn cache_root() -> crate::Result<PathBuf> {
    let root = crate::data_dir::default_subpath("updates")
        .map_err(|_| "LOCALAPPDATA is required for updates.".to_owned())?;
    external(&root)?;
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    external(&root)?;
    Ok(root)
}

fn staged(version: &str) -> crate::Result<PathBuf> {
    Version::parse(version)?;
    let directory = cache_root()?.join(version);
    external(&directory)?;
    Ok(directory)
}

fn staged_for_replacement_in(
    current_updates: &Path,
    legacy_updates: Option<&Path>,
    version: &str,
) -> crate::Result<Option<PathBuf>> {
    Version::parse(version)?;
    let current = current_updates.join(version);
    if external(&current).is_ok() && current.join("verified-release.json").is_file() {
        return Ok(Some(current));
    }
    if let Some(legacy_updates) = legacy_updates {
        let legacy = legacy_updates.join(version);
        if external(&legacy).is_ok() && legacy.join("verified-release.json").is_file() {
            return Ok(Some(legacy));
        }
    }
    Ok(None)
}

fn staged_for_replacement(version: &str) -> crate::Result<PathBuf> {
    Version::parse(version)?;
    let current_updates = crate::data_dir::default_subpath("updates")
        .map_err(|_| "LOCALAPPDATA is required for updates.".to_owned())?;
    let legacy_updates = crate::data_dir::legacy_subpath("updates");
    if let Some(existing) =
        staged_for_replacement_in(&current_updates, legacy_updates.as_deref(), version)?
    {
        return Ok(existing);
    }
    staged(version)
}

fn discover(working: &Path, manual: bool) -> crate::Result<(bool, Option<Candidate>)> {
    let data = if manual {
        manual_cached_release_catalog(working)?
    } else {
        cached_release_catalog(working)?
    };
    policy::select(&data, env!("CARGO_PKG_VERSION"))
}

fn collect_releases(
    mut fetch: impl FnMut(u32) -> crate::Result<Vec<u8>>,
) -> crate::Result<Vec<u8>> {
    let mut releases = Vec::new();
    for page in 1..=3 {
        let bytes = fetch(page)?;
        let entries: Vec<Value> =
            serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        if entries.len() > 100 {
            return Err("GitHub returned an oversized release page.".into());
        }
        let complete = entries.len() < 100;
        releases.extend(entries);
        if complete {
            return serde_json::to_vec(&releases).map_err(|error| error.to_string());
        }
    }
    Err(
        "The release catalog exceeds this check's limit; cannot determine the newest release."
            .into(),
    )
}

fn release_catalog(working: &Path) -> crate::Result<Vec<u8>> {
    collect_releases(|page| {
        transfer::resilient_metadata(
            &format!("https://api.github.com/repos/{REPOSITORY}/releases?per_page=100&page={page}"),
            working,
        )
    })
}

fn cached_release_catalog(working: &Path) -> crate::Result<Vec<u8>> {
    collect_releases(|page| {
        transfer::cached_metadata(
            &format!("https://api.github.com/repos/{REPOSITORY}/releases?per_page=100&page={page}"),
            working,
        )
    })
}

fn manual_cached_release_catalog(working: &Path) -> crate::Result<Vec<u8>> {
    collect_releases(|page| {
        transfer::manual_cached_metadata(
            &format!("https://api.github.com/repos/{REPOSITORY}/releases?per_page=100&page={page}"),
            working,
        )
    })
}

fn portable_installation() -> crate::Result<Value> {
    let (root, digest) = crate::chat_package::bundle::update_identity()?;
    let selected =
        crate::chat_package::run(json!({"operation": "installed", "installationDirectory": root}))?;
    if selected["ManifestSha256"] != digest
        || selected["Manifest"]["schemaVersion"] != 2
        || selected["Manifest"]["version"] != env!("CARGO_PKG_VERSION")
        || selected["Manifest"]["target"] != TARGET
    {
        return Err("Portable update requires the current verified bundle package.".into());
    }
    Ok(selected)
}

fn published_portable_release(version: &str, working: &Path) -> crate::Result<Candidate> {
    Version::parse(version)?;
    let (_, candidate) = policy::select_portable(&release_catalog(working)?, "0.0.0")?;
    candidate
        .filter(|candidate| candidate.version == version)
        .ok_or_else(|| {
            "The selected update is no longer the newest published release; check again.".into()
        })
}

fn verified_portable_release(
    candidate: &Candidate,
    working: &Path,
) -> crate::Result<policy::Installer> {
    release_metadata(
        candidate,
        working,
        MetadataMode::FreshResilient,
        policy::Distribution::Portable,
    )
}

type AssetMetadata = fn(&policy::Asset, &Path) -> crate::Result<Vec<u8>>;
type Metadata = fn(&str, &Path) -> crate::Result<Vec<u8>>;

#[derive(Clone, Copy)]
enum MetadataMode {
    Conditional { bypass_offline: bool },
    FreshResilient,
}

const fn metadata_functions(mode: MetadataMode) -> (AssetMetadata, Metadata) {
    match mode {
        MetadataMode::Conditional {
            bypass_offline: false,
        } => (transfer::cached_asset_metadata, transfer::cached_metadata),
        MetadataMode::Conditional {
            bypass_offline: true,
        } => (
            transfer::manual_cached_asset_metadata,
            transfer::manual_cached_metadata,
        ),
        MetadataMode::FreshResilient => (
            transfer::resilient_asset_metadata,
            transfer::resilient_metadata,
        ),
    }
}

fn release_metadata(
    candidate: &Candidate,
    working: &Path,
    mode: MetadataMode,
    distribution: policy::Distribution,
) -> crate::Result<policy::Installer> {
    let (asset_fn, metadata_fn) = metadata_functions(mode);
    let commit_url = format!(
        "https://api.github.com/repos/{REPOSITORY}/commits/v{}",
        candidate.version
    );
    let peer_cancel = Arc::new(AtomicBool::new(false));
    let (manifest, checksums, commit) = std::thread::scope(|scope| {
        let manifest_cancel = Arc::clone(&peer_cancel);
        let manifest_handle = std::thread::Builder::new()
            .name("update-manifest".into())
            .spawn_scoped(scope, move || {
                crate::startup_cancel::with_peer_cancellation(&manifest_cancel, || {
                    let result = asset_fn(&candidate.manifest, working);
                    if result.is_err() {
                        manifest_cancel.store(true, Ordering::Release);
                    }
                    result
                })
            })
            .map_err(|error| error.to_string())?;
        let checksums_cancel = Arc::clone(&peer_cancel);
        let checksums_handle = std::thread::Builder::new()
            .name("update-checksums".into())
            .spawn_scoped(scope, move || {
                crate::startup_cancel::with_peer_cancellation(&checksums_cancel, || {
                    let result = asset_fn(&candidate.checksums, working);
                    if result.is_err() {
                        checksums_cancel.store(true, Ordering::Release);
                    }
                    result
                })
            })
            .map_err(|error| error.to_string())?;
        let commit = crate::startup_cancel::with_peer_cancellation(&peer_cancel, || {
            let result = metadata_fn(&commit_url, working);
            if result.is_err() {
                peer_cancel.store(true, Ordering::Release);
            }
            result
        });
        let manifest = manifest_handle
            .join()
            .map_err(|_| "Update manifest worker stopped unexpectedly.".to_owned())?;
        let checksums = checksums_handle
            .join()
            .map_err(|_| "Update checksum worker stopped unexpectedly.".to_owned())?;
        Ok::<_, String>((manifest, checksums, commit))
    })?;
    let (manifest, checksums, commit) = match (manifest, checksums, commit) {
        (Ok(manifest), Ok(checksums), Ok(commit)) => (manifest, checksums, commit),
        (m, c, s) => {
            for error in [m.err(), c.err(), s.err()].into_iter().flatten() {
                if error != "Startup operation cancelled after a peer failed." {
                    return Err(error);
                }
            }
            return Err("Startup operation cancelled after a peer failed.".into());
        }
    };
    let application = match distribution {
        policy::Distribution::Portable => policy::portable(candidate, &manifest, &checksums)?,
        policy::Distribution::Installer => policy::installer(candidate, &manifest, &checksums)?,
    };
    application.verify_source(&commit)?;
    Ok(application)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProgressSnapshot<'a> {
    phase: &'a str,
    downloaded_bytes: u64,
    total_bytes: u64,
}

struct ProgressReporter {
    path: Option<PathBuf>,
    last_phase: &'static str,
    last_emit: Option<Instant>,
}

impl ProgressReporter {
    fn new(path: Option<&Path>) -> crate::Result<Self> {
        if let Some(path) = path {
            external(path)?;
        }
        Ok(Self {
            path: path.map(Path::to_path_buf),
            last_phase: "",
            last_emit: None,
        })
    }

    fn report(&mut self, phase: &'static str, downloaded_bytes: u64, total_bytes: u64) {
        let Some(path) = &self.path else {
            return;
        };
        let phase_changed = phase != self.last_phase;
        let completed = total_bytes > 0 && downloaded_bytes >= total_bytes;
        if !phase_changed
            && !completed
            && self
                .last_emit
                .is_some_and(|at| at.elapsed() < Duration::from_millis(150))
        {
            return;
        }
        if let Ok(bytes) = serde_json::to_vec(&ProgressSnapshot {
            phase,
            downloaded_bytes,
            total_bytes,
        }) {
            let _ = transfer::write_current(path, &bytes);
            self.last_phase = phase;
            self.last_emit = Some(Instant::now());
        }
    }
}

fn portable_download(version: &str, progress_path: Option<&Path>) -> crate::Result<Value> {
    let reporter = Mutex::new(ProgressReporter::new(progress_path)?);
    if let Ok(mut guard) = reporter.lock() {
        guard.report("checking", 0, 0);
    }
    portable_installation()?;
    Version::parse(version)?.newer_than_current()?;
    let directory = staged(version)?;
    fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
    external(&directory)?;
    let _lock = crate::startup_cache::lock_file(&directory.join("update.lock"))?;
    let candidate = published_portable_release(version, &directory)?;
    let published = verified_portable_release(&candidate, &directory)?;
    let expected_bytes = published.asset.bytes;
    let identity = stage_portable_with(&directory, version, &published, |path| {
        crate::startup_download::receive_repair_observed_with_timeout(
            &published.asset.url,
            path,
            expected_bytes,
            &published.asset.sha256,
            &directory,
            Duration::from_secs(180),
            &mut |activity| {
                let (phase, downloaded) = match activity {
                    crate::startup_download::RepairActivity::VerifyingExisting => ("checking", 0),
                    crate::startup_download::RepairActivity::Downloading { offset } => {
                        ("downloading", offset)
                    }
                    crate::startup_download::RepairActivity::VerifyingDownloaded
                    | crate::startup_download::RepairActivity::Publishing => {
                        ("verifying", expected_bytes)
                    }
                };
                if let Ok(mut guard) = reporter.lock() {
                    guard.report(phase, downloaded, expected_bytes);
                }
                Ok(())
            },
            |downloaded, total| {
                if let Ok(mut guard) = reporter.lock() {
                    guard.report("downloading", downloaded, total);
                }
            },
        )
    })?;
    if let Ok(mut guard) = reporter.lock() {
        guard.report("preparing", expected_bytes, expected_bytes);
    }
    crate::startup_cancel::checkpoint()?;
    let _preextracted = crate::chat_package::bundle::preextract_staged_bundle(
        &directory.join(&published.asset.name),
    );
    crate::startup_cancel::checkpoint()?;
    Ok(json!({"Status": "downloaded", "Version": version, "ReleaseIdentity": identity}))
}

fn stage_portable_with(
    directory: &Path,
    version: &str,
    published: &policy::Installer,
    receive: impl FnOnce(&Path) -> crate::Result<()>,
) -> crate::Result<String> {
    published.validate(version)?;
    if published.distribution() != policy::Distribution::Portable {
        return Err("Portable staging requires the selected executable release.".into());
    }
    crate::startup_cancel::checkpoint()?;
    receive(&directory.join(&published.asset.name))?;
    let _verified = verify_asset(directory, published)?;
    // A poisoned local receipt must not make every later download fail. Fresh
    // publication plus immutable verified bytes authenticate this replacement;
    // an earlier confirmation remains bound to its own release fingerprint.
    transfer::write_current(
        &directory.join("verified-release.json"),
        &serde_json::to_vec(published).map_err(|error| error.to_string())?,
    )?;
    published.release_identity()
}

fn portable_queue(
    version: &str,
    handoff: &Path,
    release_identity: &str,
    restart: bool,
) -> crate::Result<Value> {
    Version::parse(version)?.newer_than_current()?;
    let selected = portable_installation()?;
    let directory = staged(version)?;
    let _lock = crate::startup_cache::lock_file_waiting(
        &directory.join("update.lock"),
        Duration::from_secs(5),
    )?;
    let candidate = published_portable_release(version, &directory)?;
    let fresh = verified_portable_release(&candidate, &directory)?;
    fresh.verify_release_identity(release_identity)?;
    let _guard = verify_stage(&directory, version, &fresh)?;
    let startup_request = startup_handoff(handoff)?;
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let chat = PathBuf::from(
        selected["Directory"]
            .as_str()
            .ok_or("Missing package directory.")?,
    )
    .join("bin/bonsai-chat.exe");
    if startup_request["PortableExecutable"] != json!(executable)
        || startup_request["ChatPath"] != json!(chat)
    {
        return Err("Portable update handoff belongs to another application launch.".into());
    }
    // This command follows a new explicit confirmation and fresh verification.
    // A leftover file from a lost response is replaced, never accepted as prior
    // authorization; only the UI's successful dedicated exit activates it.
    write_portable_handoff(handoff, version, release_identity, &fresh, restart)?;
    Ok(json!({"Status": "queued", "Version": version}))
}

fn write_portable_handoff(
    path: &Path,
    version: &str,
    release_identity: &str,
    published: &policy::Installer,
    restart: bool,
) -> crate::Result<()> {
    let request = PortableHandoff {
        schema_version: 2,
        distribution: "portable-executable".into(),
        version: version.into(),
        release_identity: release_identity.into(),
        restart,
    };
    request.verify(published)?;
    transfer::write_current(
        path,
        &serde_json::to_vec(&request).map_err(|error| error.to_string())?,
    )
}

fn startup_handoff(handoff: &Path) -> crate::Result<Value> {
    external(handoff)?;
    let name = handoff
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("Missing update handoff name.")?;
    if !name.starts_with("chat-startup-") || !name.ends_with(".update.json") || name.len() > 160 {
        return Err("Updates require the current native launcher's startup handoff.".into());
    }
    let startup = handoff.with_extension("").with_extension("json");
    serde_json::from_slice(&transfer::read_bounded(&startup, MAX_METADATA)?)
        .map_err(|error| error.to_string())
}

fn verified_release(candidate: &Candidate, working: &Path) -> crate::Result<policy::Installer> {
    release_metadata(
        candidate,
        working,
        MetadataMode::FreshResilient,
        policy::Distribution::Installer,
    )
}

fn selected_release(version: &str, working: &Path) -> crate::Result<Candidate> {
    Version::parse(version)?.newer_than_current()?;
    let (_, candidate) = policy::select(&release_catalog(working)?, env!("CARGO_PKG_VERSION"))?;
    candidate
        .filter(|candidate| candidate.version == version)
        .ok_or_else(|| {
            "The selected update is no longer the newest published release; check again.".into()
        })
}

fn download(root: &Path, version: &str, progress_path: Option<&Path>) -> crate::Result<Value> {
    let mut reporter = ProgressReporter::new(progress_path)?;
    reporter.report("checking", 0, 0);
    installation(root, true)?;
    Version::parse(version)?.newer_than_current()?;
    let directory = staged(version)?;
    fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
    external(&directory)?;
    let _lock = crate::startup_cache::lock_file(&directory.join("update.lock"))?;
    let candidate = selected_release(version, &directory)?;
    let installer = verified_release(&candidate, &directory)?;
    let path = directory.join(&installer.asset.name);
    reporter.report("downloading", 0, installer.asset.bytes);
    crate::startup_download::receive_with_timeout(
        &installer.asset.url,
        &path,
        installer.asset.bytes,
        &installer.asset.sha256,
        &directory,
        Duration::from_secs(180),
    )?;
    reporter.report("verifying", installer.asset.bytes, installer.asset.bytes);
    transfer::write_new_or_identical(
        &directory.join("verified-release.json"),
        &serde_json::to_vec(&installer).map_err(|error| error.to_string())?,
    )?;
    Ok(json!({"Status": "downloaded", "Version": version, "ReleaseUrl": candidate.release_url}))
}

fn verify_stage(
    directory: &Path,
    version: &str,
    published: &policy::Installer,
) -> crate::Result<bonsai_artifacts::VerifiedFile> {
    published.validate(version)?;
    let bytes = transfer::read_bounded(&directory.join("verified-release.json"), MAX_METADATA)?;
    let installer: policy::Installer =
        serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    installer.validate(version)?;
    if installer != *published {
        return Err(
            "The staged update differs from the published release; download and confirm it again."
                .into(),
        );
    }
    verify_asset(directory, &installer)
}

fn verify_portable_replacement_stage(
    directory: &Path,
    version: &str,
    published: &policy::Installer,
    release_identity: Option<&str>,
) -> crate::Result<bonsai_artifacts::VerifiedFile> {
    published.validate(version)?;
    if published.distribution() != policy::Distribution::Portable {
        return Err(
            "Portable replacement requires a published portable executable release.".into(),
        );
    }
    let expected = release_identity
        .map(|identity| published.resolve_portable_replacement(identity))
        .transpose()?;
    let bytes = transfer::read_bounded(&directory.join("verified-release.json"), MAX_METADATA)?;
    let staged: policy::Installer =
        serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let matches = match expected {
        Some(expected) => staged == expected,
        None => {
            staged == *published
                || published
                    .legacy_portable_handoff()
                    .is_some_and(|legacy| staged == legacy)
        }
    };
    if !matches {
        return Err(
            "The staged update differs from the published release; download and confirm it again."
                .into(),
        );
    }
    verify_asset(directory, &staged)
}

fn verify_asset(
    directory: &Path,
    installer: &policy::Installer,
) -> crate::Result<bonsai_artifacts::VerifiedFile> {
    let path = directory.join(&installer.asset.name);
    bonsai_artifacts::VerifiedFile::verify_with(
        &path,
        installer.asset.bytes,
        &installer.asset.sha256,
        || {
            crate::startup_cancel::checkpoint()
                .map_err(|_| bonsai_artifacts::ArtifactError::Cancelled)
        },
    )
    .map_err(|error| error.to_string())
}

fn queue(root: &Path, version: &str, handoff: &Path) -> crate::Result<Value> {
    installation(root, true)?;
    let directory = staged(version)?;
    let _lock = crate::startup_cache::lock_file_waiting(
        &directory.join("update.lock"),
        Duration::from_secs(5),
    )?;
    let candidate = selected_release(version, &directory)?;
    let fresh = verified_release(&candidate, &directory)?;
    let _guard = verify_stage(&directory, version, &fresh)?;
    external(handoff)?;
    let name = handoff
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("Missing update handoff name.")?;
    if !name.starts_with("chat-startup-") || !name.ends_with(".update.json") || name.len() > 160 {
        return Err("Updates require the current native launcher's startup handoff.".into());
    }
    let startup = handoff.with_extension("").with_extension("json");
    // The exact path is also retained independently by the launcher. A stale
    // handoff or a request for a different package cannot change that selection.
    let startup_request: Value =
        serde_json::from_slice(&transfer::read_bounded(&startup, MAX_METADATA)?)
            .map_err(|error| error.to_string())?;
    let chat = PathBuf::from(
        startup_request["ChatPath"]
            .as_str()
            .ok_or("Missing startup chat identity.")?,
    );
    let selected = installation(root, true)?;
    let expected = PathBuf::from(
        selected["Directory"]
            .as_str()
            .ok_or("Missing package identity.")?,
    )
    .join("bin/bonsai-chat.exe");
    if chat != expected {
        return Err("Update handoff belongs to another application package.".into());
    }
    let payload = serde_json::to_vec(&Handoff {
        schema_version: 1,
        installation_directory: root.to_owned(),
        version: version.into(),
    })
    .map_err(|error| error.to_string())?;
    transfer::write_current(handoff, &payload)?;
    Ok(json!({"Status": "queued", "Version": version}))
}

fn prune_locked_directory(path: &Path, lock_name: &str) -> bool {
    let lock_path = path.join(lock_name);
    let Ok(lock) = crate::startup_cache::lock_file(&lock_path) else {
        return false;
    };
    let Ok(entries) = fs::read_dir(path) else {
        return false;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            return false;
        };
        if entry.file_name().to_str() == Some(lock_name) {
            continue;
        }
        let child = entry.path();
        if external(&child).is_err() {
            return false;
        }
        let Ok(metadata) = fs::symlink_metadata(&child) else {
            return false;
        };
        if bonsai_artifacts::is_redirect(&metadata) {
            return false;
        }
        let removed = if metadata.is_dir() {
            crate::fs_guard::remove_dir_all_with_retry(&child)
        } else {
            crate::fs_guard::remove_file_with_retry(&child)
        };
        if removed.is_err() {
            return false;
        }
    }
    drop(lock);
    // Remove the lockfile and directory non-recursively so a concurrent opener
    // that acquires the lock immediately after `drop(lock)` blocks deletion.
    if fs::remove_file(&lock_path).is_err() {
        return false;
    }
    fs::remove_dir(path).is_ok()
}

fn prune_obsolete_updates_in(
    updates_root: &Path,
    current_version: Version,
) -> crate::Result<usize> {
    external(updates_root)?;
    let Ok(entries) = fs::read_dir(updates_root) else {
        return Ok(0);
    };
    let mut removed = 0_usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if external(&path).is_err() {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.is_dir() || bonsai_artifacts::is_redirect(&metadata) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if name == "http" {
            continue;
        }
        let Ok(version) = Version::parse(name) else {
            continue;
        };
        if version > current_version {
            continue;
        }
        if prune_locked_directory(&path, "update.lock") {
            removed += 1;
        }
    }
    Ok(removed)
}

fn prune_obsolete_bundles_in(bundles_root: &Path, keep_prefixes: &[&str]) -> crate::Result<usize> {
    external(bundles_root)?;
    let Ok(entries) = fs::read_dir(bundles_root) else {
        return Ok(0);
    };
    let mut removed = 0_usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if external(&path).is_err() {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !metadata.is_dir() || bonsai_artifacts::is_redirect(&metadata) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if !crate::identity::is_lower_hex(name, 24) || keep_prefixes.contains(&name) {
            continue;
        }
        if prune_locked_directory(&path, "package.lock") {
            removed += 1;
        }
    }
    Ok(removed)
}

fn prune_obsolete_updates_best_effort(current_version: &str) {
    if let (Ok(version), Ok(updates_root)) = (
        Version::parse(current_version),
        crate::data_dir::default_subpath("updates"),
    ) {
        let _ = prune_obsolete_updates_in(&updates_root, version);
    }
}

fn prune_obsolete_caches_best_effort(
    current_bundle_digest: &str,
    staged_candidate: Option<&Candidate>,
) {
    prune_obsolete_updates_best_effort(env!("CARGO_PKG_VERSION"));
    if let Ok(bundles_root) = crate::data_dir::default_subpath("application-bundles") {
        let mut keep = Vec::new();
        if current_bundle_digest.len() >= 24 {
            keep.push(current_bundle_digest[..24].to_owned());
        }
        if let Some(candidate) = staged_candidate
            && let Ok(dir) = staged(&candidate.version)
            && let Some(prefix) =
                crate::chat_package::bundle::bundle_prefix(&dir.join(&candidate.msi.name))
        {
            keep.push(prefix);
        }
        let keep_refs: Vec<&str> = keep.iter().map(String::as_str).collect();
        let _ = prune_obsolete_bundles_in(&bundles_root, &keep_refs);
    }
}

/// Checks for, downloads, or queues an explicit installed application update.
///
/// # Errors
/// Rejects unsupported hosts/installations, release identities, untrusted asset
/// paths, downloads exceeding bounds, changed bytes and invalid launch handoffs.
pub fn run(value: Value) -> crate::Result<Value> {
    if !cfg!(all(windows, target_arch = "aarch64")) {
        return Err("Application updates require native Windows ARM64.".into());
    }
    match serde_json::from_value(value).map_err(|error| error.to_string())? {
        Request::PortableCheck { manual } => {
            // Discovery is read-only. Admit the running bundle without hashing
            // every extracted application executable on each timer tick. The
            // download and installation gates still verify the full package.
            let (_, current_digest) = crate::chat_package::bundle::update_identity()?;
            let working = cache_root()?;
            let catalog = if manual {
                manual_cached_release_catalog(&working)?
            } else {
                cached_release_catalog(&working)?
            };
            let (published, candidate) =
                policy::select_portable(&catalog, env!("CARGO_PKG_VERSION"))?;
            prune_obsolete_caches_best_effort(&current_digest, candidate.as_ref());
            if let Some(candidate) = candidate {
                let published = release_metadata(
                    &candidate,
                    &working,
                    MetadataMode::Conditional {
                        bypass_offline: manual,
                    },
                    policy::Distribution::Portable,
                )?;
                Ok(json!({"Status": "available", "Version": candidate.version,
                    "ReleaseIdentity": published.release_identity()?}))
            } else {
                Ok(json!({"Status": if published { "current" } else { "no-release" }}))
            }
        }
        Request::PortableDownload {
            version,
            progress_path,
        } => portable_download(&version, progress_path.as_deref()),
        Request::PortableInstall {
            version,
            handoff_path,
            release_identity,
            restart,
        } => portable_queue(&version, &handoff_path, &release_identity, restart),
        Request::ReplacePortable(request) => {
            let result = portable::replace(&request);
            #[cfg(windows)]
            if let Err(error) = &result {
                bonsai_windows_process::show_startup_error(error);
            }
            result
        }
        Request::Check {
            installation_directory,
            manual,
        } => {
            installation(&installation_directory, true)?;
            let working = cache_root()?;
            let (published, candidate) = discover(&working, manual)?;
            if let Some(candidate) = candidate {
                release_metadata(
                    &candidate,
                    &working,
                    MetadataMode::Conditional {
                        bypass_offline: manual,
                    },
                    policy::Distribution::Installer,
                )?;
                Ok(
                    json!({"Status": "available", "Version": candidate.version, "ReleaseUrl": candidate.release_url}),
                )
            } else {
                Ok(
                    json!({"Status": if published { "current" } else { "no-release" }, "Version": env!("CARGO_PKG_VERSION")}),
                )
            }
        }
        Request::Download {
            installation_directory,
            version,
            progress_path,
        } => download(&installation_directory, &version, progress_path.as_deref()),
        Request::Install {
            installation_directory,
            version,
            handoff_path,
        } => queue(&installation_directory, &version, &handoff_path),
    }
}

pub(crate) fn apply_after_exit(handoff: &Path) -> crate::Result<Value> {
    external(handoff)?;
    let bytes = transfer::read_bounded(handoff, 8192)?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if value["distribution"] == "portable-executable" {
        return apply_portable_after_exit(handoff, value);
    }
    let request: Handoff = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if request.schema_version != 1 {
        return Err("Unsupported update handoff schema.".into());
    }
    installation(&request.installation_directory, true)?;
    let directory = staged(&request.version)?;
    let _lock = crate::startup_cache::lock_file_waiting(
        &directory.join("update.lock"),
        Duration::from_secs(5),
    )?;
    // The cache is user-writable. Never let a rewritten receipt authenticate
    // replacement bytes after the UI's earlier confirmation and verification.
    let candidate = selected_release(&request.version, &directory)?;
    let published = verified_release(&candidate, &directory)?;
    let immutable_installer = verify_stage(&directory, &request.version, &published)?;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        use std::process::{Command, Stdio};
        let installer = crate::startup_download::system_tool("msiexec.exe")?;
        let install_folder = format!("INSTALLFOLDER={}", request.installation_directory.display());
        // Consume authorization before process creation. A failed spawn requires
        // a new confirmation; cleanup failure must never follow a live installer.
        fs::remove_file(handoff).map_err(|error| error.to_string())?;
        let process = Command::new(installer)
            .arg("/i")
            .arg(immutable_installer.path())
            .arg("/passive")
            .arg("/norestart")
            .arg(install_folder)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0000_0200 | 0x0800_0000)
            .spawn()
            .map_err(|error| error.to_string())?;
        Ok(
            json!({"Status": "update-installer-started", "Version": request.version, "InstallerProcessId": process.id()}),
        )
    }
    #[cfg(not(windows))]
    {
        let _ = immutable_installer;
        Err("Application installation requires Windows.".into())
    }
}

fn apply_portable_after_exit(handoff: &Path, value: Value) -> crate::Result<Value> {
    let queued: PortableHandoff =
        serde_json::from_value(value).map_err(|error| error.to_string())?;
    Version::parse(&queued.version)?.newer_than_current()?;
    portable_installation()?;
    let directory = staged(&queued.version)?;
    let stage_lock = crate::startup_cache::lock_file_waiting(
        &directory.join("update.lock"),
        Duration::from_secs(5),
    )?;
    let candidate = published_portable_release(&queued.version, &directory)?;
    let published = verified_portable_release(&candidate, &directory)?;
    queued.verify(&published)?;
    let immutable = verify_stage(&directory, &queued.version, &published)?;
    let target = std::env::current_exe().map_err(|error| error.to_string())?;
    let previous_sha256 = crate::startup_cache::digest_file(&target)?;
    let arguments = std::env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string()
                .map_err(|_| "Portable restart arguments must be Unicode.".to_owned())
        })
        .collect::<crate::Result<Vec<_>>>()?;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        use std::process::{Command, Stdio};
        let mut request = json!({"operation": "replace-portable", "target": target,
            "previousSha256": previous_sha256, "version": queued.version, "arguments": arguments,
            "releaseIdentity": queued.release_identity, "restart": queued.restart});
        if let Ok(creation) = bonsai_windows_process::current_process_creation_time() {
            request["launcherPid"] = std::process::id().into();
            request["launcherCreationTimeFileTime"] = creation.into();
        }
        // Owned UI, model and speech jobs have stopped. Only this fixed helper
        // outlives the launcher, briefly, to replace its locked executable.
        fs::remove_file(handoff).map_err(|error| error.to_string())?;
        // The verified image stays immutable through process creation. Let the
        // helper acquire staging coordination during its independent validation.
        drop(stage_lock);
        let child = Command::new(immutable.path())
            .arg("app-update")
            .arg("--json")
            .arg(request.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|error| error.to_string())?;
        Ok(
            json!({"Status": "portable-update-started", "Version": queued.version, "HelperProcessId": child.id()}),
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            immutable,
            target,
            previous_sha256,
            arguments,
            handoff,
            stage_lock,
        );
        Err("Portable replacement requires Windows.".into())
    }
}

#[cfg(all(test, windows))]
mod tests;
