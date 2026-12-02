//! Windows update process creation and system installer discovery.

use std::{
    fs::{self, File, OpenOptions},
    os::windows::{fs::OpenOptionsExt as _, process::CommandExt as _},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use bonsai_artifacts::{VerifiedFile, validate_external_path};
use serde_json::{Value, json};

use super::Handoff;

pub(super) fn open_prunable_directory(path: &Path) -> crate::Result<File> {
    validate_external_path(path).map_err(|error| error.to_string())?;
    // Running bundles hold ancestor handles that deny delete sharing. Request
    // DELETE before touching any child so pruning leaves those caches intact.
    let directory = OpenOptions::new()
        .access_mode(0x0001_0080) // DELETE | FILE_READ_ATTRIBUTES
        .share_mode(3) // FILE_SHARE_READ | FILE_SHARE_WRITE
        .custom_flags(0x0220_0000) // BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        .open(path)
        .map_err(|error| error.to_string())?;
    let metadata = directory.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_dir() || bonsai_artifacts::is_redirect(&metadata) {
        return Err("Update cache pruning requires an ordinary directory.".into());
    }
    Ok(directory)
}

fn system_installer() -> crate::Result<PathBuf> {
    let root = PathBuf::from(std::env::var_os("SystemRoot").ok_or("Missing Windows directory.")?);
    validate_external_path(&root).map_err(|error| error.to_string())?;
    let path = root.join("System32").join("msiexec.exe");
    if !path.is_file() {
        return Err(format!(
            "Required Windows tool is unavailable: {}",
            path.display()
        ));
    }
    Ok(path)
}

pub(super) fn launch_installer(
    handoff: &Path,
    request: &Handoff,
    installer_image: &VerifiedFile,
) -> crate::Result<Value> {
    let installer = system_installer()?;
    let install_folder = format!("INSTALLFOLDER={}", request.installation_directory.display());
    // Consume authorization before process creation. A failed spawn requires
    // a new confirmation; cleanup failure must never follow a live installer.
    fs::remove_file(handoff).map_err(|error| error.to_string())?;
    let process = Command::new(installer)
        .arg("/i")
        .arg(installer_image.path())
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

pub(super) fn launch_portable(
    handoff: &Path,
    version: &str,
    image: &VerifiedFile,
    stage_lock: File,
    mut request: Value,
) -> crate::Result<Value> {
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
    let child = Command::new(image.path())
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
        json!({"Status": "portable-update-started", "Version": version, "HelperProcessId": child.id()}),
    )
}
