//! Holds a reviewed Windows ARM64 linker candidate for the duration of a build.

use std::{
    env,
    ffi::OsString,
    fs,
    io::Seek as _,
    path::{Path, PathBuf},
};

use bonsai_artifacts::{ArtifactError, VerifiedFile, validate_external_path};

const PATH_VARIABLE: &str = "BONSAI_TRIAL_BALD_PE_PATH";
const DIGEST_VARIABLE: &str = "BONSAI_TRIAL_BALD_PE_SHA256";
const MAX_LINKER_BYTES: u64 = 64 * 1024 * 1024;

pub(crate) struct TrialLinker {
    executable: VerifiedFile,
    sha256: String,
}

impl TrialLinker {
    pub(crate) fn from_environment() -> crate::Result<Option<Self>> {
        let (path, sha256) = match (env::var_os(PATH_VARIABLE), env::var_os(DIGEST_VARIABLE)) {
            (None, None) => return Ok(None),
            (Some(path), Some(sha256)) => (path, sha256),
            _ => {
                return Err(format!(
                    "Set both {PATH_VARIABLE} and {DIGEST_VARIABLE} to select Bald."
                ));
            }
        };
        Self::verify(path, sha256).map(Some)
    }

    pub(crate) fn verify(path: OsString, sha256: OsString) -> crate::Result<Self> {
        if !cfg!(all(windows, target_arch = "aarch64")) {
            return Err("The Bald trial requires a native Windows ARM64 build host.".into());
        }
        let sha256 = sha256
            .into_string()
            .map_err(|_| format!("{DIGEST_VARIABLE} must be a 64-digit SHA-256."))?;
        if sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!("{DIGEST_VARIABLE} must be a 64-digit SHA-256."));
        }
        let sha256 = sha256.to_ascii_lowercase();
        let path = PathBuf::from(path);
        if path
            .to_str()
            .is_none_or(|path| path.chars().any(char::is_control))
            || !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
        {
            return Err(format!(
                "{PATH_VARIABLE} must name a Windows executable with a Unicode path."
            ));
        }
        validate_external_path(&path)
            .map_err(|error| format!("Invalid {PATH_VARIABLE}: {error}"))?;
        let bytes = fs::symlink_metadata(&path)
            .map_err(|error| format!("Cannot inspect {PATH_VARIABLE}: {error}"))?
            .len();
        if bytes == 0 || bytes > MAX_LINKER_BYTES {
            return Err(format!(
                "{PATH_VARIABLE} exceeds the executable size limit or is empty."
            ));
        }
        let executable = VerifiedFile::verify_with(&path, bytes, &sha256, || {
            crate::startup_cancel::checkpoint().map_err(|_| ArtifactError::Cancelled)
        })
        .map_err(|error| {
            format!("Cannot verify {PATH_VARIABLE} against {DIGEST_VARIABLE}: {error}")
        })?;
        let mut file = executable
            .file()
            .ok_or("The verified linker has no file guard.")?
            .try_clone()
            .map_err(|error| error.to_string())?;
        file.rewind().map_err(|error| error.to_string())?;
        crate::startup_cache::assert_arm64_file(&mut file, bytes)
            .map_err(|error| format!("Invalid {PATH_VARIABLE}: {error}"))?;
        Ok(Self { executable, sha256 })
    }

    pub(crate) fn sha256(&self) -> &str {
        &self.sha256
    }

    pub(crate) fn target_directory(&self, base: &Path) -> PathBuf {
        // The full identity is also used in the build receipt; retain space for
        // native archive paths that must fit within Windows MAX_PATH.
        base.join(format!("bald-{}", &self.sha256[..24]))
    }

    pub(crate) fn path(&self) -> &Path {
        self.executable.path()
    }
}
