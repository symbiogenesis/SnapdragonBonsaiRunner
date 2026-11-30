//! Speech model provisioning and Rust companion builds.

use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(tag = "operation", deny_unknown_fields)]
enum Request {
    #[serde(rename = "build", rename_all = "camelCase")]
    Build {
        repository_root: PathBuf,
        data_directory: PathBuf,
        working_directory: PathBuf,
        #[serde(default = "all_models")]
        model: String,
        #[serde(default)]
        force_build: bool,
        // An optional root for the source-bound Rust build cache.
        #[serde(default)]
        target_directory: Option<PathBuf>,
    },
    #[serde(rename = "models", rename_all = "camelCase")]
    Models {
        data_directory: PathBuf,
        working_directory: PathBuf,
        #[serde(default = "all_models")]
        model: String,
        #[serde(default = "default_quantization")]
        tts_quantization: String,
        #[serde(default)]
        verify_only: bool,
        #[serde(default)]
        defer_cached_verification: bool,
    },
}

fn all_models() -> String {
    "All".into()
}
fn default_quantization() -> String {
    "Q8_0".into()
}

/// Builds speech companions or provisions pinned speech model files.
///
/// # Errors
/// Rejects unsupported requests, unsafe paths, invalid model pins, failed downloads
/// and Rust build failures.
pub fn run(request: Value) -> crate::Result<Value> {
    match serde_json::from_value(request).map_err(|_| "Invalid speech build request.")? {
        Request::Build {
            repository_root,
            data_directory,
            working_directory,
            model,
            force_build,
            target_directory,
        } => crate::native_startup::build_for_package(
            &repository_root,
            &data_directory,
            &working_directory,
            &model,
            force_build,
            target_directory.as_deref(),
        ),
        Request::Models {
            data_directory,
            working_directory,
            model,
            tts_quantization,
            verify_only,
            defer_cached_verification,
        } => crate::native_startup::prepare_speech_models(
            &data_directory,
            &model,
            &tts_quantization,
            verify_only,
            defer_cached_verification,
            &working_directory,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::Request;
    use serde_json::json;
    use std::{error::Error, path::PathBuf};

    type TestResult<T = ()> = Result<T, Box<dyn Error>>;

    #[test]
    fn build_cache_options_are_explicit() -> TestResult {
        let mut request = json!({"operation": "build", "repositoryRoot": "source",
            "workingDirectory": "work", "dataDirectory": "data"});
        let parsed: Request = serde_json::from_value(request.clone())?;
        assert!(matches!(
            parsed,
            Request::Build {
                target_directory: None,
                force_build: false,
                ..
            }
        ));
        let target = PathBuf::from("cache with spaces & fixtures");
        request["targetDirectory"] = json!(target);
        let parsed: Request = serde_json::from_value(request.clone())?;
        assert!(matches!(parsed, Request::Build {
            target_directory: Some(path), ..
        } if path == target));
        request["targetDirectory"] = json!(true);
        assert!(serde_json::from_value::<Request>(request).is_err());
        Ok(())
    }

    #[test]
    fn retired_tts_source_staging_is_rejected_before_intake() {
        let request = json!({
            "operation": "stage-source",
            "archivePath": "missing-qwen.zip",
            "destination": "retired-qwen-source",
            "archiveRoot": "qwen",
            "bytes": 1,
            "sha256": "0".repeat(64)
        });
        assert!(serde_json::from_value::<Request>(request.clone()).is_err());
        assert_eq!(
            super::run(request),
            Err("Invalid speech build request.".into())
        );
    }
}
