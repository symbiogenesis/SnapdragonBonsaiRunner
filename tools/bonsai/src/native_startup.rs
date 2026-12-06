//! Model provisioning and source builds for the Rust speech services.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Sibling startup modules share an explicit crate-local implementation API."
)]

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use bonsai_artifacts::validate_external_path;
use serde_json::{Value, json};

const TARGET: &str = "aarch64-pc-windows-msvc";
#[cfg_attr(
    not(any(windows, test)),
    expect(
        dead_code,
        reason = "Startup nonces are consumed by Windows execution and tests."
    )
)]
static NEXT_NONCE: AtomicU64 = AtomicU64::new(0);

#[cfg_attr(
    not(any(windows, test)),
    expect(
        dead_code,
        reason = "Startup nonces are consumed by Windows execution and tests."
    )
)]
pub(crate) fn nonce() -> crate::Result<String> {
    Ok(format!(
        "{}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos(),
        NEXT_NONCE.fetch_add(1, Ordering::Relaxed)
    ))
}

fn text<'a>(value: &'a Value, key: &str) -> crate::Result<&'a str> {
    value[key]
        .as_str()
        .ok_or_else(|| format!("Missing native startup field: {key}"))
}

fn external(path: &Path) -> crate::Result<()> {
    validate_external_path(path).map_err(|error| error.to_string())
}

fn require_host() -> crate::Result<()> {
    if !cfg!(all(windows, target_arch = "aarch64")) {
        return Err("Speech builds require native ARM64 Windows.".into());
    }
    Ok(())
}

fn packages(model: &str) -> crate::Result<Vec<String>> {
    match model.to_ascii_lowercase().as_str() {
        "all" => Ok(vec!["bonsai-speech-asr".into(), "bonsai-speech-tts".into()]),
        "qwenasr" | "canary" => Ok(vec!["bonsai-speech-asr".into()]),
        "qwentts" => Ok(vec!["bonsai-speech-tts".into()]),
        _ => Err("Unsupported speech build selection.".into()),
    }
}

/// Builds the selected Rust companions for the portable ARM64 target.
pub(crate) fn build_speech_services(
    repo: &Path,
    data: &Path,
    working: &Path,
    model: &str,
    force: bool,
) -> crate::Result<Value> {
    build_for_package(repo, data, working, model, force, None)
}

pub(crate) fn build_for_package(
    repo: &Path,
    data: &Path,
    working: &Path,
    model: &str,
    force: bool,
    target_directory: Option<&Path>,
) -> crate::Result<Value> {
    build_configured(
        repo,
        data,
        working,
        model,
        force,
        target_directory,
        &BTreeMap::new(),
    )
}

/// Hosted candidates bind their selected Rust compiler and linker to the receipt.
pub(crate) fn build_with_environment(
    repo: &Path,
    data: &Path,
    working: &Path,
    build_environment: &BTreeMap<String, String>,
) -> crate::Result<Value> {
    build_configured(repo, data, working, "All", false, None, build_environment)
}

fn build_configured(
    repo: &Path,
    data: &Path,
    working: &Path,
    model: &str,
    force: bool,
    target_directory: Option<&Path>,
    build_environment: &BTreeMap<String, String>,
) -> crate::Result<Value> {
    require_host()?;
    external(data)?;
    external(working)?;
    let channel = crate::source_build::channel(repo)?;
    let target_directory = target_directory
        .unwrap_or(&data.join("build"))
        .join("rust-speech")
        .join(crate::source_build::cache_key(repo, &channel));
    let mut identity = format!(
        "rust-speech-v1\n{}",
        crate::startup_cache::digest_file(
            &std::env::current_exe().map_err(|error| error.to_string())?
        )?
    );
    if !build_environment.is_empty() {
        write!(identity, "\n{build_environment:?}").map_err(|error| error.to_string())?;
    }
    let spec = crate::source_build::BuildSpec {
        repository_root: repo.to_path_buf(),
        working_directory: working.to_path_buf(),
        target_directory,
        packages: packages(model)?,
        channel,
        target: Some(TARGET.into()),
        identity,
        force,
    };
    let outputs = crate::source_build::cached_build_with_timeout(
        &spec,
        || Ok(build_environment.clone()),
        Duration::from_secs(if build_environment.is_empty() {
            3600
        } else {
            1200
        }),
    )?;
    Ok(json!({"AsrPath": outputs.get("bonsai-speech-asr"),
        "TtsPath": outputs.get("bonsai-speech-tts")}))
}

/// Provisions selected speech models, deferring cached hashes only for launch use.
pub(crate) fn prepare_speech_models(
    data: &Path,
    model: &str,
    quantization: &str,
    verify_only: bool,
    defer: bool,
    working: &Path,
) -> crate::Result<Value> {
    if verify_only && defer {
        return Err("VerifyOnly cannot be combined with DeferCachedVerification.".into());
    }
    external(data)?;
    external(working)?;
    let quantization = quantization.to_ascii_uppercase();
    let result = crate::speech::run(
        json!({"dataDirectory": data, "model": model, "ttsQuantization": quantization}),
    )?;
    provision_models(result, verify_only, defer, working)
}

fn provision_models(
    result: Value,
    verify_only: bool,
    defer: bool,
    working: &Path,
) -> crate::Result<Value> {
    provision_models_with(result, |plan| {
        provision_file(plan, verify_only, defer, working)
    })
}

/// Application launches prefer the derived decoder. Qualification and the
/// standalone provisioning commands continue to select their own source pins.
pub(crate) fn prepare_chat_speech_models(
    data: &Path,
    model: &str,
    quantization: &str,
    no_asr_weight_edit: bool,
    working: &Path,
) -> crate::Result<Value> {
    if no_asr_weight_edit || model.eq_ignore_ascii_case("QwenTts") {
        return prepare_speech_models(data, model, quantization, false, false, working);
    }
    external(data)?;
    external(working)?;
    let result = crate::speech::run(json!({"dataDirectory": data, "model": model,
        "ttsQuantization": quantization.to_ascii_uppercase()}))?;
    let reference_path = result["CanaryModelPath"].clone();
    let reference_total = result["TotalBytes"].clone();
    let (result, mixed_path) = select_mixed_asr(result)?;
    let rollback = AtomicBool::new(false);
    let mut prepared = provision_models_with(result, |plan| {
        if plan["Kind"] == "Canary" {
            let edited = crate::asr_base::provision(plan, &mixed_path, working)?;
            rollback.store(!edited, Ordering::Release);
            Ok(())
        } else {
            provision_file(plan, false, false, working)
        }
    })?;
    if rollback.into_inner() {
        prepared["CanaryModelPath"] = reference_path;
        prepared["TotalBytes"] = reference_total;
        prepared["AsrWeightEditFallback"] = json!(true);
    }
    Ok(prepared)
}

fn select_mixed_asr(mut plan: Value) -> crate::Result<(Value, std::path::PathBuf)> {
    let reference = Path::new(text(&plan, "CanaryModelPath")?);
    let lock: Value = serde_json::from_str(bonsai_artifacts::asr_edit_capture::MIXED_MODEL_LOCK)
        .map_err(|error| error.to_string())?;
    let path = reference.with_file_name(text(&lock, "filename")?);
    external(&path)?;
    plan["CanaryModelPath"] = json!(path);
    // Report the selected service payload size. Download size depends on
    // which upstream and derived files the installation already holds.
    let reference_bytes = plan["Plans"]
        .as_array()
        .and_then(|plans| plans.iter().find(|entry| entry["Kind"] == "Canary"))
        .and_then(|entry| entry["Bytes"].as_u64())
        .ok_or("Missing ASR reference bytes.")?;
    let mixed_bytes = lock["bytes"]
        .as_u64()
        .ok_or("Missing mixed ASR decoder bytes.")?;
    plan["TotalBytes"] = json!(
        plan["TotalBytes"]
            .as_u64()
            .and_then(|total| total.checked_sub(reference_bytes))
            .and_then(|total| total.checked_add(mixed_bytes))
            .ok_or("Invalid speech model byte total.")?
    );
    Ok((plan, path))
}

fn provision_file(
    plan: &Value,
    verify_only: bool,
    defer: bool,
    working: &Path,
) -> crate::Result<()> {
    let path = Path::new(text(plan, "Path")?);
    let bytes = plan["Bytes"]
        .as_u64()
        .ok_or("Missing speech model length.")?;
    if verify_only {
        crate::startup_download::verify(path, bytes, text(plan, "Sha256")?)
    } else if defer && crate::startup_download::verify_length(path, bytes).is_ok() {
        Ok(())
    } else {
        crate::startup_download::receive_repair_observed(
            text(plan, "Uri")?,
            path,
            bytes,
            text(plan, "Sha256")?,
            working,
            &mut |_| Ok(()),
        )
    }
}

struct ModelPreparation {
    next: AtomicUsize,
    cancelled: Arc<AtomicBool>,
    failure: Mutex<Option<String>>,
}

impl ModelPreparation {
    fn fail(&self, error: String) {
        if let Ok(mut failure) = self.failure.lock()
            && failure.is_none()
        {
            *failure = Some(error);
        }
        self.cancelled.store(true, Ordering::Release);
    }
}

struct PreparationWorker<'a> {
    group: &'a ModelPreparation,
    finished: bool,
}

impl Drop for PreparationWorker<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.group
                .fail("Speech artifact preparation worker panicked.".into());
        }
    }
}

fn provision_models_with(
    mut result: Value,
    provision: impl Fn(&Value) -> crate::Result<()> + Sync,
) -> crate::Result<Value> {
    let plans = result["Plans"]
        .as_array()
        .ok_or("Missing speech model plan.")?;
    let mut outputs = BTreeSet::new();
    for plan in plans {
        let path = Path::new(text(plan, "Path")?);
        external(path)?;
        let name = path
            .file_name()
            .ok_or("Speech artifact has no filename.")?
            .to_string_lossy();
        // Also reject an output colliding with another artifact's partial/lock.
        // Windows accepts either separator and ordinarily folds filename case.
        for output in [
            path.to_path_buf(),
            path.with_file_name(format!("{name}.partial")),
            path.with_file_name(format!("{name}.download.lock")),
        ] {
            if !outputs.insert(output.to_string_lossy().replace('\\', "/").to_uppercase()) {
                return Err("Speech artifact output paths overlap.".into());
            }
        }
    }
    let group = ModelPreparation {
        next: AtomicUsize::new(0),
        cancelled: Arc::new(AtomicBool::new(false)),
        failure: Mutex::new(None),
    };
    thread::scope(|scope| {
        let mut workers = Vec::with_capacity(plans.len().min(2));
        for index in 0..plans.len().min(2) {
            let group = &group;
            let provision = &provision;
            let worker = thread::Builder::new()
                .name(format!("speech-artifacts-{index}"))
                .spawn_scoped(scope, move || {
                    let mut guard = PreparationWorker {
                        group,
                        finished: false,
                    };
                    crate::startup_cancel::with_peer_cancellation(&group.cancelled, || {
                        while !group.cancelled.load(Ordering::Acquire) {
                            let Some(plan) = plans.get(group.next.fetch_add(1, Ordering::Relaxed))
                            else {
                                break;
                            };
                            if let Err(error) =
                                crate::startup_cancel::checkpoint().and_then(|()| provision(plan))
                            {
                                group.fail(error);
                                break;
                            }
                        }
                    });
                    guard.finished = true;
                });
            match worker {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    group.fail(format!(
                        "Cannot start speech artifact preparation worker: {error}"
                    ));
                    break;
                }
            }
        }
        for worker in workers {
            if worker.join().is_err() {
                group.fail("Speech artifact preparation worker panicked.".into());
            }
        }
    });
    if let Some(error) = group
        .failure
        .into_inner()
        .map_err(|_| "Speech artifact preparation result was poisoned.")?
    {
        return Err(error);
    }
    result
        .as_object_mut()
        .ok_or("Missing speech model result.")?
        .remove("Plans");
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::PathBuf};

    #[test]
    fn mixed_asr_selects_one_pinned_decoder_and_preserves_synthesis() -> crate::Result<()> {
        let root = std::env::temp_dir().join("bonsai-frozen-speech-plan");
        let reference = crate::speech::run(json!({"dataDirectory": root, "model": "All"}))?;
        let (mixed, path) = select_mixed_asr(reference.clone())?;
        assert_eq!(
            path,
            Path::new(text(&reference, "CanaryModelPath")?)
                .with_file_name("asr-decoder-mixed-q0-r1.gguf")
        );
        assert_eq!(mixed["CanaryModelPath"], json!(path));
        assert_eq!(mixed["TotalBytes"], 5_877_180_256_u64);
        assert_eq!(mixed["Plans"], reference["Plans"]);
        assert_eq!(mixed["TtsVoiceModelPath"], reference["TtsVoiceModelPath"]);
        Ok(())
    }

    fn parallel_plan() -> crate::Result<Value> {
        let root = std::env::temp_dir().join(format!("Bonsai-ParallelSpeech-{}", nonce()?));
        Ok(json!({"Retained": true, "Plans": (0..4).map(|index|
            json!({"Path": root.join(format!("artifact-{index}.gguf")), "Index": index})
        ).collect::<Vec<_>>()}))
    }

    fn meet_peer(gate: &(Mutex<usize>, std::sync::Condvar)) -> crate::Result<()> {
        let mut arrivals = gate.0.lock().map_err(|error| error.to_string())?;
        *arrivals += 1;
        gate.1.notify_all();
        let timeout;
        (arrivals, timeout) = gate
            .1
            .wait_timeout_while(arrivals, Duration::from_secs(2), |arrivals| *arrivals < 2)
            .map_err(|error| error.to_string())?;
        drop(arrivals);
        if timeout.timed_out() {
            return Err("Independent speech artifact preparation did not overlap.".into());
        }
        Ok(())
    }

    #[test]
    fn speech_artifact_preparation_overlaps_with_exactly_two_workers() -> crate::Result<()> {
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let hits: [_; 4] = std::array::from_fn(|_| AtomicUsize::new(0));
        let gate = (Mutex::new(0), std::sync::Condvar::new());
        let result = provision_models_with(parallel_plan()?, |plan| {
            let index = usize::try_from(plan["Index"].as_u64().ok_or("Missing artifact index.")?)
                .map_err(|error| error.to_string())?;
            hits[index].fetch_add(1, Ordering::Relaxed);
            peak.fetch_max(active.fetch_add(1, Ordering::AcqRel) + 1, Ordering::Relaxed);
            let met = meet_peer(&gate);
            active.fetch_sub(1, Ordering::Release);
            met
        })?;
        assert_eq!(peak.load(Ordering::Relaxed), 2);
        assert!(hits.iter().all(|hits| hits.load(Ordering::Relaxed) == 1));
        assert!(result.get("Plans").is_none());
        assert_eq!(result["Retained"], true);
        Ok(())
    }

    #[test]
    fn speech_artifact_failure_and_panic_cancel_peer_before_joining() -> crate::Result<()> {
        for panic in [false, true] {
            let plan = parallel_plan()?;
            let gate = (Mutex::new(0), std::sync::Condvar::new());
            let peer_cancelled = AtomicBool::new(false);
            let calls = AtomicUsize::new(0);
            let result = provision_models_with(plan, |plan| {
                calls.fetch_add(1, Ordering::Relaxed);
                meet_peer(&gate)?;
                if plan["Index"] == 0 {
                    if panic {
                        std::panic::resume_unwind(Box::new("Synthetic speech artifact panic."));
                    }
                    return Err("Synthetic speech artifact failure.".into());
                }
                let started = std::time::Instant::now();
                while started.elapsed() < Duration::from_secs(2) {
                    if let Err(error) = crate::startup_cancel::checkpoint() {
                        peer_cancelled.store(true, Ordering::Release);
                        return Err(error);
                    }
                    thread::yield_now();
                }
                Err("Peer cancellation was not observed.".into())
            });
            let error = result.err().ok_or("Expected speech artifact failure.")?;
            assert_eq!(
                error,
                if panic {
                    "Speech artifact preparation worker panicked."
                } else {
                    "Synthetic speech artifact failure."
                }
            );
            assert!(peer_cancelled.load(Ordering::Acquire));
            assert_eq!(calls.load(Ordering::Relaxed), 2);
            crate::startup_cancel::checkpoint()?;
        }
        Ok(())
    }

    #[test]
    fn speech_artifact_output_collisions_fail_before_any_work() -> crate::Result<()> {
        let original = parallel_plan()?;
        let path = Path::new(text(&original["Plans"][0], "Path")?);
        for duplicate in [
            path.to_path_buf(),
            PathBuf::from(path.to_string_lossy().to_uppercase()),
            path.with_file_name(format!(
                "{}.partial",
                path.file_name().ok_or("Missing name.")?.to_string_lossy()
            )),
            path.with_file_name(format!(
                "{}.download.lock",
                path.file_name().ok_or("Missing name.")?.to_string_lossy()
            )),
        ] {
            let mut plan = original.clone();
            plan["Plans"][1]["Path"] = json!(duplicate);
            let calls = AtomicUsize::new(0);
            let result = provision_models_with(plan, |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
            assert!(result.is_err_and(|error| error.contains("output paths overlap")));
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }
        Ok(())
    }

    #[test]
    fn native_selection_and_model_modes_reject_unsupported_requests() {
        assert_eq!(packages("All").map(|value| value.len()), Ok(2));
        assert_eq!(packages("Canary").map(|value| value.len()), Ok(1));
        assert_eq!(packages("QwenAsr"), packages("Canary"));
        assert!(packages("other").is_err());
        assert!(
            prepare_speech_models(
                Path::new("relative"),
                "All",
                "Q8_0",
                true,
                true,
                Path::new("relative")
            )
            .is_err()
        );
    }

    #[test]
    fn speech_model_cache_repairs_corruption_and_preserves_explicit_deferred_hashes()
    -> crate::Result<()> {
        use sha2::{Digest as _, Sha256};
        let working = std::env::temp_dir().join(format!("Bonsai-ModelStartupTest-{}", nonce()?));
        external(&working)?;
        fs::create_dir(&working).map_err(|error| error.to_string())?;
        let mut working = crate::fs_guard::TempDirGuard::new(working);
        let path = working.join("model.gguf");
        fs::write(&path, b"wrong").map_err(|error| error.to_string())?;
        let plan = json!({"CanaryModelPath": path, "Plans": [{"Path": path, "Bytes": 5,
            "Sha256": crate::identity::hex(&Sha256::digest(b"right")), "Uri": "https://example.invalid/model"}]});
        assert!(
            provision_models(plan.clone(), false, true, &working)?
                .get("Plans")
                .is_none()
        );
        assert!(provision_models(plan.clone(), true, false, &working).is_err());
        fs::write(path.with_extension("gguf.partial"), b"right")
            .map_err(|error| error.to_string())?;
        provision_models(plan.clone(), false, false, &working)?;
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"right"
        );
        fs::write(&path, b"shorter").map_err(|error| error.to_string())?;
        fs::write(path.with_extension("gguf.partial"), b"right")
            .map_err(|error| error.to_string())?;
        provision_models(plan, false, true, &working)?;
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            b"right"
        );
        working.cleanup().map_err(|error| error.to_string())
    }
}
