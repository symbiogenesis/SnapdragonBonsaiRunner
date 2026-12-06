//! Complete, isolated native ASR recognition arm for frozen recovery comparisons.

use bonsai_artifacts::{
    asr_edit_capture::{
        Arm, Artifact, CORPUS_LIMIT, invalid, pcm, settings, validate_arm, verify_derivation,
    },
    tts_edit_capture::sha256,
};
use bonsai_speech_asr::rust_engine::{ARITHMETIC_IDENTITY, RustRecognizer};
use bonsai_speech_service::replay_harness::{
    self, arguments, bounded_bytes, verify_candidate_image,
};
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs::OpenOptions,
    io::{self, Write as _},
};

fn deadline(arm: &Arm) -> io::Result<()> {
    let (now, frequency) = bonsai_windows_process::monotonic_ticks()?;
    if frequency != arm.clock_frequency
        || now < arm.owner_started_tick
        || now >= arm.work_deadline_tick
    {
        return Err(io::ErrorKind::Interrupted.into());
    }
    Ok(())
}

fn verify(
    pin: &Artifact,
    expired: &impl Fn() -> bool,
) -> io::Result<bonsai_artifacts::VerifiedFile> {
    replay_harness::verify_artifact(
        &replay_harness::Artifact {
            path: pin.path.clone(),
            bytes: pin.bytes,
            sha256: pin.sha256.clone(),
        },
        expired,
    )
}

fn execute(arm: &Arm, report: &mut Value) -> io::Result<()> {
    bonsai_speech_service::launch::require_native_host()?;
    validate_arm(arm)?;
    deadline(arm)?;
    if settings(arm.workers)?["arithmetic"] != ARITHMETIC_IDENTITY {
        return Err(invalid());
    }
    bonsai_artifacts::validate_external_path(&arm.output).map_err(io::Error::other)?;
    if arm.output.exists() {
        return Err(invalid());
    }
    let profile = json!({
        "executableSha256":arm.executable_sha256,
        "settingsSha256":arm.settings_sha256,
        "modelSha256":arm.model.sha256,
        "adapterSha256":arm.adapter.as_ref().map(|pin| &pin.sha256),
        "adapterScale":arm.adapter_scale
    });
    report["arm"] = json!(arm.arm);
    report["planSha256"] = json!(arm.plan_sha256);
    report["workloadSha256"] = json!(arm.workload_sha256);
    report["profile"] = profile.clone();
    let expired = || deadline(arm).is_err();
    let image = verify_candidate_image(&arm.executable_sha256, &expired, report)?;
    report["phase"] = json!("verify-admitted-recovery-files");
    let derivation = verify(&arm.derivation, &expired)?;
    verify_derivation(
        arm,
        &bounded_bytes(derivation.path(), arm.derivation.bytes)?,
    )?;
    let model = verify(&arm.model, &expired)?;
    let adapter_guard = arm
        .adapter
        .as_ref()
        .map(|pin| verify(pin, &expired))
        .transpose()?;
    let guards = arm
        .clips
        .iter()
        .map(|pin| verify(pin, &expired))
        .collect::<io::Result<Vec<_>>>()?;
    report["phase"] = json!("load-native-model");
    let mut recognizer = RustRecognizer::load_with_threads_cancellable(
        model.path(),
        Some(arm.workers),
        &mut || expired(),
    )?;
    if let (Some(guard), Some(pin), Some(scale)) = (&adapter_guard, &arm.adapter, arm.adapter_scale)
    {
        let mut adapter =
            bonsai_speech_asr::load_asr_lora_from_file(guard.path(), Some(&pin.sha256))?;
        adapter.apply_scale(scale)?;
        recognizer.set_lora(Some(adapter))?;
    }
    report["phase"] = json!("recognize-frozen-clips");
    let mut clips = Vec::with_capacity(guards.len());
    for (guard, pin) in guards.iter().zip(&arm.clips) {
        deadline(arm)?;
        let samples = pcm(&bounded_bytes(guard.path(), pin.bytes)?)?;
        let text = recognizer.transcribe_cancellable(&samples, &mut || expired())?;
        deadline(arm)?;
        if text.contains('\0') || text.len() > 32 * 1024 || text.split_whitespace().count() > 1024 {
            return Err(invalid());
        }
        clips.push(json!({"pcmSha256":pin.sha256,"text":text}));
    }
    drop(recognizer);
    deadline(arm)?;
    let corpus = serde_json::to_vec(&json!({
        "schemaVersion":2,"role":"recognition","profile":profile,"clips":clips
    }))
    .map_err(io::Error::other)?;
    if corpus.len() > CORPUS_LIMIT {
        return Err(invalid());
    }
    // Output is unpublished until the parent verifies the complete corpus,
    // receipt, resource observations and Job teardown.
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&arm.output)?;
    output.write_all(&corpus)?;
    output.sync_all()?;
    drop(output);
    report["recognitionSha256"] = json!(sha256(&corpus)?);
    report["pcmSha256s"] = json!(
        arm.clips
            .iter()
            .map(|clip| &clip.sha256)
            .collect::<Vec<_>>()
    );
    drop((guards, adapter_guard, model, derivation, image));
    deadline(arm)?;
    report["phase"] = json!("completed");
    Ok(())
}

pub(super) fn run(args: impl IntoIterator<Item = OsString>) -> io::Result<bool> {
    let mut report = json!({
        "schemaVersion":1,"provider":"bonsai-asr-replay-edit-capture",
        "phase":"request-intake","productionQualified":false
    });
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> io::Result<()> {
        let (path, pin) = arguments(args)?;
        let bytes = bounded_bytes(&path, 64 * 1024)?;
        if sha256(&bytes)? != pin {
            return Err(invalid());
        }
        report["armRequestSha256"] = json!(pin);
        let value = bonsai_artifacts::strict_json::decode(&bytes).map_err(io::Error::other)?;
        let arm: Arm = serde_json::from_value(value).map_err(io::Error::other)?;
        execute(&arm, &mut report)
    }));
    let passed = matches!(result, Ok(Ok(())));
    report["status"] = json!(if passed {
        "completed"
    } else {
        "failed-or-incomplete"
    });
    report["failureKind"] = match result {
        Ok(Ok(())) => Value::Null,
        Ok(Err(error)) => json!(format!("{:?}", error.kind())),
        Err(_) => json!("unwind"),
    };
    serde_json::to_writer(io::stdout().lock(), &report)?;
    writeln!(io::stdout().lock())?;
    Ok(passed)
}
