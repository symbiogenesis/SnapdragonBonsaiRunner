//! One fresh supervised arm; only the fixed held-out requests can be captured.

use bonsai_artifacts::tts_edit_capture::{
    ADAPTER_BYTES, ADAPTER_SCALE, ADAPTER_SHA256, Arm, MIN_REFERENCE_SAMPLES, MODEL_LOCK, REQUESTS,
    SAMPLE_RATE, invalid, sha256, validate_arm,
};
use bonsai_speech_service::replay_harness::{
    Artifact, arguments, bounded_bytes, verify_artifact, verify_candidate_image,
};
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{self, Write as _},
    path::Path,
};

use crate::{
    Synthesizer,
    observation::{Observation, Phase},
};

fn deadline(arm: &Arm) -> io::Result<()> {
    let (tick, frequency) = bonsai_windows_process::monotonic_ticks()?;
    if frequency != arm.clock_frequency
        || tick < arm.owner_started_tick
        || tick >= arm.work_deadline_tick
        || arm
            .clock_frequency
            .checked_mul(870)
            .is_none_or(|maximum| arm.work_deadline_tick - arm.owner_started_tick > maximum)
    {
        return Err(io::ErrorKind::Interrupted.into());
    }
    Ok(())
}

fn model_artifact(lock: &Value, key: &str, path: &Path) -> io::Result<Artifact> {
    Ok(Artifact {
        path: path.to_owned(),
        bytes: lock["files"][key]["bytes"].as_u64().ok_or_else(invalid)?,
        sha256: lock["files"][key]["sha256"]
            .as_str()
            .ok_or_else(invalid)?
            .into(),
    })
}

fn reference_bytes(samples: &[f32]) -> io::Result<Vec<u8>> {
    if !(MIN_REFERENCE_SAMPLES..=720_000).contains(&samples.len())
        || samples.iter().any(|x| !x.is_finite())
    {
        return Err(invalid());
    }
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_bits().to_le_bytes());
    }
    Ok(bytes)
}

fn wave(samples: &[f32]) -> io::Result<Vec<u8>> {
    let header = bonsai_audio::mono_pcm16_header_checked(samples, SAMPLE_RATE, 2_880_000)
        .map_err(io::Error::other)?;
    let mut bytes = vec![0; header.len() + samples.len() * 2];
    bytes[..header.len()].copy_from_slice(&header);
    bonsai_audio::encode_pcm16le_into(samples, &mut bytes[header.len()..])
        .map_err(io::Error::other)?;
    Ok(bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn capture_case(synthesizer: &mut Synthesizer, arm: &Arm, index: usize) -> io::Result<Value> {
    let (text, voice) = REQUESTS.get(index).ok_or_else(invalid)?;
    let mut design = None;
    let mut complete = None;
    let mut samples = Vec::new();
    synthesizer.synthesize_stream_observed_cancellable(
        text,
        voice,
        &mut |chunk| {
            if samples.len().saturating_add(chunk.len()) > 2_880_000 {
                return Err(invalid());
            }
            samples.try_reserve(chunk.len()).map_err(io::Error::other)?;
            samples.extend_from_slice(chunk);
            Ok(())
        },
        &mut || deadline(arm),
        &mut |event| {
            match event {
                Observation::Pcm {
                    phase: Phase::Design,
                    samples,
                } => {
                    if design.is_some() {
                        return Err(invalid());
                    }
                    design = Some(reference_bytes(samples)?);
                }
                Observation::Complete {
                    samples,
                    sample_rate,
                } => {
                    if complete.replace((samples, sample_rate)).is_some() {
                        return Err(invalid());
                    }
                }
                _ => {}
            }
            Ok(())
        },
    )?;
    let reference = design.ok_or_else(invalid)?;
    if complete != Some((samples.len(), SAMPLE_RATE)) {
        return Err(invalid());
    }
    deadline(arm)?;
    let wav = wave(&samples)?;
    let reference_name = format!("pair-{index}-design.f32le");
    let wav_name = format!("pair-{index}.wav");
    let receipt = json!({
        "pairIndex": index,
        "requestSha256": sha256(arm.bodies[index].as_bytes())?,
        "designReferenceSha256": sha256(&reference)?,
        "designReferenceSamples": reference.len() / 4,
        "designReferenceFile": reference_name,
        "wavSha256": sha256(&wav)?,
        "wavFile": wav_name,
        "sampleCount": samples.len(),
        "sampleRate": SAMPLE_RATE,
    });
    write_new(&arm.output_directory.join(reference_name), &reference)?;
    deadline(arm)?;
    write_new(&arm.output_directory.join(wav_name), &wav)?;
    deadline(arm)?;
    Ok(receipt)
}

fn execute(arm: &Arm, report: &mut Value) -> io::Result<()> {
    bonsai_speech_service::launch::require_native_host()?;
    validate_arm(arm)?;
    deadline(arm)?;
    bonsai_artifacts::validate_external_path(&arm.output_directory).map_err(io::Error::other)?;
    if !arm.output_directory.is_dir() || fs::read_dir(&arm.output_directory)?.next().is_some() {
        return Err(invalid());
    }
    report["modelSetSha256"] = json!(arm.model_set_sha256);
    report["settingsSha256"] = json!(arm.settings_sha256);
    report["executableSha256"] = json!(arm.executable_sha256);
    report["planSha256"] = json!(arm.plan_sha256);
    report["assessmentSha256"] = json!(arm.assessment_sha256);
    report["arm"] = json!(if arm.adapter.is_some() {
        "edited"
    } else {
        "original"
    });
    report["adapterSha256"] = json!(arm.adapter.as_ref().map(|_| ADAPTER_SHA256));
    report["adapterScale"] = json!(arm.adapter.as_ref().map(|_| ADAPTER_SCALE));
    let expired = || deadline(arm).is_err();
    let image = verify_candidate_image(&arm.executable_sha256, &expired, report)?;
    report["phase"] = json!("verify-pinned-models");
    let lock: Value = serde_json::from_slice(MODEL_LOCK).map_err(io::Error::other)?;
    let model_guards = [
        model_artifact(&lock, "talker", &arm.models.design)?,
        model_artifact(&lock, "voice_talker", &arm.models.base)?,
        model_artifact(&lock, "codec", &arm.models.codec)?,
    ]
    .iter()
    .map(|artifact| verify_artifact(artifact, &expired))
    .collect::<io::Result<Vec<_>>>()?;
    let adapter_guard = arm
        .adapter
        .as_ref()
        .map(|path| {
            verify_artifact(
                &Artifact {
                    path: path.clone(),
                    bytes: ADAPTER_BYTES,
                    sha256: ADAPTER_SHA256.into(),
                },
                &expired,
            )
        })
        .transpose()?;
    deadline(arm)?;
    report["phase"] = json!("load-rust-models");
    let mut synthesizer = Synthesizer::load_with_threads(
        &arm.models.design,
        &arm.models.codec,
        &arm.models.base,
        Some(arm.workers),
    )?;
    if synthesizer.sample_rate() != SAMPLE_RATE {
        return Err(invalid());
    }
    if let Some(guard) = &adapter_guard {
        let mut adapter = crate::load_talker_lora_from_file(guard.path(), Some(ADAPTER_SHA256))?;
        adapter.apply_scale(ADAPTER_SCALE)?;
        synthesizer.set_lora(Some(adapter))?;
    }
    let mut cases = Vec::with_capacity(REQUESTS.len());
    report["phase"] = json!("capture");
    for index in 0..REQUESTS.len() {
        deadline(arm)?;
        cases.push(capture_case(&mut synthesizer, arm, index)?);
        report["cases"] = json!(cases);
    }
    drop(synthesizer);
    drop((adapter_guard, model_guards, image));
    deadline(arm)?;
    report["phase"] = json!("completed");
    Ok(())
}

/// Execute one source-pinned capture arm from an authenticated request.
///
/// # Errors
/// Returns an I/O error if the final report cannot be written.
pub fn run(args: impl IntoIterator<Item = OsString>) -> io::Result<bool> {
    let mut report = json!({
        "schemaVersion": 1, "provider": "bonsai-tts-replay-edit-capture",
        "phase": "request-intake", "cases": [], "productionQualified": false,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_capture_retains_exact_reference_bits_and_canonical_wav() -> io::Result<()> {
        let mut samples = vec![0.5; MIN_REFERENCE_SAMPLES];
        samples[..2].copy_from_slice(&[0.0, -0.0]);
        let reference = reference_bytes(&samples)?;
        assert_eq!(&reference[0..4], &0.0_f32.to_bits().to_le_bytes());
        assert_eq!(&reference[4..8], &(-0.0_f32).to_bits().to_le_bytes());
        samples[0] = f32::NAN;
        assert!(reference_bytes(&samples).is_err());
        let wav = wave(&[0.0, -0.5, 1.0])?;
        let pcm = bonsai_audio::mono_pcm16_data(&wav, SAMPLE_RATE, 3).ok_or_else(invalid)?;
        assert_eq!(pcm, &[0, 0, 0, 192, 255, 127]);
        assert!(wave(&[]).is_err());
        Ok(())
    }
}
