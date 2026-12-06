//! Prepare the frozen LibriSpeech test-clean pair for the three-arm ASR edit.

use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use bonsai_artifacts::{VerifiedFile, asr_edit_capture, tts_edit_capture::sha256};
use serde_json::{Value, json};

const SOURCE_TRANSCRIPT_SHA256: &str =
    "d7ba20149421e15b33b7a8029c05a3f130f1a8a804461fecace7dbddc0d5ecd8";
// The LibriSpeech lexical labels have no case or punctuation. Keep the
// published book sentences frozen for the scorer's literal whitespace WER.
const CLIPS: [(&str, usize, &str, &str); 2] = [
    (
        "1089-134686-0001",
        106_000,
        "6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f",
        "After early nightfall the yellow lamps would light up, here and there, the squalid quarter of the brothels.",
    ),
    (
        "1221-135766-0002",
        77_200,
        "65b222837919ccbb924a4e1077413ea7cc6af3e68b663b012a9539d5c05850f0",
        "Yet these thoughts affected Hester Prynne less with hope than apprehension.",
    ),
];

fn pinned_input(path: &Path, size: usize, digest: &str) -> io::Result<Vec<u8>> {
    let guard = VerifiedFile::verify(path, u64::try_from(size).map_err(io::Error::other)?, digest)
        .map_err(io::Error::other)?;
    fs::read(guard.path())
}

fn publish(stage: &Path, leaf: &str, bytes: &[u8], destination: &Path) -> io::Result<Value> {
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(stage.join(leaf))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(json!({"path":destination.join(leaf),"sha256":sha256(bytes)?}))
}

fn prepare(source: &Path, destination: &Path, workers: usize) -> io::Result<Value> {
    let settings_sha = asr_edit_capture::settings_sha256(workers)?;
    if !source.is_absolute() || !destination.is_absolute() || destination.try_exists()? {
        return Err(io::Error::other(
            "Supply an absolute source directory and a fresh absolute output directory.",
        ));
    }
    bonsai_artifacts::validate_external_path(destination).map_err(io::Error::other)?;
    let labels = String::from_utf8(pinned_input(
        &source.join("trans.txt"),
        481,
        SOURCE_TRANSCRIPT_SHA256,
    )?)
    .map_err(io::Error::other)?;
    let stage = destination.with_file_name(format!(".asr-edit-pair-stage-{}", std::process::id()));
    bonsai_artifacts::validate_external_path(&stage).map_err(io::Error::other)?;
    fs::create_dir(&stage)?;
    let build = || -> io::Result<Value> {
        let mut reference = Vec::new();
        let mut workload = Vec::new();
        for (id, count, wave_sha, sentence) in CLIPS {
            let words: String = sentence
                .chars()
                .filter(|c| !c.is_ascii_punctuation())
                .map(|c| c.to_ascii_uppercase())
                .collect();
            if !labels
                .lines()
                .any(|line| line.split_once(' ') == Some((id, words.as_str())))
            {
                return Err(io::Error::other(
                    "The independent sentence differs from its frozen clip label.",
                ));
            }
            let wave = pinned_input(&source.join(format!("{id}.wav")), 44 + 2 * count, wave_sha)?;
            let payload = bonsai_audio::mono_pcm16_data_checked(&wave, 16_000, 480_000)
                .map_err(io::Error::other)?;
            let mut samples = Vec::new();
            let decoded = bonsai_audio::decode_pcm16le_into(payload, &mut samples)
                .map_err(io::Error::other)?;
            if decoded.len() != count {
                return Err(io::Error::other("LibriSpeech sample count differs."));
            }
            let bytes: Vec<_> = decoded
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            let pcm = publish(&stage, &format!("{id}.f32le"), &bytes, destination)?;
            reference.push(json!({"pcmSha256":pcm["sha256"],"text":sentence}));
            workload.push(json!({"pcm":pcm,"sampleCount":count}));
        }
        let reference =
            serde_json::to_vec(&json!({"schemaVersion":1,"role":"reference","clips":reference}))?;
        let reference_pin = publish(&stage, "reference.json", &reference, destination)?;
        let workload = serde_json::to_vec(
            &json!({"schemaVersion":1,"referenceSha256":reference_pin["sha256"],
            "settingsSha256":settings_sha,"clips":workload}),
        )?;
        let workload_pin = publish(&stage, "workload.json", &workload, destination)?;
        fs::rename(&stage, destination)?;
        Ok(json!({"reference":reference_pin,"workload":workload_pin,"workers":workers}))
    };
    let result = build();
    if result.is_err() {
        fs::remove_dir_all(stage)?;
    }
    result
}

fn main() -> io::Result<()> {
    let [source, destination, workers]: [_; 3] = std::env::args_os()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| {
            io::Error::other(
                "Usage: prepare_asr_edit_pair SOURCE_DIRECTORY NEW_OUTPUT_DIRECTORY WORKERS",
            )
        })?;
    let workers = workers
        .to_str()
        .ok_or_else(|| io::Error::other("Invalid worker count."))?
        .parse::<usize>()
        .map_err(io::Error::other)?;
    let pins = prepare(&PathBuf::from(source), &PathBuf::from(destination), workers)?;
    writeln!(io::stdout().lock(), "{pins}")
}
