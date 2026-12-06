//! Shared bounded Qwen3-ASR companion startup and request adapter.

use bonsai_speech_asr::{Recognizer, rust_engine::ARITHMETIC_IDENTITY};
use bonsai_speech_service::{
    Engine, Kind, Output, Request,
    launch::{self, Command, ModelGuards},
};
use std::{
    ffi::OsString,
    io::{self, Write as _},
    path::PathBuf,
    process::ExitCode,
};

struct RustEngine {
    recognizer: Recognizer,
    _models: ModelGuards,
}

fn recognition_samples<'a>(request: &Request<'a>) -> io::Result<&'a [f32]> {
    match request {
        Request::Transcribe {
            samples,
            sample_rate: 16_000,
        } => Ok(samples),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Unsupported Qwen3-ASR request.",
        )),
    }
}

impl Engine for RustEngine {
    type Waveform = Vec<f32>;

    fn kind(&self) -> Kind {
        Kind::Canary
    }

    fn infer(&mut self, request: Request<'_>) -> io::Result<Output> {
        let samples = recognition_samples(&request)?;
        self.recognizer
            .transcribe(samples)
            .map(Output::Transcript)
            .map_err(|_| io::Error::other("Qwen3-ASR recognition failed."))
    }
}

fn version(name: &str, provider: &str) -> serde_json::Value {
    let mut identity = launch::version(Kind::Canary);
    identity["Name"] = name.into();
    identity["Provider"] = provider.into();
    identity["ArithmeticIdentity"] = ARITHMETIC_IDENTITY.into();
    identity["ProductionQualified"] = false.into();
    identity
}

struct RecoveryReceiptPin {
    path: PathBuf,
    sha256: String,
}

// The installed filename selects the immutable profile. Its complete contents
// still have to pass the selected compiled lock before the recognizer opens it.
fn uses_installed_edit(provider: &str, model: &std::path::Path) -> io::Result<bool> {
    let lock: serde_json::Value =
        serde_json::from_str(bonsai_artifacts::asr_edit_capture::MIXED_MODEL_LOCK)?;
    let filename = lock["filename"]
        .as_str()
        .ok_or_else(|| io::Error::other("Invalid ASR edit lock."))?;
    Ok(provider == "rust" && model.file_name() == Some(std::ffi::OsStr::new(filename)))
}

fn frozen_recovery() -> io::Result<bonsai_speech_asr::AsrLoraAdapter> {
    const FACTORS: &str = include_str!("../asr-decoder-mixed-q0-r1.json");
    let lock: serde_json::Value =
        serde_json::from_str(bonsai_artifacts::asr_edit_capture::MIXED_MODEL_LOCK)?;
    if lock["adapterSha256"] != bonsai_artifacts::tts_edit_capture::sha256(FACTORS.as_bytes())? {
        return Err(io::Error::other("Invalid embedded ASR recovery factors."));
    }
    bonsai_speech_asr::load_asr_lora_from_json_str(FACTORS)
}

fn parse_service_args(
    provider: &str,
    arguments: impl IntoIterator<Item = OsString>,
) -> io::Result<(Command, Option<RecoveryReceiptPin>)> {
    let mut arguments = arguments.into_iter().peekable();
    if provider != "rust-qualification" || arguments.peek().is_some_and(|arg| arg == "--version") {
        return launch::parse(Kind::Canary, arguments).map(|command| (command, None));
    }
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid ASR recovery arguments.",
        )
    };
    let (mut receipt_path, mut receipt_sha256) = (None, None);
    let mut common = Vec::new();
    while let Some(option) = arguments.next() {
        let value = arguments.next().ok_or_else(invalid)?;
        match option.to_str() {
            Some("--recovery-receipt") if receipt_path.is_none() => {
                receipt_path = Some(PathBuf::from(value));
            }
            Some("--recovery-receipt-sha256") if receipt_sha256.is_none() => {
                let hash = value.into_string().map_err(|_| invalid())?;
                if hash.len() != 64
                    || !hash
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(invalid());
                }
                receipt_sha256 = Some(hash);
            }
            Some("--recovery-receipt" | "--recovery-receipt-sha256") => return Err(invalid()),
            _ => common.extend([option, value]),
        }
    }
    let receipt = match (receipt_path, receipt_sha256) {
        (Some(path), Some(sha256)) if path.is_absolute() => {
            Some(RecoveryReceiptPin { path, sha256 })
        }
        (None, None) => None,
        _ => return Err(invalid()),
    };
    Ok((launch::parse(Kind::Canary, common)?, receipt))
}

fn run(name: &str, provider: &str) -> io::Result<()> {
    launch::require_native_host()?;
    let (command, recovery) = parse_service_args(provider, std::env::args_os().skip(1))?;
    match command {
        Command::Version => {
            serde_json::to_writer(io::stdout().lock(), &version(name, provider))?;
            writeln!(io::stdout().lock())
        }
        Command::Serve(arguments) => {
            let installed_edit = uses_installed_edit(provider, &arguments.model)?;
            let guards = if let Some(receipt) = recovery.as_ref() {
                launch::verify_asr_recovery_models(
                    &arguments,
                    include_str!("../model.lock.json"),
                    &receipt.path,
                    &receipt.sha256,
                )?
            } else if installed_edit {
                if arguments.lora_path.is_some() {
                    return Err(io::Error::other(
                        "The mixed ASR decoder requires its embedded recovery factors.",
                    ));
                }
                launch::verify_models(
                    Kind::Canary,
                    &arguments,
                    bonsai_artifacts::asr_edit_capture::MIXED_MODEL_LOCK,
                )?
            } else {
                launch::verify_models(Kind::Canary, &arguments, include_str!("../model.lock.json"))?
            };
            let mut recognizer = Recognizer::load_with_threads(&arguments.model, arguments.threads)
                .map_err(|_| io::Error::other("Qwen3-ASR model loading failed."))?;
            if installed_edit {
                recognizer.set_lora(Some(frozen_recovery()?))?;
            } else if let Some(lora_path) = &arguments.lora_path {
                let mut adapter = bonsai_speech_asr::load_asr_lora_from_file(lora_path, None)
                    .map_err(|_| io::Error::other("Qwen3-ASR LoRA loading failed."))?;
                if let Some(scale) = arguments.lora_scale {
                    adapter
                        .apply_scale(scale)
                        .map_err(|_| io::Error::other("Qwen3-ASR LoRA configuration failed."))?;
                }
                recognizer
                    .set_lora(Some(adapter))
                    .map_err(|_| io::Error::other("Qwen3-ASR LoRA configuration failed."))?;
            }
            bonsai_speech_service::serve_with_ready(
                RustEngine {
                    recognizer,
                    _models: guards,
                },
                arguments.port,
                &arguments.token_file,
                |port| {
                    writeln!(
                        io::stdout().lock(),
                        "Rust Qwen3-ASR ready at 127.0.0.1:{port}"
                    )
                },
            )
        }
    }
}

pub(super) fn run_main(name: &str, provider: &str) -> ExitCode {
    std::panic::set_hook(Box::new(|_| {
        let _written = writeln!(io::stderr().lock(), "Qwen3-ASR speech service failed.");
    }));
    if run(name, provider).is_ok() {
        ExitCode::SUCCESS
    } else {
        let _written = writeln!(
            io::stderr().lock(),
            "Qwen3-ASR speech service failed; check verified models and local configuration."
        );
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::{ARITHMETIC_IDENTITY, parse_service_args, recognition_samples, version};
    use bonsai_speech_service::Request;
    use std::{ffi::OsString, io};

    #[test]
    fn frozen_recovery_is_bound_to_the_served_mixed_decoder() -> io::Result<()> {
        use std::path::Path;
        let edited = Path::new("asr-decoder-mixed-q0-r1.gguf");
        assert!(super::uses_installed_edit("rust", edited)?);
        assert!(!super::uses_installed_edit("rust-qualification", edited)?);
        assert!(!super::uses_installed_edit(
            "rust",
            Path::new("Qwen3-ASR-1.7B-Q8_0.gguf")
        )?);
        let edit = super::frozen_recovery()?;
        assert_eq!(edit.name, "asr-decoder-mixed-q0-r1");
        assert_eq!(edit.patches.len(), 1);
        let patch = &edit.patches["dec.blocks.0.attn.q.weight"];
        assert_eq!((patch.in_dim, patch.out_dim, patch.rank), (2048, 2048, 1));
        assert_eq!(patch.scale.to_bits(), 1.0_f32.to_bits());
        Ok(())
    }

    #[test]
    fn asr_recovery_cli_rejects_production_overrides_and_incomplete_pins() {
        let cases = [
            vec!["--recovery-receipt", "receipt.json"],
            vec!["--recovery-receipt-sha256", "wrong"],
            vec!["--version", "--recovery-receipt", "receipt.json"],
            vec![
                "--recovery-receipt",
                "receipt.json",
                "--recovery-receipt",
                "receipt.json",
            ],
        ];
        for arguments in cases {
            for provider in ["rust", "rust-qualification"] {
                assert!(
                    parse_service_args(provider, arguments.iter().copied().map(OsString::from))
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn rust_asr_qualification_identity_cannot_match_production_name() {
        let companion = version("bonsai-speech-asr", "rust");
        let qualification = version("bonsai-asr-rust-qualification", "rust-qualification");
        assert_eq!(companion["Name"], "bonsai-speech-asr");
        assert_eq!(companion["Provider"], "rust");
        assert_eq!(qualification["Name"], "bonsai-asr-rust-qualification");
        assert_eq!(qualification["Provider"], "rust-qualification");
        for identity in [companion, qualification] {
            assert_eq!(identity["ArithmeticIdentity"], ARITHMETIC_IDENTITY);
            assert_eq!(identity["ProtocolVersion"], 1);
            assert_eq!(identity["ProductionQualified"], false);
        }
    }

    #[test]
    fn rust_asr_qualification_adapter_accepts_only_selected_audio_contract() -> io::Result<()> {
        let pcm = [0.0, -1.0, 1.0];
        assert!(std::ptr::eq(
            recognition_samples(&Request::Transcribe {
                samples: &pcm,
                sample_rate: 16_000,
            })?,
            pcm.as_slice(),
        ));
        assert!(
            recognition_samples(&Request::Transcribe {
                samples: &pcm,
                sample_rate: 48_000,
            })
            .is_err()
        );
        Ok(())
    }
}
