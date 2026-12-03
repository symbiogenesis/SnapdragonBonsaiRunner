//! Shared bounded Qwen3-ASR companion startup and request adapter.

use bonsai_speech_asr::{Recognizer, rust_engine::ARITHMETIC_IDENTITY};
use bonsai_speech_service::{
    Engine, Kind, Output, Request,
    launch::{self, Command, ModelGuards},
};
use std::{
    io::{self, Write as _},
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

fn run(name: &str, provider: &str) -> io::Result<()> {
    launch::require_native_host()?;
    match launch::parse(Kind::Canary, std::env::args_os().skip(1))? {
        Command::Version => {
            serde_json::to_writer(io::stdout().lock(), &version(name, provider))?;
            writeln!(io::stdout().lock())
        }
        Command::Serve(arguments) => {
            let guards = launch::verify_models(
                Kind::Canary,
                &arguments,
                include_str!("../model.lock.json"),
            )?;
            let mut recognizer = Recognizer::load_with_threads(&arguments.model, arguments.threads)
                .map_err(|_| io::Error::other("Qwen3-ASR model loading failed."))?;
            if let Some(lora_path) = &arguments.lora_path {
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
    use super::{ARITHMETIC_IDENTITY, recognition_samples, version};
    use bonsai_speech_service::Request;
    use std::io;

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
