//! Native ARM64 Qwen `VoiceDesign` service with retained compiled artifact guards.
#![forbid(unsafe_code)]

use bonsai_speech_service::{
    Kind,
    launch::{self, Command, TtsQuantization},
};
use std::{
    io::{self, Write as _},
    process::ExitCode,
};

#[cfg(windows)]
struct NativeEngine {
    synthesizer: bonsai_speech_tts::Synthesizer,
    _models: launch::ModelGuards,
}

#[cfg(windows)]
impl bonsai_speech_service::Engine for NativeEngine {
    type Waveform = bonsai_speech_tts::Waveform;

    fn streaming_pcm(&self) -> bool {
        true
    }

    fn consistent_voice(&self) -> bool {
        true
    }

    fn sample_rate(&self) -> u32 {
        self.synthesizer.sample_rate()
    }

    fn infer_stream(
        &mut self,
        request: bonsai_speech_service::Request<'_>,
        sink: &mut (impl FnMut(&[f32]) -> io::Result<()> + Send + ?Sized),
    ) -> io::Result<()> {
        let bonsai_speech_service::Request::Synthesize {
            text,
            voice_description,
            language: "Auto",
        } = request
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Unsupported native synthesis request.",
            ));
        };
        self.synthesizer
            .synthesize_stream(text, voice_description, sink)
            .inspect_err(report_synthesis_failure)
    }

    fn kind(&self) -> Kind {
        Kind::QwenTts
    }
    fn infer(
        &mut self,
        request: bonsai_speech_service::Request<'_>,
    ) -> io::Result<bonsai_speech_service::Output<Self::Waveform>> {
        let bonsai_speech_service::Request::Synthesize {
            text,
            voice_description,
            language: "Auto",
        } = request
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Unsupported native synthesis request.",
            ));
        };
        let audio = self
            .synthesizer
            .synthesize_owned(text, voice_description)
            .inspect_err(report_synthesis_failure)
            .map_err(|_| io::Error::other("Native synthesis failed."))?;
        let sample_rate = audio.sample_rate();
        Ok(bonsai_speech_service::Output::Waveform {
            samples: audio,
            sample_rate,
        })
    }
}

#[cfg(windows)]
fn report_synthesis_failure(error: &io::Error) {
    let _written = writeln!(
        io::stderr().lock(),
        "{}",
        bonsai_speech_tts::format_synthesis_failure(error)
    );
}

#[cfg(windows)]
fn startup_step<T>(stage: &'static str, action: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    let _written = writeln!(io::stderr().lock(), "Qwen TTS startup stage: {stage}.");
    action().inspect_err(|error| {
        let _written = writeln!(
            io::stderr().lock(),
            "{}",
            bonsai_speech_tts::format_startup_failure(stage, error)
        );
    })
}

#[cfg(windows)]
fn run() -> io::Result<()> {
    launch::require_native_host().inspect_err(|error| {
        let _written = writeln!(
            io::stderr().lock(),
            "{}",
            bonsai_speech_tts::format_startup_failure("native host", error)
        );
    })?;
    let command =
        launch::parse(Kind::QwenTts, std::env::args_os().skip(1)).inspect_err(|error| {
            let _written = writeln!(
                io::stderr().lock(),
                "{}",
                bonsai_speech_tts::format_startup_failure("arguments", error)
            );
        })?;
    match command {
        Command::Version => {
            serde_json::to_writer(io::stdout().lock(), &launch::version(Kind::QwenTts))?;
            writeln!(io::stdout().lock())
        }
        Command::Serve(arguments) => {
            let _codec = arguments
                .codec
                .as_ref()
                .ok_or_else(|| io::Error::other("Native speech codec is required."))?;
            let voice_model = arguments
                .voice_model
                .as_ref()
                .ok_or_else(|| io::Error::other("Native speech voice model is required."))?;
            let lock_json = match arguments.quantization {
                TtsQuantization::Q8 => include_str!("../model.lock.json"),
                TtsQuantization::Q4KM => include_str!("../model-q4.lock.json"),
            };
            let _written = writeln!(
                io::stderr().lock(),
                "Qwen TTS startup stage: verified model artifacts."
            );
            let _written = writeln!(
                io::stderr().lock(),
                "Qwen TTS startup stage: Rust model loading."
            );
            let threads = arguments.threads;
            let (guards, loaded_codec, loaded_design) = launch::verify_and_load_tts(
                &arguments,
                lock_json,
                |verified_codec| {
                    bonsai_speech_tts::Synthesizer::load_codec_with_threads(verified_codec, threads)
                },
                |verified_design| {
                    bonsai_speech_tts::Synthesizer::load_design_with_threads(
                        verified_design,
                        threads,
                    )
                },
            )
            .map_err(|failure| {
                let stage = match failure.stage {
                    launch::TtsStartupStage::Verify => "verified model artifacts",
                    launch::TtsStartupStage::Load => "Rust model loading",
                };
                let _written = writeln!(
                    io::stderr().lock(),
                    "{}",
                    bonsai_speech_tts::format_startup_failure(stage, &failure.error)
                );
                failure.error
            })?;
            let mut synthesizer = bonsai_speech_tts::Synthesizer::assemble(
                &arguments.model,
                voice_model,
                loaded_codec,
                loaded_design,
                threads,
            )
            .inspect_err(|error| {
                let _written = writeln!(
                    io::stderr().lock(),
                    "{}",
                    bonsai_speech_tts::format_startup_failure("Rust model loading", error)
                );
            })?;
            if let Some(lora_path) = &arguments.lora_path {
                let adapter = startup_step("LoRA adapter loading", || {
                    let mut adapter =
                        bonsai_speech_tts::load_talker_lora_from_file(lora_path, None)?;
                    if let Some(scale) = arguments.lora_scale {
                        adapter.apply_scale(scale)?;
                    }
                    Ok(adapter)
                })?;
                synthesizer.set_lora(Some(adapter)).inspect_err(|error| {
                    let _written = writeln!(
                        io::stderr().lock(),
                        "{}",
                        bonsai_speech_tts::format_startup_failure("LoRA adapter loading", error)
                    );
                })?;
            }
            let engine = NativeEngine {
                synthesizer,
                _models: guards,
            };
            startup_step("authenticated listener", || {
                bonsai_speech_service::serve_with_ready(
                    engine,
                    arguments.port,
                    &arguments.token_file,
                    |port| {
                        writeln!(
                            io::stdout().lock(),
                            "Native Qwen VoiceDesign ready at 127.0.0.1:{port}"
                        )
                    },
                )
            })
        }
    }
}

#[cfg(not(windows))]
fn run() -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Native speech requires Windows ARM64.",
    ))
}

fn main() -> ExitCode {
    std::panic::set_hook(Box::new(|_| {
        let _written = writeln!(io::stderr().lock(), "Native Qwen speech service failed.");
    }));
    if run().is_ok() {
        ExitCode::SUCCESS
    } else {
        let _written = writeln!(
            io::stderr().lock(),
            "Native Qwen speech service failed; check verified models and local configuration."
        );
        ExitCode::FAILURE
    }
}
