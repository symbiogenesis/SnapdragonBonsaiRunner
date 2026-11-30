//! Windows ARM64 Qwen3-ASR companion using the Rust recognizer.
#![forbid(unsafe_code)]

mod service;

fn main() -> std::process::ExitCode {
    service::run_main("bonsai-speech-asr", "rust")
}
