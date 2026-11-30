//! Explicit Rust ASR service used for qualification runs.
#![forbid(unsafe_code)]

mod service;

fn main() -> std::process::ExitCode {
    service::run_main("bonsai-asr-rust-qualification", "rust-qualification")
}
