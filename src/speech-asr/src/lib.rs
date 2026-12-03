//! Bounded Rust Qwen3-ASR recognition for Windows ARM64 speech services.
//!
//! The default feature builds the service with memory-mapped model weights and
//! checked ARM64 kernels. Source-bound numerical and application qualification is separate.
#![forbid(unsafe_code)]

pub mod decoder;
pub mod encoder;
pub mod frontend;
mod intake;
pub mod lora;
#[cfg(feature = "rust-service")]
pub mod lora_io;
mod packed;
pub mod protocol;
mod recognizer;
pub mod replay;
mod row_workers;
pub mod rust_engine;
mod threads;
pub mod tokenizer;

pub use lora::{
    AsrLoraAdapter, AsrLoraDownStorage, AsrLoraProjectionPatch, AsrLoraScratch, SparseLoraRow,
};
#[cfg(feature = "rust-service")]
pub use lora_io::{from_json_str as load_asr_lora_from_json_str, load_asr_lora_from_file};
pub use recognizer::{Cancellation, Recognizer};

/// Required sample rate for normalized mono input.
pub const SAMPLE_RATE: usize = 16_000;
/// Longest admitted clip, in seconds.
pub const MAX_CLIP_SECONDS: usize = 30;
