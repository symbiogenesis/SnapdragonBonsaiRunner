//! Bounded Qwen3-ASR recognition and the independent Rust qualification graph.
//!
//! The default `native-engine` feature retains production native serving. Disable
//! defaults to build the complete Rust graph without a C++ inference dependency.
//! Source-bound model, numerical and application acceptance remain separate gates.
#![forbid(unsafe_code)]

pub mod decoder;
pub mod encoder;
pub mod frontend;
mod intake;
#[cfg(feature = "native-engine")]
mod native;
mod packed;
pub mod protocol;
pub mod replay;
mod row_workers;
pub mod rust_engine;
mod threads;
pub mod tokenizer;

#[cfg(feature = "native-engine")]
pub use native::{Cancellation, Recognizer};

/// Required sample rate for normalized mono input.
pub const SAMPLE_RATE: usize = 16_000;
/// Longest admitted clip, in seconds.
pub const MAX_CLIP_SECONDS: usize = 30;
