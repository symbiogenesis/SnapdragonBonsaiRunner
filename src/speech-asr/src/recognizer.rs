//! Loaded Qwen3-ASR and a clonable per-request cancellation handle.

use crate::{lora::AsrLoraAdapter, rust_engine::RustRecognizer};
use std::{
    io,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// A clonable, per-request cooperative cancellation handle.
#[derive(Clone, Debug, Default)]
pub struct Cancellation(Arc<AtomicBool>);

impl Cancellation {
    /// Construct a fresh request that has not been cancelled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Use a fresh handle for the next request.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// A loaded Qwen3-ASR model and one reusable recognition session.
///
/// Keep the verified model-file and ancestor guards alive throughout use.
pub struct Recognizer(RustRecognizer);

impl Recognizer {
    /// Load the verified Qwen3-ASR 1.7B GGUF using the default CPU thread budget.
    ///
    /// # Errors
    /// Rejects invalid paths, unrecognized model contents and failed I/O or allocation.
    pub fn load(path: &Path) -> io::Result<Self> {
        RustRecognizer::load(path).map(Self)
    }

    /// Load the verified model with an optional CPU thread budget in `1..=256`.
    ///
    /// # Errors
    /// Returns the conditions of [`Self::load`] or an invalid thread-count error.
    pub fn load_with_threads(path: &Path, threads: Option<usize>) -> io::Result<Self> {
        RustRecognizer::load_with_threads(path, threads).map(Self)
    }

    /// Attach or clear an optional [`AsrLoraAdapter`] overlay for subsequent transcriptions.
    ///
    /// # Errors
    /// Rejects invalid or nonfinite `LoRA` adapter definitions.
    pub fn set_lora(&mut self, lora: Option<AsrLoraAdapter>) -> io::Result<()> {
        self.0.set_lora(lora)
    }

    /// Builder-style variant of [`Self::set_lora`].
    ///
    /// # Errors
    /// Rejects invalid or nonfinite `LoRA` adapter definitions.
    pub fn with_lora(mut self, lora: Option<AsrLoraAdapter>) -> io::Result<Self> {
        self.0.set_lora(lora)?;
        Ok(self)
    }

    /// Recognize a complete finite, normalized mono 16 kHz clip.
    ///
    /// The frontend accepts 201 samples through thirty seconds of input.
    ///
    /// # Errors
    /// Rejects invalid PCM, incomplete output and inference failures.
    pub fn transcribe(&mut self, pcm: &[f32]) -> io::Result<String> {
        self.0.transcribe(pcm)
    }

    /// Recognize one clip with a clonable cooperative cancellation handle.
    ///
    /// # Errors
    /// Returns the conditions of [`Self::transcribe`] or `Interrupted` on
    /// cancellation.
    pub fn transcribe_cancellable(
        &mut self,
        pcm: &[f32],
        cancellation: &Cancellation,
    ) -> io::Result<String> {
        self.0
            .transcribe_cancellable(pcm, &mut || cancellation.is_cancelled())
    }
}

#[cfg(test)]
mod tests {
    use super::{Cancellation, Recognizer};
    use std::io;

    #[test]
    fn cancelled_request_handles_cannot_cancel_a_fresh_request() {
        let first = Cancellation::new();
        let worker = first.clone();
        assert!(std::thread::spawn(move || worker.cancel()).join().is_ok());
        assert!(first.is_cancelled());
        assert!(!Cancellation::new().is_cancelled());
    }

    #[test]
    fn qwen_asr_rejects_invalid_thread_budgets_before_opening_model() -> io::Result<()> {
        let path = std::env::current_dir()?.join("missing-qwen3-asr-1.7b-q8_0.gguf");
        for invalid_threads in [0, 257] {
            assert_eq!(
                Recognizer::load_with_threads(&path, Some(invalid_threads))
                    .err()
                    .map(|error| error.kind()),
                Some(io::ErrorKind::InvalidInput)
            );
        }
        Ok(())
    }
}
