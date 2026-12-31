//! Bounded streaming comparison against independently retained ASR observations.
//!
//! This reader executes no reference engine and grants no production verdict.
//! The caller authenticates the original packet and binds its reviewed provider,
//! candidate, verified model and exact little-endian PCM identities. See the
//! owning README for the versioned wire format and independence requirements.
#![forbid(unsafe_code)]

use std::io::{self, BufReader, Read};

use bonsai_artifacts::speech_replay::{PacketSink, check_cancellation, compare_bytes};
pub use bonsai_artifacts::speech_replay::{Provider, Tolerance};
use bonsai_native_hash::Hasher;

use crate::rust_engine::{ARITHMETIC_IDENTITY, Observation, RustRecognizer};

mod capture;
pub use capture::{CacheValues, CaptureLayout, CaptureWriter, DecoderSnapshot, LayerCache};

const MAGIC: &[u8; 8] = b"ASRREPL1";
const MAX_TEXT: usize = 128 * 1024;

/// Trusted identities expected from the original independent packet.
///
/// These claims must come from reviewed provenance, not untrusted packet fields.
/// Equality of identities establishes binding only, not provider independence.
pub struct Binding<'a> {
    /// Independent provider of expected observations.
    pub reference: Provider<'a>,
    /// Candidate whose live observations will be compared.
    pub candidate: Provider<'a>,
    /// SHA-256 of the complete verified model file, shared by both arms.
    pub model: [u8; 32],
    /// SHA-256 of the exact normalized mono PCM f32 little-endian input bytes.
    pub pcm: [u8; 32],
}

/// Separately declared tolerances; cache comparison is never silently omitted.
#[derive(Clone, Copy)]
pub struct Tolerances {
    /// Normalized mel features.
    pub frontend: Tolerance,
    /// Complete encoder rows.
    pub encoder: Tolerance,
    /// Every vocabulary logit at every generation position, including EOS.
    pub logits: Tolerance,
    /// Every committed key and value in every layer.
    pub cache: Tolerance,
}

impl Tolerances {
    /// Exact float-bit comparison for all observation families.
    pub const BITS: Self = Self {
        frontend: Tolerance::Bits,
        encoder: Tolerance::Bits,
        logits: Tolerance::Bits,
        cache: Tolerance::Bits,
    };

    const fn rules(self) -> [Tolerance; 4] {
        [self.frontend, self.encoder, self.logits, self.cache]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Frontend,
    Encoder,
    Prompt,
    Decoder,
    Failed,
}

/// Single-use comparison with a fixed 16 KiB read buffer and no duplicate cache.
///
/// Only [`Self::transcribe`] can complete a replay. Failed, truncated, reordered,
/// cancelled or unwound requests cannot return a comparison success.
#[must_use]
pub struct Replay<R> {
    input: BufReader<R>,
    tolerance: Tolerances,
    stage: Stage,
    generation: usize,
    prompt_positions: usize,
    layers: Option<usize>,
    pcm: [u8; 32],
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "ASR replay mismatch or incomplete packet.",
    )
}

fn valid_header_inputs(binding: &Binding<'_>, tolerance: Tolerances) -> bool {
    binding.candidate.arithmetic == ARITHMETIC_IDENTITY
        && tolerance.rules().into_iter().all(Tolerance::valid)
}

impl<T: PacketSink> WireSink for T {}

trait WireSink: PacketSink {
    fn header(&mut self, binding: &Binding<'_>, tolerance: Tolerances) -> io::Result<()> {
        self.bytes(MAGIC)?;
        self.provider(&binding.reference)?;
        self.provider(&binding.candidate)?;
        self.digest(&binding.model)?;
        self.digest(&binding.pcm)?;
        self.rules(tolerance.rules())
    }
}

impl<R: Read> PacketSink for Replay<R> {
    const INVALID: fn() -> io::Error = invalid;

    fn bytes(&mut self, expected: &[u8]) -> io::Result<()> {
        compare_bytes(&mut self.input, expected, invalid)
    }

    fn float(&mut self, actual: f32, tolerance: Tolerance, index: usize) -> io::Result<()> {
        let mut raw = [0; 4];
        self.input.read_exact(&mut raw)?;
        if !tolerance.accepts(f32::from_le_bytes(raw), actual) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ASR replay numerical mismatch at element {index}."),
            ));
        }
        Ok(())
    }
}

impl<R: Read> Replay<R> {
    /// Bind the original packet header to caller-reviewed identities and tolerances.
    ///
    /// No tensor, model or PCM is loaded here. The caller retains immutable model
    /// guards and authenticates the packet and actual candidate/input identities.
    ///
    /// # Errors
    /// Rejects missing/changed identities, invalid tolerances and malformed headers.
    pub fn new(input: R, binding: &Binding<'_>, tolerance: Tolerances) -> io::Result<Self> {
        if !valid_header_inputs(binding, tolerance) {
            return Err(invalid());
        }
        let mut replay = Self {
            input: BufReader::with_capacity(16 * 1024, input),
            tolerance,
            stage: Stage::Frontend,
            generation: 0,
            prompt_positions: 0,
            layers: None,
            pcm: binding.pcm,
        };
        replay.header(binding, tolerance)?;
        Ok(replay)
    }

    /// Compare one complete live Rust request and return its exact transcript.
    ///
    /// The successful engine result, complete terminal transcript and packet EOF
    /// are all mandatory. Comparison work shares the caller's original allowance;
    /// cancellation is checked between records and every 4,096 numerical values.
    ///
    /// # Errors
    /// Returns graph/cancellation errors or any identity, schedule, numerical,
    /// state, transcript, truncation or trailing-data mismatch. The recognizer's
    /// unconditional reset also applies when comparison fails or unwinds.
    pub fn transcribe(
        mut self,
        recognizer: &mut RustRecognizer,
        pcm: &[f32],
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<String> {
        if pcm.len() > crate::SAMPLE_RATE * crate::MAX_CLIP_SECONDS {
            return Err(invalid());
        }
        let mut digest = Hasher::new()?;
        let mut bytes = [0_u8; 4096 * 4];
        for chunk in pcm.chunks(4096) {
            if cancel() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            for (dst, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = sample.to_le_bytes();
            }
            digest.update(&bytes[..chunk.len() * 4])?;
        }
        if digest.finish()? != self.pcm {
            return Err(invalid());
        }
        // The engine and comparator must share the same cancellation owner.
        // RefCell serializes their synchronous calls without cloning authority.
        let cancel = std::cell::RefCell::new(cancel);
        let transcript = recognizer.transcribe_observed(
            pcm,
            &mut || (*cancel.borrow_mut())(),
            &mut |event| self.observe(event, &mut || (*cancel.borrow_mut())()),
        )?;
        self.finish(&transcript, &mut || (*cancel.borrow_mut())())?;
        Ok(transcript)
    }

    fn cache_values(
        &mut self,
        actual: CacheValues<'_>,
        tolerance: Tolerance,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<()> {
        match actual {
            CacheValues::F32(values) => self.floats(values, tolerance, cancel),
            CacheValues::F16(words) => {
                self.number(words.len())?;
                let mut widened = [0.0_f32; 4096];
                for (chunk_index, chunk) in words.chunks(4096).enumerate() {
                    check_cancellation(cancel)?;
                    let slice = &mut widened[..chunk.len()];
                    crate::packed::widen_f16_slice(chunk, slice);
                    self.float_chunk(slice, tolerance, chunk_index * 4096)?;
                }
                Ok(())
            }
        }
    }

    fn observe(
        &mut self,
        event: Observation<'_>,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<()> {
        let stage = self.stage;
        let result = self.event(event, cancel);
        result.map_err(|error| {
            self.stage = Stage::Failed;
            io::Error::new(
                error.kind(),
                format!(
                    "ASR replay {stage:?}, generation {}: {error}",
                    self.generation
                ),
            )
        })
    }

    fn event(
        &mut self,
        event: Observation<'_>,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<()> {
        if cancel() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        match (self.stage, event) {
            (Stage::Frontend, Observation::Frontend(mel)) => {
                self.bytes(&[1])?;
                self.number(mel.frames())?;
                self.floats(mel.values(), self.tolerance.frontend, cancel)?;
                self.stage = Stage::Encoder;
            }
            (Stage::Encoder, Observation::Encoder(audio)) => {
                self.bytes(&[2])?;
                self.number(audio.rows())?;
                self.number(audio.width())?;
                self.floats(audio.values(), self.tolerance.encoder, cancel)?;
                self.stage = Stage::Prompt;
            }
            (Stage::Prompt, Observation::Prompt(prompt)) => {
                self.bytes(&[3])?;
                self.number(prompt.ids().len())?;
                for id in prompt.ids() {
                    self.bytes(&id.to_le_bytes())?;
                }
                self.number(prompt.audio_rows().start)?;
                self.number(prompt.audio_rows().end)?;
                self.prompt_positions = prompt.ids().len();
                self.stage = Stage::Decoder;
            }
            (
                Stage::Decoder,
                Observation::Decoder {
                    generation_index,
                    logits,
                    token,
                    state,
                },
            ) => {
                if generation_index != self.generation
                    || state.position()
                        != self
                            .prompt_positions
                            .checked_add(self.generation)
                            .ok_or_else(invalid)?
                    || self
                        .layers
                        .is_some_and(|layers| state.layer_count() != layers)
                    || state.layer_count() == 0
                {
                    return Err(invalid());
                }
                self.bytes(&[4])?;
                self.number(generation_index)?;
                self.floats(logits, self.tolerance.logits, cancel)?;
                self.bytes(&token.to_le_bytes())?;
                self.number(state.position())?;
                self.number(state.layer_count())?;
                for layer in 0..state.layer_count() {
                    self.number(layer)?;
                    let cache = state.cache(layer).ok_or_else(invalid)?;
                    self.cache_values(cache.keys, self.tolerance.cache, cancel)?;
                    self.cache_values(cache.values, self.tolerance.cache, cancel)?;
                }
                self.layers = Some(state.layer_count());
                self.generation = self.generation.checked_add(1).ok_or_else(invalid)?;
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }

    fn finish(
        mut self,
        transcript: &str,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<()> {
        check_cancellation(cancel)?;
        if self.stage != Stage::Decoder || self.generation == 0 || transcript.len() > MAX_TEXT {
            return Err(invalid());
        }
        self.bytes(&[5])?;
        self.number(self.generation)?;
        self.number(transcript.len())?;
        check_cancellation(cancel)?;
        for chunk in transcript.as_bytes().chunks(1024) {
            self.bytes(chunk)?;
            check_cancellation(cancel)?;
        }
        let mut tail = [0];
        let tail_bytes = self.input.read(&mut tail)?;
        check_cancellation(cancel)?;
        if tail_bytes != 0 {
            return Err(invalid());
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "replay/tests.rs"]
mod tests;
