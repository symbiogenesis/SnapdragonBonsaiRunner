//! Common primitives of the ASR and TTS observation packet formats.
//!
//! Both capture and replay traverse the same fields. Engines own their packet
//! tags, model bindings, schedules, and numerical mismatch diagnostics.
use std::io::{self, Read};

/// Source-bound identity of one observation provider.
#[derive(Clone, Copy, Debug)]
pub struct Provider<'a> {
    /// Reviewed Git source revision, as its original twenty bytes.
    pub revision: [u8; 20],
    /// Exact compiler identity, rather than a channel alias.
    pub compiler: &'a str,
    /// Exact target triple.
    pub target: &'a str,
    /// SHA-256 of the executing provider image.
    pub executable: [u8; 32],
    /// Independently defined arithmetic identity.
    pub arithmetic: &'a str,
}

/// Explicit numerical acceptance rule for one observation family.
#[derive(Clone, Copy)]
pub enum Tolerance {
    /// Require every f32 bit, including signed zero and exceptional payloads.
    Bits,
    /// Require finite values and `abs(actual-expected) <= absolute + relative*abs(expected)`.
    Finite {
        /// Nonnegative finite absolute allowance.
        absolute: f32,
        /// Nonnegative finite relative allowance.
        relative: f32,
    },
}

impl Tolerance {
    /// Reject negative or non-finite declared tolerances.
    #[must_use]
    pub fn valid(self) -> bool {
        match self {
            Self::Bits => true,
            Self::Finite { absolute, relative } => {
                absolute.is_finite() && relative.is_finite() && absolute >= 0.0 && relative >= 0.0
            }
        }
    }

    /// Compare a live value against its independently recorded reference.
    #[must_use]
    pub fn accepts(self, expected: f32, actual: f32) -> bool {
        match self {
            Self::Bits => expected.to_bits() == actual.to_bits(),
            Self::Finite { absolute, relative } => {
                expected.is_finite()
                    && actual.is_finite()
                    && (f64::from(actual) - f64::from(expected)).abs()
                        <= f64::from(relative)
                            .mul_add(f64::from(expected).abs(), f64::from(absolute))
            }
        }
    }
}

/// Poll the caller's original cancellation or deadline signal.
pub fn check_cancellation(cancel: &mut (impl FnMut() -> bool + ?Sized)) -> io::Result<()> {
    if cancel() {
        return Err(io::ErrorKind::Interrupted.into());
    }
    Ok(())
}

/// Consume exact bytes or numerical observations in packet order.
pub trait PacketSink {
    /// Engine-specific error for a malformed packet.
    const INVALID: fn() -> io::Error;

    /// Write a field verbatim or compare it with its recorded bytes.
    fn bytes(&mut self, data: &[u8]) -> io::Result<()>;

    /// Capture exact bits. Readers override this to compare with the declared rule.
    fn float(&mut self, value: f32, _tolerance: Tolerance, _index: usize) -> io::Result<()> {
        self.bytes(&value.to_le_bytes())
    }

    /// Encode a length or position as a little-endian u64.
    fn number(&mut self, value: usize) -> io::Result<()> {
        self.bytes(
            &u64::try_from(value)
                .map_err(|_| (Self::INVALID)())?
                .to_le_bytes(),
        )
    }

    /// Reject absent all-zero identities.
    fn digest(&mut self, value: &[u8]) -> io::Result<()> {
        if value.iter().all(|byte| *byte == 0) {
            return Err((Self::INVALID)());
        }
        self.bytes(value)
    }

    /// Encode a nonempty, bounded provider label.
    fn text(&mut self, value: &str) -> io::Result<()> {
        if value.is_empty() || value.len() > 1024 || value.chars().any(char::is_control) {
            return Err((Self::INVALID)());
        }
        self.number(value.len())?;
        self.bytes(value.as_bytes())
    }

    /// Encode a complete provider identity in the original field order.
    fn provider(&mut self, value: &Provider<'_>) -> io::Result<()> {
        self.digest(&value.revision)?;
        self.text(value.compiler)?;
        self.text(value.target)?;
        self.digest(&value.executable)?;
        self.text(value.arithmetic)
    }

    /// Encode the declared tolerance for each model-specific family in order.
    fn rules(&mut self, rules: impl IntoIterator<Item = Tolerance>) -> io::Result<()> {
        for rule in rules {
            match rule {
                Tolerance::Bits => self.bytes(&[0])?,
                Tolerance::Finite { absolute, relative } => {
                    self.bytes(&[1])?;
                    self.bytes(&absolute.to_le_bytes())?;
                    self.bytes(&relative.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Visit one chunk with indices relative to the full tensor.
    fn float_chunk(&mut self, chunk: &[f32], tolerance: Tolerance, base: usize) -> io::Result<()> {
        for (index, &value) in chunk.iter().enumerate() {
            self.float(value, tolerance, base + index)?;
        }
        Ok(())
    }

    /// Visit a length-prefixed tensor, polling once per 4096 values.
    fn floats(
        &mut self,
        values: &[f32],
        tolerance: Tolerance,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<()> {
        self.number(values.len())?;
        for (chunk_index, chunk) in values.chunks(4096).enumerate() {
            check_cancellation(cancel)?;
            self.float_chunk(chunk, tolerance, chunk_index * 4096)?;
        }
        Ok(())
    }
}

/// Compare the next exact field with bounded scratch, preserving read errors.
pub fn compare_bytes(
    input: &mut impl Read,
    expected: &[u8],
    invalid: fn() -> io::Error,
) -> io::Result<()> {
    let mut buffer = [0_u8; 1024];
    for expected in expected.chunks(buffer.len()) {
        input.read_exact(&mut buffer[..expected.len()])?;
        if &buffer[..expected.len()] != expected {
            return Err(invalid());
        }
    }
    Ok(())
}
