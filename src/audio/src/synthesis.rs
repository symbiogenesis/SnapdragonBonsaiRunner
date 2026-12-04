//! Canonical mono PCM16 output limits for the local speech synthesis protocol.

/// Standard synthesis sample rate in Hz.
pub const STANDARD_RATE: u32 = 24_000;
/// Supported high-rate synthesis output in Hz.
pub const HIGH_RATE: u32 = 48_000;
const MAX_SECONDS: u32 = 120;

/// Largest raw PCM response at the standard synthesis rate.
pub const STANDARD_PCM_BYTES: usize = pcm_bytes(STANDARD_RATE);
/// Largest raw PCM response at any supported synthesis rate.
pub const MAX_PCM_BYTES: usize = pcm_bytes(HIGH_RATE);
/// Largest canonical WAV response at any supported synthesis rate.
pub const MAX_WAV_BYTES: usize = super::MONO_PCM16_WAV_HEADER_BYTES + MAX_PCM_BYTES;

#[expect(
    clippy::as_conversions,
    reason = "The supported rates and duration bound produce at most 5,760,000 samples."
)]
const fn pcm_bytes(sample_rate: u32) -> usize {
    (sample_rate * MAX_SECONDS) as usize * size_of::<i16>()
}

/// Maximum mono samples in a synthesis response at a supported rate.
#[must_use]
pub const fn max_samples_for_rate(sample_rate: u32) -> Option<u32> {
    match sample_rate {
        STANDARD_RATE | HIGH_RATE => Some(sample_rate * MAX_SECONDS),
        _ => None,
    }
}

/// Validate a complete synthesis WAV at either supported rate and borrow its PCM data.
#[must_use]
pub fn wav_pcm(wav: &[u8]) -> Option<&[u8]> {
    [STANDARD_RATE, HIGH_RATE]
        .into_iter()
        .find_map(|rate| super::mono_pcm16_data(wav, rate, max_samples_for_rate(rate)?))
}
