//! Shared fixed TTS edit-capture profile and source-bound arm handoff.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, io, path::PathBuf};

/// The frozen one-site rank-one candidate's complete JSON byte identity.
pub const ADAPTER_SHA256: &str = "ba15dcfd7bd6b285c55794fa389dbd1459c9c5b410415e5156f0f357eff6802a";
/// Exact length of the frozen candidate.
pub const ADAPTER_BYTES: u64 = 30_460;
/// The reviewed candidate is applied only to the Base talker at this scale.
pub const ADAPTER_SCALE: f32 = 1.0;
/// The fixed pinned codec rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Minimum complete Design-reference extent: one frame of the pinned codec.
pub const MIN_REFERENCE_SAMPLES: usize = 1920;
/// Fixed public held-out text/description inventory, in declared order.
pub const REQUESTS: [(&str, &str); 2] = [
    (
        "The library is closed. I left the key beside the blue notebook.",
        "A warm, low-pitched, patient adult narrator with a steady pace and clear pauses.",
    ),
    (
        "\"Please wait,\" Mira said. \"The next train arrives in seven minutes.\"",
        "A bright, animated adult speaker with crisp articulation and a lively pace.",
    ),
];
/// The exact compiled Q8_0 Design/Base/codec lock; file identities are ordered by role.
pub const MODEL_LOCK: &[u8] = include_bytes!("../../speech-tts/model.lock.json");

/// Canonical SHA-256 digest of exact bytes.
///
/// # Errors
/// Returns the native hash provider's error.
pub fn sha256(bytes: &[u8]) -> io::Result<String> {
    Ok(const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?))
}

/// Produce the exact request bytes from the fixed public inventory.
///
/// # Errors
/// Rejects an unknown pair index or an encoding failure.
pub fn request_body(index: usize) -> io::Result<String> {
    let (text, voice_description) = REQUESTS.get(index).ok_or_else(invalid)?;
    serde_json::to_string(&BTreeMap::from([
        ("input", *text),
        ("language", "Auto"),
        ("model", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
        ("response_format", "wav"),
        ("voice_description", *voice_description),
    ]))
    .map_err(io::Error::other)
}

/// Canonical common settings identity, excluding only the frozen Base overlay.
///
/// # Errors
/// Rejects an unsupported explicit worker count or encoding/hash failure.
pub fn settings(workers: usize) -> io::Result<Value> {
    if !(1..=256).contains(&workers) {
        return Err(invalid());
    }
    Ok(json!({
        "schemaVersion": 1,
        "backend": "native-rust-tts",
        "quantization": "Q8_0",
        "workers": workers,
        "sampleRate": SAMPLE_RATE,
        "processPolicy": "fresh-per-arm",
        "voicePolicy": "distinct-cold-design-per-pair",
        "sampler": "compiled-defaults",
        "referenceIdentity": "unmodified-f32-le",
        "output": "canonical-mono-pcm16-wav",
    }))
}

/// Derive the exact common settings digest from the canonical settings bytes.
///
/// # Errors
/// Rejects invalid worker counts and encoding/hash errors.
pub fn settings_sha256(workers: usize) -> io::Result<String> {
    // Sorted field serialization is independent of serde_json's optional
    // preserve_order feature in the parent and child build dependency graphs.
    let sorted: BTreeMap<String, Value> =
        serde_json::from_value(settings(workers)?).map_err(io::Error::other)?;
    sha256(&serde_json::to_vec(&sorted).map_err(io::Error::other)?)
}

/// Exact fixed model files named by their role.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Models {
    /// Design talker selected by the compiled lock.
    pub design: PathBuf,
    /// Base talker selected by the compiled lock.
    pub base: PathBuf,
    /// Codec selected by the compiled lock.
    pub codec: PathBuf,
}

/// One fresh-process capture arm, forwarded under the same aggregate clock.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Arm {
    /// Schema version, exactly one.
    pub schema_version: u32,
    /// Independently pinned capture executable and its current image identity.
    pub executable_sha256: String,
    /// SHA-256 of the compiled model lock.
    pub model_set_sha256: String,
    /// Digest of the common canonical settings.
    pub settings_sha256: String,
    /// Original reviewed plan byte identity.
    pub plan_sha256: String,
    /// Exact frozen assessment bytes embedded in the plan.
    pub assessment_sha256: String,
    /// Explicit worker team size.
    pub workers: usize,
    /// Frozen model paths, verified against the compiled lock.
    pub models: Models,
    /// Frozen candidate path, absent for the baseline arm.
    pub adapter: Option<PathBuf>,
    /// Canonical UTF-8 request strings in exact frozen order.
    pub bodies: Vec<String>,
    /// Existing fresh arm directory, not shared with the other arm.
    pub output_directory: PathBuf,
    /// Original monotonic start tick, before workload setup.
    pub owner_started_tick: u64,
    /// Original work deadline (reserves remain with the parent).
    pub work_deadline_tick: u64,
    /// Original counter frequency.
    pub clock_frequency: u64,
}

/// Verify model, settings and request identities independently of the producer.
///
/// # Errors
/// Rejects malformed, stale, reordered or mutated profile identities.
pub fn validate_arm(arm: &Arm) -> io::Result<()> {
    if arm.schema_version != 1
        || arm.model_set_sha256 != sha256(MODEL_LOCK)?
        || arm.settings_sha256 != settings_sha256(arm.workers)?
        || arm.bodies.len() != REQUESTS.len()
        || arm.owner_started_tick == 0
        || arm.owner_started_tick >= arm.work_deadline_tick
        || arm.clock_frequency == 0
        || [
            &arm.executable_sha256,
            &arm.plan_sha256,
            &arm.assessment_sha256,
        ]
        .into_iter()
        .any(|hash| crate::parse_sha256_hex(hash).is_err())
    {
        return Err(invalid());
    }
    for (index, body) in arm.bodies.iter().enumerate() {
        if body != &request_body(index)? {
            return Err(invalid());
        }
    }
    Ok(())
}

/// The bounded capture profile's invalid-input error, not a model diagnostic.
#[must_use]
pub fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Invalid frozen TTS edit capture.",
    )
}
