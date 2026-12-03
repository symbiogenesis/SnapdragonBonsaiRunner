//! Bounded, native-independent GGUF v3 index and tokenizer admission.
//!
//! This checks structure, not artifact authenticity or inference equivalence.
//! The service must retain its digest-verified file guard through recognition.
#![forbid(unsafe_code)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep the source-bound GGUF preflight private to the ASR crate."
)]

use std::{
    collections::BTreeMap,
    io::{self, Read, Seek},
};

#[path = "intake_decoder.rs"]
mod decoder;
#[path = "intake_encoder.rs"]
mod encoder;
#[path = "intake_model.rs"]
mod model;

const MAX_ITEMS: u64 = 262_144;
const MAX_METADATA: usize = 64 * 1024 * 1024;
const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Invalid Qwen3-ASR GGUF structure.",
    )
}

#[derive(Debug)]
enum AsrMetadataValue {
    Integer { kind: u32, value: u64 },
    Float { kind: u32, value: f64 },
    Boolean(bool),
    Text(String),
    Strings(Vec<String>),
    Array { kind: u32, count: usize },
    UnsetToken,
    Other,
}

#[derive(Debug)]
struct TensorEntry {
    shape: Vec<u64>,
    kind: u32,
    offset: u64,
    bytes: u64,
}

struct AsrGgufIndex {
    metadata: BTreeMap<String, AsrMetadataValue>,
    tensors: BTreeMap<String, TensorEntry>,
}

const LINEAR_TYPES: &[u32] = &[0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 30];

fn check_cancellation(cancel: &mut (impl FnMut() -> bool + ?Sized)) -> io::Result<()> {
    if cancel() {
        Err(io::Error::from(io::ErrorKind::Interrupted))
    } else {
        Ok(())
    }
}

const fn asr_index_policy(metadata_budget: usize) -> bonsai_gguf::IndexPolicy<'static> {
    bonsai_gguf::IndexPolicy {
        allow_v2: false,
        allow_zero_tensors: false,
        allow_zero_metadata: false,
        max_file_bytes: MAX_FILE_BYTES,
        max_tensors: 8192,
        max_metadata: 65_536,
        metadata_budget,
        max_key_bytes: 1024,
        max_string_bytes: 65_536,
        max_array_string_bytes: 4096,
        max_retained_string_array_bytes: None,
        max_array_items: MAX_ITEMS,
        max_alignment: 4096,
        allow_positive_i32_alignment: false,
        reject_nonfinite_floats: false,
        reject_interior_nul_keys: true,
        reject_interior_nul_strings: false,
        kv_overhead_bytes: 128,
        string_overhead_bytes: 32,
        tensor_overhead_bytes: 512,
        charge_string_array_slots: true,
        charge_skipped_scalar_arrays: true,
        prism_dialect: false,
        allowed_tensor_types: Some(LINEAR_TYPES),
        ..bonsai_gguf::IndexPolicy::new()
    }
}

fn map_signed_metadata(kind: u32, value: i64) -> AsrMetadataValue {
    if kind == 5 && value == -1 {
        return AsrMetadataValue::UnsetToken;
    }
    u64::try_from(value).map_or(AsrMetadataValue::Other, |value| AsrMetadataValue::Integer {
        kind,
        value,
    })
}

fn map_index_value(entry: bonsai_gguf::IndexValue) -> AsrMetadataValue {
    use bonsai_gguf::{IndexValue, MetadataArray, MetadataValue};
    match entry {
        IndexValue::Metadata(meta) => match meta {
            MetadataValue::U8(v) => AsrMetadataValue::Integer {
                kind: 0,
                value: u64::from(v),
            },
            MetadataValue::I8(v) => map_signed_metadata(1, i64::from(v)),
            MetadataValue::U16(v) => AsrMetadataValue::Integer {
                kind: 2,
                value: u64::from(v),
            },
            MetadataValue::I16(v) => map_signed_metadata(3, i64::from(v)),
            MetadataValue::U32(v) => AsrMetadataValue::Integer {
                kind: 4,
                value: u64::from(v),
            },
            MetadataValue::I32(v) => map_signed_metadata(5, i64::from(v)),
            MetadataValue::F32(v) => AsrMetadataValue::Float {
                kind: 6,
                value: f64::from(v),
            },
            MetadataValue::Bool(v) => AsrMetadataValue::Boolean(v),
            MetadataValue::String(v) => AsrMetadataValue::Text(v),
            MetadataValue::U64(v) => AsrMetadataValue::Integer { kind: 10, value: v },
            MetadataValue::I64(v) => map_signed_metadata(11, v),
            MetadataValue::F64(v) => AsrMetadataValue::Float { kind: 12, value: v },
            MetadataValue::Array(MetadataArray::String(v)) => AsrMetadataValue::Strings(v),
            MetadataValue::Array(_) => AsrMetadataValue::Other,
        },
        IndexValue::SkippedArray {
            element_type_id,
            count,
        } => AsrMetadataValue::Array {
            kind: element_type_id,
            count,
        },
    }
}

#[cfg(test)]
pub(super) fn validate(source: &mut (impl Read + Seek + ?Sized), length: u64) -> io::Result<()> {
    model::validate(&read_index(source, length, &mut || false)?)
}

fn read_index(
    source: &mut (impl Read + Seek + ?Sized),
    length: u64,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<AsrGgufIndex> {
    read_index_with_budget(source, length, MAX_METADATA, cancel)
}

fn read_index_with_budget(
    mut source: &mut (impl Read + Seek + ?Sized),
    length: u64,
    budget: usize,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<AsrGgufIndex> {
    let parsed =
        bonsai_gguf::read_index_cancellable(&mut source, length, &asr_index_policy(budget), cancel)
            .map_err(|err| {
                if err.kind() == io::ErrorKind::InvalidData {
                    invalid()
                } else {
                    err
                }
            })?;
    let metadata = parsed
        .metadata
        .into_iter()
        .map(|(key, value)| (key, map_index_value(value)))
        .collect();
    let tensors = parsed
        .tensors
        .into_iter()
        .map(|(name, tensor)| {
            (
                name,
                TensorEntry {
                    shape: tensor.dimensions,
                    kind: tensor.type_id,
                    offset: tensor.offset,
                    bytes: tensor.bytes,
                },
            )
        })
        .collect();
    Ok(AsrGgufIndex { metadata, tensors })
}

pub(super) fn decoder(
    source: &mut (impl Read + Seek + ?Sized),
    length: u64,
    precision: crate::decoder::CachePrecision,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<crate::decoder::Model> {
    let index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    decoder::load(&index, source, precision, cancel)
}

pub(super) fn encoder(
    source: &mut (impl Read + Seek + ?Sized),
    length: u64,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<(crate::encoder::Encoder, crate::frontend::Frontend)> {
    let index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    encoder::load(&index, source, cancel)
}

pub(super) fn tokenizer(
    source: &mut (impl Read + Seek + ?Sized),
    length: u64,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<(crate::tokenizer::Tokenizer, crate::protocol::PromptTokens)> {
    let mut index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    load_tokenizer(&mut index, cancel)
}

#[cfg(not(all(windows, feature = "rust-service")))]
pub(super) fn load_artifacts(
    source: &mut (impl Read + Seek + ?Sized),
    length: u64,
    precision: crate::decoder::CachePrecision,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<(
    crate::tokenizer::Tokenizer,
    crate::protocol::PromptTokens,
    crate::encoder::Encoder,
    crate::frontend::Frontend,
    crate::decoder::Model,
)> {
    let mut index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    let (tokenizer, prompt_tokens) = load_tokenizer(&mut index, cancel)?;
    check_cancellation(cancel)?;
    let (encoder, frontend) = encoder::load(&index, source, cancel)?;
    check_cancellation(cancel)?;
    let decoder = decoder::load(&index, source, precision, cancel)?;
    Ok((tokenizer, prompt_tokens, encoder, frontend, decoder))
}

#[cfg(all(windows, feature = "rust-service"))]
pub(super) fn load_artifacts_mapped(
    mapping: &std::sync::Arc<bonsai_windows_process::MappedFile>,
    precision: crate::decoder::CachePrecision,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<(
    crate::tokenizer::Tokenizer,
    crate::protocol::PromptTokens,
    crate::encoder::Encoder,
    crate::frontend::Frontend,
    crate::decoder::Model,
)> {
    let length = u64::try_from(mapping.len()).map_err(|_| invalid())?;
    let mut cursor = io::Cursor::new(mapping.as_slice());
    let mut index = read_index(&mut cursor, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    let (tokens, merges, eos) = take_tokenizer_inputs(&mut index)?;
    check_cancellation(cancel)?;
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let (tokenizer_res, encoder_res, decoder_res) = std::thread::scope(|scope| {
        let tokenizer_handle =
            scope.spawn(|| crate::tokenizer::Tokenizer::from_tables(tokens, merges, eos));
        let encoder_handle = scope.spawn(|| {
            let mut encoder_cancel = || cancelled.load(std::sync::atomic::Ordering::Acquire);
            encoder::load_mapped(&index, mapping, &mut encoder_cancel)
        });
        let mut decoder_cancel = || {
            if !cancelled.load(std::sync::atomic::Ordering::Acquire) && cancel() {
                cancelled.store(true, std::sync::atomic::Ordering::Release);
            }
            cancelled.load(std::sync::atomic::Ordering::Acquire)
        };
        let decoder_res = decoder::load_mapped(&index, mapping, precision, &mut decoder_cancel);
        let tokenizer_res = tokenizer_handle
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("ASR tokenizer intake thread panicked.")));
        let encoder_res = encoder_handle
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("ASR encoder intake thread panicked.")));
        (tokenizer_res, encoder_res, decoder_res)
    });
    check_cancellation(cancel)?;
    let tokenizer = tokenizer_res?;
    let (encoder, frontend) = encoder_res?;
    let decoder = decoder_res?;
    let prompt_tokens = model::prompt_tokens(&index, &tokenizer)?;
    Ok((tokenizer, prompt_tokens, encoder, frontend, decoder))
}

fn take_tokenizer_inputs(index: &mut AsrGgufIndex) -> io::Result<(Vec<String>, Vec<String>, u32)> {
    if let Some(AsrMetadataValue::Text(pre)) = index.metadata.get("tokenizer.ggml.pre")
        && !matches!(pre.as_str(), "" | "qwen2")
    {
        return Err(invalid());
    }
    let Some(AsrMetadataValue::Strings(tokens)) = index.metadata.remove("tokenizer.ggml.tokens")
    else {
        return Err(invalid());
    };
    let Some(AsrMetadataValue::Strings(merges)) = index.metadata.remove("tokenizer.ggml.merges")
    else {
        return Err(invalid());
    };
    let Some(AsrMetadataValue::Integer { value: eos, .. }) =
        index.metadata.remove("tokenizer.ggml.eos_token_id")
    else {
        return Err(invalid());
    };
    Ok((tokens, merges, u32::try_from(eos).map_err(|_| invalid())?))
}

fn load_tokenizer(
    index: &mut AsrGgufIndex,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<(crate::tokenizer::Tokenizer, crate::protocol::PromptTokens)> {
    let (tokens, merges, eos) = take_tokenizer_inputs(index)?;
    let tokenizer = crate::tokenizer::Tokenizer::from_tables(tokens, merges, eos)?;
    check_cancellation(cancel)?;
    let prompt = model::prompt_tokens(index, &tokenizer)?;
    Ok((tokenizer, prompt))
}

#[cfg(test)]
#[path = "intake_tests.rs"]
mod tests;
