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
    io::{self, Read, Seek, SeekFrom},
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

#[cfg(any(feature = "native-engine", test))]
pub(super) fn validate(source: &mut (impl Read + Seek), length: u64) -> io::Result<()> {
    model::validate(&read_index(source, length, &mut || false)?)
}

fn read_index(
    source: &mut (impl Read + Seek),
    length: u64,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<AsrGgufIndex> {
    read_index_with_budget(source, length, MAX_METADATA, cancel)
}

fn align_up(position: u64, alignment: u64) -> io::Result<u64> {
    position
        .checked_next_multiple_of(alignment)
        .ok_or_else(invalid)
}

fn assert_zero_range(
    source: &mut (impl Read + Seek),
    start: u64,
    mut length: u64,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<()> {
    if length == 0 {
        return Ok(());
    }
    check_cancellation(cancel)?;
    source.seek(SeekFrom::Start(start))?;
    let mut buf = [0_u8; 4096];
    while length > 0 {
        check_cancellation(cancel)?;
        let take = usize::try_from(length.min(4096)).map_err(|_| invalid())?;
        source.read_exact(&mut buf[..take])?;
        if buf[..take].iter().any(|&byte| byte != 0) {
            return Err(invalid());
        }
        length -= u64::try_from(take).map_err(|_| invalid())?;
    }
    Ok(())
}

fn gguf_scalar_width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

struct HeaderCursor<'a, R: Read + Seek> {
    reader: io::BufReader<&'a mut R>,
    pos: u64,
    limit: u64,
}

impl<R: Read + Seek> HeaderCursor<'_, R> {
    fn read_u32(&mut self) -> io::Result<u32> {
        let next = self.pos.checked_add(4).ok_or_else(invalid)?;
        if next > self.limit {
            return Err(invalid());
        }
        let mut buf = [0_u8; 4];
        self.reader.read_exact(&mut buf)?;
        self.pos = next;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        let next = self.pos.checked_add(8).ok_or_else(invalid)?;
        if next > self.limit {
            return Err(invalid());
        }
        let mut buf = [0_u8; 8];
        self.reader.read_exact(&mut buf)?;
        self.pos = next;
        Ok(u64::from_le_bytes(buf))
    }

    fn skip_bytes(&mut self, len: u64) -> io::Result<()> {
        let next = self.pos.checked_add(len).ok_or_else(invalid)?;
        if next > self.limit {
            return Err(invalid());
        }
        let delta = i64::try_from(len).map_err(|_| invalid())?;
        self.reader.seek_relative(delta)?;
        self.pos = next;
        Ok(())
    }

    fn skip_str(&mut self) -> io::Result<()> {
        let len = self.read_u64()?;
        self.skip_bytes(len)
    }
}

fn gguf_descriptors_end(
    source: &mut (impl Read + Seek),
    data_offset: u64,
    alignment: u64,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<u64> {
    check_cancellation(cancel)?;
    source.seek(SeekFrom::Start(0))?;
    let mut cursor = HeaderCursor {
        reader: io::BufReader::new(source),
        pos: 0,
        limit: data_offset,
    };
    cursor.skip_bytes(8)?;
    let tensor_count = cursor.read_u64()?;
    let kv_count = cursor.read_u64()?;
    for _ in 0..kv_count {
        check_cancellation(cancel)?;
        cursor.skip_str()?;
        let kind = cursor.read_u32()?;
        match kind {
            8 => cursor.skip_str()?,
            9 => {
                let elem = cursor.read_u32()?;
                let count = cursor.read_u64()?;
                if elem == 8 {
                    for _ in 0..count {
                        check_cancellation(cancel)?;
                        cursor.skip_str()?;
                    }
                } else {
                    let width = gguf_scalar_width(elem).ok_or_else(invalid)?;
                    let bytes = count.checked_mul(width).ok_or_else(invalid)?;
                    cursor.skip_bytes(bytes)?;
                }
            }
            other => {
                let width = gguf_scalar_width(other).ok_or_else(invalid)?;
                cursor.skip_bytes(width)?;
            }
        }
    }
    for _ in 0..tensor_count {
        check_cancellation(cancel)?;
        cursor.skip_str()?;
        let n_dims = u64::from(cursor.read_u32()?);
        let tail = n_dims
            .checked_mul(8)
            .and_then(|d| d.checked_add(12))
            .ok_or_else(invalid)?;
        cursor.skip_bytes(tail)?;
    }
    let pos = cursor.pos;
    if align_up(pos, alignment)? != data_offset {
        return Err(invalid());
    }
    Ok(pos)
}

fn validate_tight_gguf_layout(
    source: &mut (impl Read + Seek),
    file_bytes: u64,
    parsed: &bonsai_gguf::ParsedIndex,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<()> {
    if parsed.tensors.is_empty() {
        let aligned = align_up(parsed.data_offset, parsed.alignment)?;
        if file_bytes < parsed.data_offset || file_bytes > aligned {
            return Err(invalid());
        }
        return assert_zero_range(
            source,
            parsed.data_offset,
            file_bytes - parsed.data_offset,
            cancel,
        );
    }
    let descriptors_end =
        gguf_descriptors_end(source, parsed.data_offset, parsed.alignment, cancel)?;
    assert_zero_range(
        source,
        descriptors_end,
        parsed.data_offset - descriptors_end,
        cancel,
    )?;
    let mut ranges: Vec<(u64, u64)> = parsed
        .tensors
        .values()
        .map(|tensor| (tensor.offset, tensor.bytes))
        .collect();
    ranges.sort_unstable_by_key(|&(offset, _)| offset);
    if ranges[0].0 != parsed.data_offset {
        return Err(invalid());
    }
    for pair in ranges.windows(2) {
        let prev_end = pair[0].0.checked_add(pair[0].1).ok_or_else(invalid)?;
        let expected_next = align_up(prev_end, parsed.alignment)?;
        if pair[1].0 != expected_next {
            return Err(invalid());
        }
        assert_zero_range(source, prev_end, expected_next - prev_end, cancel)?;
    }
    let last = ranges.last().ok_or_else(invalid)?;
    let last_end = last.0.checked_add(last.1).ok_or_else(invalid)?;
    let aligned_end = align_up(last_end, parsed.alignment)?;
    if file_bytes < last_end || file_bytes > aligned_end {
        return Err(invalid());
    }
    assert_zero_range(source, last_end, file_bytes - last_end, cancel)
}

fn read_index_with_budget(
    source: &mut (impl Read + Seek),
    length: u64,
    budget: usize,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<AsrGgufIndex> {
    let parsed =
        bonsai_gguf::read_index_cancellable(source, length, &asr_index_policy(budget), cancel)
            .map_err(|err| {
                if err.kind() == io::ErrorKind::InvalidData {
                    invalid()
                } else {
                    err
                }
            })?;
    validate_tight_gguf_layout(source, length, &parsed, cancel)?;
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
    source: &mut (impl Read + Seek),
    length: u64,
    precision: crate::decoder::CachePrecision,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<crate::decoder::Model> {
    let index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    decoder::load(&index, source, precision, cancel)
}

pub(super) fn encoder(
    source: &mut (impl Read + Seek),
    length: u64,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<(crate::encoder::Encoder, crate::frontend::Frontend)> {
    let index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    encoder::load(&index, source, cancel)
}

pub(super) fn tokenizer(
    source: &mut (impl Read + Seek),
    length: u64,
    cancel: &mut impl FnMut() -> bool,
) -> io::Result<(crate::tokenizer::Tokenizer, crate::protocol::PromptTokens)> {
    let mut index = read_index(source, length, cancel)?;
    model::validate(&index)?;
    check_cancellation(cancel)?;
    load_tokenizer(&mut index, cancel)
}

#[cfg(not(all(windows, feature = "rust-qualification")))]
pub(super) fn load_artifacts(
    source: &mut (impl Read + Seek),
    length: u64,
    precision: crate::decoder::CachePrecision,
    cancel: &mut impl FnMut() -> bool,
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

#[cfg(all(windows, feature = "rust-qualification"))]
pub(super) fn load_artifacts_mapped(
    mapping: &std::sync::Arc<bonsai_windows_process::MappedFile>,
    precision: crate::decoder::CachePrecision,
    cancel: &mut impl FnMut() -> bool,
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
    cancel: &mut impl FnMut() -> bool,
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
