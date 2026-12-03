//! Bounded GGUF layout, numeric checks and streaming adapter validation.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
};

use super::MultiRankEnvelope;
use crate::{ArtifactError, verification_buffer};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const DEFAULT_GGUF_ALIGNMENT: u32 = 32;
const MAX_GGUF_TENSOR_COUNT: usize = 4_096;
const MAX_GGUF_METADATA_COUNT: usize = 4_096;
const MAX_GGUF_STRING_BYTES: usize = 65_536;
const MAX_GGUF_ARRAY_LEN: usize = 65_536;
const MAX_GGUF_TOTAL_ARRAY_ELEMENTS: usize = 262_144;
const FINITE_SCAN_CHUNK_BYTES: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FactorDtype {
    F32,
    F16,
}

impl FactorDtype {
    const fn from_gguf(kind: u32) -> Result<Self, ArtifactError> {
        match kind {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            _ => Err(ArtifactError::Identity),
        }
    }

    const fn byte_width(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    const fn lock_name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }
}

struct TensorDesc {
    name: String,
    dims: [u64; 2],
    dtype: FactorDtype,
    offset: u64,
    byte_len: u64,
}

#[derive(Default)]
struct PairEntry {
    a: Option<(u64, u64, FactorDtype)>,
    b: Option<(u64, u64, FactorDtype)>,
}

struct BoundedReader<R> {
    reader: R,
    position: u64,
    limit: u64,
    skipped_array_elements: usize,
}

impl<R: Read> BoundedReader<R> {
    const fn new(reader: R, limit: u64) -> Self {
        Self {
            reader,
            position: 0,
            limit,
            skipped_array_elements: 0,
        }
    }

    fn read_into(&mut self, buf: &mut [u8]) -> Result<(), ArtifactError> {
        let len_u64 = u64::try_from(buf.len()).map_err(|_| ArtifactError::Identity)?;
        let next = self
            .position
            .checked_add(len_u64)
            .filter(|&p| p <= self.limit)
            .ok_or(ArtifactError::Identity)?;
        self.reader
            .read_exact(buf)
            .map_err(|_| ArtifactError::Identity)?;
        self.position = next;
        Ok(())
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], ArtifactError> {
        let mut array = [0_u8; N];
        self.read_into(&mut array)?;
        Ok(array)
    }

    fn read_exact_bytes(&mut self, len: usize) -> Result<Vec<u8>, ArtifactError> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| ArtifactError::Identity)?;
        buf.resize(len, 0);
        self.read_into(&mut buf)?;
        Ok(buf)
    }

    fn read_u32(&mut self) -> Result<u32, ArtifactError> {
        self.read_array::<4>().map(u32::from_le_bytes)
    }

    fn read_u64(&mut self) -> Result<u64, ArtifactError> {
        self.read_array::<8>().map(u64::from_le_bytes)
    }

    fn read_f32(&mut self) -> Result<f32, ArtifactError> {
        self.read_array::<4>().map(f32::from_le_bytes)
    }

    fn read_f64(&mut self) -> Result<f64, ArtifactError> {
        self.read_array::<8>().map(f64::from_le_bytes)
    }

    fn read_count(&mut self, maximum: usize) -> Result<usize, ArtifactError> {
        let count = usize::try_from(self.read_u64()?).map_err(|_| ArtifactError::Identity)?;
        if count > maximum {
            return Err(ArtifactError::Identity);
        }
        Ok(count)
    }

    fn read_string(&mut self) -> Result<String, ArtifactError> {
        let len = self.read_count(MAX_GGUF_STRING_BYTES)?;
        let bytes = self.read_exact_bytes(len)?;
        if bytes.contains(&0) {
            return Err(ArtifactError::Identity);
        }
        String::from_utf8(bytes).map_err(|_| ArtifactError::Identity)
    }

    fn skip_value(&mut self, kind: u32, depth: u32) -> Result<(), ArtifactError> {
        if depth > 4 {
            return Err(ArtifactError::Identity);
        }
        let scalar_bytes = match kind {
            0 | 1 => 1,
            7 => {
                let byte = self.read_array::<1>()?[0];
                if byte > 1 {
                    return Err(ArtifactError::Identity);
                }
                return Ok(());
            }
            2 | 3 => 2,
            4 | 5 => 4,
            6 => {
                if !self.read_f32()?.is_finite() {
                    return Err(ArtifactError::Identity);
                }
                return Ok(());
            }
            10 | 11 => 8,
            12 => {
                if !self.read_f64()?.is_finite() {
                    return Err(ArtifactError::Identity);
                }
                return Ok(());
            }
            8 => {
                let _ = self.read_string()?;
                return Ok(());
            }
            9 => {
                let elem_kind = self.read_u32()?;
                if elem_kind == 9 {
                    return Err(ArtifactError::Identity);
                }
                let count = self.read_count(MAX_GGUF_ARRAY_LEN)?;
                self.skipped_array_elements = self
                    .skipped_array_elements
                    .checked_add(count)
                    .filter(|&total| total <= MAX_GGUF_TOTAL_ARRAY_ELEMENTS)
                    .ok_or(ArtifactError::Identity)?;
                for _ in 0..count {
                    self.skip_value(elem_kind, depth + 1)?;
                }
                return Ok(());
            }
            _ => return Err(ArtifactError::Identity),
        };
        let mut scratch = [0_u8; 8];
        self.read_into(&mut scratch[..scalar_bytes])
    }
}

fn hash_locked_file(file: &mut File, expected_len: u64) -> Result<String, ArtifactError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|_| ArtifactError::Identity)?;
    let mut buffer = verification_buffer(expected_len);
    let digest = crate::hash_reader(file, expected_len, &mut buffer, &mut || Ok(()))?;
    file.seek(SeekFrom::Start(0))
        .map_err(|_| ArtifactError::Identity)?;
    Ok(digest)
}

fn validate_target_name(
    base_weight_name: &str,
    envelope: MultiRankEnvelope,
) -> Result<(), ArtifactError> {
    if !base_weight_name.ends_with(".weight") {
        return Err(ArtifactError::Identity);
    }
    if base_weight_name == "token_embd.weight"
        || base_weight_name == "output.weight"
        || base_weight_name == "output_norm.weight"
        || base_weight_name.ends_with(".attn_norm.weight")
        || base_weight_name.ends_with(".post_attention_norm.weight")
        || base_weight_name.ends_with(".ssm_conv1d.weight")
        || base_weight_name.ends_with(".ssm_a.weight")
        || base_weight_name.ends_with(".ssm_dt.weight")
        || base_weight_name.ends_with(".ssm_norm.weight")
        || base_weight_name.ends_with(".ssm_out.weight")
    {
        return Err(ArtifactError::Identity);
    }
    if envelope == MultiRankEnvelope::NpuFriendly
        && (base_weight_name.ends_with(".ffn_gate.weight")
            || base_weight_name.ends_with(".ffn_up.weight"))
    {
        return Err(ArtifactError::Identity);
    }
    Ok(())
}

fn check_f32_finite_slice(bytes: &[u8]) -> Result<(), ArtifactError> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(ArtifactError::Identity);
    }
    let (blocks, tail) = chunks.as_chunks::<64>();
    for block in blocks {
        let mut nonfinite = false;
        for &raw in block {
            nonfinite |= (u32::from_le_bytes(raw) & 0x7f80_0000) == 0x7f80_0000;
        }
        if nonfinite {
            return Err(ArtifactError::Identity);
        }
    }
    for &raw in tail {
        if (u32::from_le_bytes(raw) & 0x7f80_0000) == 0x7f80_0000 {
            return Err(ArtifactError::Identity);
        }
    }
    Ok(())
}

fn check_f16_finite_slice(bytes: &[u8]) -> Result<(), ArtifactError> {
    let (chunks, remainder) = bytes.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(ArtifactError::Identity);
    }
    let (blocks, tail) = chunks.as_chunks::<64>();
    for block in blocks {
        let mut nonfinite = false;
        for &raw in block {
            nonfinite |= (u16::from_le_bytes(raw) & 0x7c00) == 0x7c00;
        }
        if nonfinite {
            return Err(ArtifactError::Identity);
        }
    }
    for &raw in tail {
        if (u16::from_le_bytes(raw) & 0x7c00) == 0x7c00 {
            return Err(ArtifactError::Identity);
        }
    }
    Ok(())
}

fn check_finite_slice(bytes: &[u8], dtype: FactorDtype) -> Result<(), ArtifactError> {
    match dtype {
        FactorDtype::F32 => check_f32_finite_slice(bytes),
        FactorDtype::F16 => check_f16_finite_slice(bytes),
    }
}

fn scan_tensor_finite(
    file: &mut File,
    abs_offset: u64,
    byte_len: u64,
    dtype: FactorDtype,
    scan_buf: &mut [u8],
) -> Result<(), ArtifactError> {
    file.seek(SeekFrom::Start(abs_offset))
        .map_err(|_| ArtifactError::Identity)?;
    let width = dtype.byte_width();
    let max_take = u64::try_from(scan_buf.len())
        .map_err(|_| ArtifactError::Identity)?
        .checked_div(width)
        .and_then(|elements| elements.checked_mul(width))
        .filter(|&bytes| bytes >= width)
        .ok_or(ArtifactError::Identity)?;
    let mut remaining = byte_len;
    while remaining > 0 {
        let take = usize::try_from(remaining.min(max_take)).map_err(|_| ArtifactError::Identity)?;
        file.read_exact(&mut scan_buf[..take])
            .map_err(|_| ArtifactError::Identity)?;
        check_finite_slice(&scan_buf[..take], dtype)?;
        remaining -= u64::try_from(take).map_err(|_| ArtifactError::Identity)?;
    }
    Ok(())
}

pub(super) struct ParsedHeader {
    header_end: u64,
    data_start: u64,
    alignment: u64,
    tensors: Vec<TensorDesc>,
}

pub(super) struct TensorSpan {
    abs_start: u64,
    byte_len: u64,
    dtype: FactorDtype,
}

pub(super) struct ValidatedAdapterPlan {
    pub(super) max_rank: u16,
    pub(super) target_count: usize,
    pub(super) payload_bytes: u64,
    pub(super) uniform_factor_dtype: Option<&'static str>,
    pub(super) spans: Vec<TensorSpan>,
    pub(super) padding_ranges: Vec<(u64, u64)>,
}

pub(super) fn parse_gguf_header<R: Read>(
    reader: R,
    file_len: u64,
) -> Result<ParsedHeader, ArtifactError> {
    let mut reader = BoundedReader::new(reader, file_len);
    let magic = reader.read_array::<4>()?;
    if &magic != GGUF_MAGIC {
        return Err(ArtifactError::Identity);
    }
    if reader.read_u32()? != GGUF_VERSION {
        return Err(ArtifactError::Identity);
    }
    let tensor_count = reader.read_count(MAX_GGUF_TENSOR_COUNT)?;
    if tensor_count == 0 || !tensor_count.is_multiple_of(2) {
        return Err(ArtifactError::Identity);
    }
    let kv_count = reader.read_count(MAX_GGUF_METADATA_COUNT)?;

    let mut seen_keys = BTreeSet::new();
    let mut general_type: Option<String> = None;
    let mut adapter_type: Option<String> = None;
    let mut primary_alpha: Option<f32> = None;
    let mut legacy_alpha: Option<f32> = None;
    let mut alt_alpha: Option<f32> = None;
    let mut alignment: Option<u32> = None;

    #[derive(Clone, Copy)]
    enum KnownMetaKey {
        GeneralType,
        AdapterType,
        PrimaryAlpha,
        LegacyAlpha,
        AltAlpha,
        Alignment,
    }

    for _ in 0..kv_count {
        let key = reader.read_string()?;
        let known_key = match key.as_str() {
            "general.type" => Some(KnownMetaKey::GeneralType),
            "adapter.type" => Some(KnownMetaKey::AdapterType),
            "adapter.lora.alpha" => Some(KnownMetaKey::PrimaryAlpha),
            "adapter.lora_alpha" => Some(KnownMetaKey::LegacyAlpha),
            "lora.alpha" => Some(KnownMetaKey::AltAlpha),
            "general.alignment" => Some(KnownMetaKey::Alignment),
            _ => None,
        };
        if key.is_empty() || key.starts_with("tokenizer.") || !seen_keys.insert(key) {
            return Err(ArtifactError::Identity);
        }
        let kind = reader.read_u32()?;
        match (known_key, kind) {
            (Some(KnownMetaKey::GeneralType), 8) => general_type = Some(reader.read_string()?),
            (Some(KnownMetaKey::AdapterType), 8) => adapter_type = Some(reader.read_string()?),
            (Some(KnownMetaKey::PrimaryAlpha), 6) => primary_alpha = Some(reader.read_f32()?),
            (Some(KnownMetaKey::LegacyAlpha), 6) => legacy_alpha = Some(reader.read_f32()?),
            (Some(KnownMetaKey::AltAlpha), 6) => alt_alpha = Some(reader.read_f32()?),
            (Some(KnownMetaKey::Alignment), 4) => alignment = Some(reader.read_u32()?),
            (Some(_), _) => return Err(ArtifactError::Identity),
            (None, _) => reader.skip_value(kind, 0)?,
        }
    }

    if general_type.as_deref() != Some("adapter") || adapter_type.as_deref() != Some("lora") {
        return Err(ArtifactError::Identity);
    }

    let resolved_alpha = primary_alpha
        .or(legacy_alpha)
        .ok_or(ArtifactError::Identity)?;
    if !resolved_alpha.is_finite() || resolved_alpha <= 0.0 {
        return Err(ArtifactError::Identity);
    }
    for extra in [legacy_alpha, alt_alpha].into_iter().flatten() {
        if !extra.is_finite() || extra <= 0.0 || extra.to_bits() != resolved_alpha.to_bits() {
            return Err(ArtifactError::Identity);
        }
    }

    let align_u32 = alignment.unwrap_or(DEFAULT_GGUF_ALIGNMENT);
    if !align_u32.is_power_of_two() || !(1..=4_096).contains(&align_u32) {
        return Err(ArtifactError::Identity);
    }
    let align_u64 = u64::from(align_u32);

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = reader.read_string()?;
        if name.is_empty() {
            return Err(ArtifactError::Identity);
        }
        if reader.read_u32()? != 2 {
            return Err(ArtifactError::Identity);
        }
        let dim0 = reader.read_u64()?;
        let dim1 = reader.read_u64()?;
        if dim0 == 0 || dim1 == 0 {
            return Err(ArtifactError::Identity);
        }
        let dtype = FactorDtype::from_gguf(reader.read_u32()?)?;
        let offset = reader.read_u64()?;
        if !offset.is_multiple_of(align_u64) {
            return Err(ArtifactError::Identity);
        }
        let elems = dim0.checked_mul(dim1).ok_or(ArtifactError::Identity)?;
        let byte_len = elems
            .checked_mul(dtype.byte_width())
            .ok_or(ArtifactError::Identity)?;
        tensors.push(TensorDesc {
            name,
            dims: [dim0, dim1],
            dtype,
            offset,
            byte_len,
        });
    }
    let mut seen_tensors = BTreeSet::new();
    for tensor in &tensors {
        if !seen_tensors.insert(tensor.name.as_str()) {
            return Err(ArtifactError::Identity);
        }
    }

    let header_end = reader.position;
    let rem = header_end % align_u64;
    let pad = if rem == 0 { 0 } else { align_u64 - rem };
    let data_start = header_end
        .checked_add(pad)
        .filter(|&start| start <= file_len)
        .ok_or(ArtifactError::Identity)?;

    Ok(ParsedHeader {
        header_end,
        data_start,
        alignment: align_u64,
        tensors,
    })
}

pub(super) fn validate_header_and_pairs(
    parsed: &ParsedHeader,
    file_len: u64,
    max_rank_limit: u16,
    envelope: MultiRankEnvelope,
) -> Result<ValidatedAdapterPlan, ArtifactError> {
    let mut pairs: BTreeMap<&str, PairEntry> = BTreeMap::new();
    let mut payload_bytes = 0_u64;
    let mut spans = Vec::with_capacity(parsed.tensors.len());

    for tensor in &parsed.tensors {
        let abs_start = parsed
            .data_start
            .checked_add(tensor.offset)
            .ok_or(ArtifactError::Identity)?;
        abs_start
            .checked_add(tensor.byte_len)
            .filter(|&end| end <= file_len)
            .ok_or(ArtifactError::Identity)?;
        payload_bytes = payload_bytes
            .checked_add(tensor.byte_len)
            .ok_or(ArtifactError::Identity)?;

        let (base_name, is_a) = if let Some(name) = tensor.name.strip_suffix(".lora_a") {
            (name, true)
        } else if let Some(name) = tensor.name.strip_suffix(".lora_b") {
            (name, false)
        } else {
            return Err(ArtifactError::Identity);
        };
        validate_target_name(base_name, envelope)?;
        let entry = pairs.entry(base_name).or_default();
        let slot = if is_a { &mut entry.a } else { &mut entry.b };
        if slot.is_some() {
            return Err(ArtifactError::Identity);
        }
        *slot = Some((tensor.dims[0], tensor.dims[1], tensor.dtype));
        spans.push(TensorSpan {
            abs_start,
            byte_len: tensor.byte_len,
            dtype: tensor.dtype,
        });
    }

    if pairs.is_empty() || spans.is_empty() {
        return Err(ArtifactError::Identity);
    }

    let mut max_rank = 0_u16;
    for entry in pairs.values() {
        let (Some((_, a_rank, a_dtype)), Some((b_rank, _, b_dtype))) = (entry.a, entry.b) else {
            return Err(ArtifactError::Identity);
        };
        if a_dtype != b_dtype || a_rank != b_rank {
            return Err(ArtifactError::Identity);
        }
        let rank_u16 = u16::try_from(a_rank).map_err(|_| ArtifactError::Identity)?;
        if rank_u16 == 0 || rank_u16 > max_rank_limit {
            return Err(ArtifactError::Identity);
        }
        max_rank = max_rank.max(rank_u16);
    }

    spans.sort_unstable_by_key(|span| span.abs_start);
    if spans[0].abs_start != parsed.data_start {
        return Err(ArtifactError::Identity);
    }
    let mut padding_ranges = Vec::new();
    if parsed.data_start > parsed.header_end {
        padding_ranges.push((parsed.header_end, parsed.data_start - parsed.header_end));
    }
    for pair in spans.windows(2) {
        let prev = &pair[0];
        let next = &pair[1];
        let prev_end = prev
            .abs_start
            .checked_add(prev.byte_len)
            .ok_or(ArtifactError::Identity)?;
        if next.abs_start < prev_end {
            return Err(ArtifactError::Identity);
        }
        let expected_next = prev_end
            .checked_next_multiple_of(parsed.alignment)
            .ok_or(ArtifactError::Identity)?;
        if next.abs_start != expected_next {
            return Err(ArtifactError::Identity);
        }
        if expected_next > prev_end {
            padding_ranges.push((prev_end, expected_next - prev_end));
        }
    }
    let last = spans.last().ok_or(ArtifactError::Identity)?;
    let last_end = last
        .abs_start
        .checked_add(last.byte_len)
        .ok_or(ArtifactError::Identity)?;
    let aligned_file_end = last_end
        .checked_next_multiple_of(parsed.alignment)
        .ok_or(ArtifactError::Identity)?;
    if file_len < last_end || file_len > aligned_file_end {
        return Err(ArtifactError::Identity);
    }
    if file_len > last_end {
        padding_ranges.push((last_end, file_len - last_end));
    }

    let first_dtype = spans[0].dtype;
    let uniform_factor_dtype = spans
        .iter()
        .all(|span| span.dtype == first_dtype)
        .then(|| first_dtype.lock_name());
    Ok(ValidatedAdapterPlan {
        max_rank,
        target_count: pairs.len(),
        payload_bytes,
        uniform_factor_dtype,
        spans,
        padding_ranges,
    })
}

#[cfg(windows)]
pub(super) fn verify_mapped_padding_zeros(
    bytes: &[u8],
    padding_ranges: &[(u64, u64)],
) -> Result<(), ArtifactError> {
    for &(abs_start, len) in padding_ranges {
        let start = usize::try_from(abs_start).map_err(|_| ArtifactError::Identity)?;
        let len_usize = usize::try_from(len).map_err(|_| ArtifactError::Identity)?;
        let end = start
            .checked_add(len_usize)
            .ok_or(ArtifactError::Identity)?;
        let slice = bytes.get(start..end).ok_or(ArtifactError::Identity)?;
        if slice.iter().any(|&b| b != 0) {
            return Err(ArtifactError::Identity);
        }
    }
    Ok(())
}

pub(super) fn verify_stream_padding_zeros(
    file: &mut File,
    padding_ranges: &[(u64, u64)],
    scan_buf: &mut [u8],
) -> Result<(), ArtifactError> {
    let max_take = u64::try_from(scan_buf.len()).map_err(|_| ArtifactError::Identity)?;
    if max_take == 0 {
        return Err(ArtifactError::Identity);
    }
    for &(abs_start, mut remaining) in padding_ranges {
        file.seek(SeekFrom::Start(abs_start))
            .map_err(|_| ArtifactError::Identity)?;
        while remaining > 0 {
            let take =
                usize::try_from(remaining.min(max_take)).map_err(|_| ArtifactError::Identity)?;
            file.read_exact(&mut scan_buf[..take])
                .map_err(|_| ArtifactError::Identity)?;
            if scan_buf[..take].iter().any(|&b| b != 0) {
                return Err(ArtifactError::Identity);
            }
            remaining -= u64::try_from(take).map_err(|_| ArtifactError::Identity)?;
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(super) fn scan_mapped_spans_finite(
    bytes: &[u8],
    spans: &[TensorSpan],
) -> Result<(), ArtifactError> {
    for span in spans {
        let start = usize::try_from(span.abs_start).map_err(|_| ArtifactError::Identity)?;
        let len = usize::try_from(span.byte_len).map_err(|_| ArtifactError::Identity)?;
        let end = start.checked_add(len).ok_or(ArtifactError::Identity)?;
        let slice = bytes.get(start..end).ok_or(ArtifactError::Identity)?;
        check_finite_slice(slice, span.dtype)?;
    }
    Ok(())
}

pub(super) fn validate_locked_file_stream(
    file: &mut File,
    file_len: u64,
    max_rank_limit: u16,
    envelope: MultiRankEnvelope,
) -> Result<ValidatedAdapterPlan, ArtifactError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|_| ArtifactError::Identity)?;
    let parsed = parse_gguf_header(BufReader::new(&mut *file), file_len)?;
    let plan = validate_header_and_pairs(&parsed, file_len, max_rank_limit, envelope)?;
    let max_span = plan
        .spans
        .iter()
        .map(|span| span.byte_len)
        .max()
        .unwrap_or(0);
    let buf_len = FINITE_SCAN_CHUNK_BYTES
        .min(usize::try_from(max_span).unwrap_or(FINITE_SCAN_CHUNK_BYTES))
        .max(4);
    let mut scan_buf = vec![0_u8; buf_len];
    for span in &plan.spans {
        scan_tensor_finite(
            file,
            span.abs_start,
            span.byte_len,
            span.dtype,
            &mut scan_buf,
        )?;
    }
    verify_stream_padding_zeros(file, &plan.padding_ranges, &mut scan_buf)?;
    Ok(plan)
}

pub(super) fn verify_locked_file_stream(
    file: &mut File,
    file_len: u64,
    max_rank_limit: u16,
    envelope: MultiRankEnvelope,
) -> Result<(String, ValidatedAdapterPlan), ArtifactError> {
    let plan = validate_locked_file_stream(file, file_len, max_rank_limit, envelope)?;
    let sha256 = hash_locked_file(file, file_len)?;
    Ok((sha256, plan))
}
