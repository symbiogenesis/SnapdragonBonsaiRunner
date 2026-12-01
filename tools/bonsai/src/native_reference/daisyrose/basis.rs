//! Static writer-basis, Hadamard/sign boundary, and lineage checks for DaisyRose PQ2.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read as _, Seek as _, SeekFrom};
use std::path::Path;

use serde_json::{Map, Value, json};

use super::super::formats::Reader as SliceReader;
use super::super::{decode, half, integer, path, require, text};
use super::configured_scale;
use super::provenance::{self, DonorProvenanceRequest};
use crate::identity::hash_reader_checked;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
pub(super) const MAX_ADAPTER_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_TENSOR_COUNT: u64 = 8_192;
const MAX_METADATA_COUNT: u64 = 512;
const MAX_KEY_BYTES: u64 = 4_096;
const MAX_STRING_BYTES: u64 = 65_536;
const MAX_SKIP_ARRAY_LEN: u64 = 2_097_152;
const MAX_SIGN_WIDTH: usize = 65_536;
const MAX_HADAMARD_BLOCK: usize = 65_536;
const DEFAULT_ALIGNMENT: u64 = 32;
const ADAPTER_ALIGNMENT: u64 = 32;
const BASIS_ROUNDTRIP_TOLERANCE: f64 = 1e-10;
const F16_FINITE_LIMIT: f64 = 65_520.0;

const FAMILIES: [&str; 5] = ["ffn_down", "attn_q", "attn_k", "attn_v", "attn_output"];
const PRISM_BOUNDARY_CONTRACT: &str = "Prism applies input-side Hadamard/sign transforms only into projection scratch for quantized base weights; MultiRankAdapter::linear and MultiRankAdapter::linear_tokens consume unrotated original-basis activations and add unrotated outputs for all five NPU-friendly families (ffn_down, attn_q, attn_k, attn_v, attn_output), none of which use inverse output transforms.";

pub(super) struct TargetExpectation {
    pub(super) name: String,
    pub(super) family: &'static str,
    pub(super) in_features: usize,
    pub(super) out_features: usize,
}

pub(super) struct LockSpec {
    pub(super) model_bytes: u64,
    pub(super) model_sha256: String,
    pub(super) adapter_bytes: u64,
    pub(super) adapter_sha256: String,
    pub(super) adapter_max_rank: usize,
    pub(super) configured_scale: f32,
    pub(super) configured_scale_bits: String,
    pub(super) targets: Vec<TargetExpectation>,
}

struct StreamGguf {
    reader: BufReader<File>,
    bytes_read: u64,
}

impl StreamGguf {
    fn new(file: File) -> Self {
        Self {
            reader: BufReader::new(file),
            bytes_read: 0,
        }
    }

    fn charge(&mut self, len: u64) -> crate::Result<()> {
        let next = self
            .bytes_read
            .checked_add(len)
            .filter(|&total| total <= MAX_HEADER_BYTES)
            .ok_or("Base GGUF header exceeds 64 MiB bound")?;
        self.bytes_read = next;
        Ok(())
    }

    fn read_exact_array<const N: usize>(&mut self) -> crate::Result<[u8; N]> {
        self.charge(u64::try_from(N).map_err(|e| e.to_string())?)?;
        let mut buf = [0_u8; N];
        self.reader
            .read_exact(&mut buf)
            .map_err(|e| e.to_string())?;
        Ok(buf)
    }

    fn skip_exact(&mut self, len: u64) -> crate::Result<()> {
        self.charge(len)?;
        let copied = std::io::copy(&mut self.reader.by_ref().take(len), &mut std::io::sink())
            .map_err(|e| e.to_string())?;
        require(copied == len, "Truncated GGUF header payload")
    }

    fn read_u8(&mut self) -> crate::Result<u8> {
        Ok(self.read_exact_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> crate::Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact_array::<2>()?))
    }

    fn read_u32(&mut self) -> crate::Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_u64(&mut self) -> crate::Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_i64_scalar(&mut self, kind: u32) -> crate::Result<i64> {
        match kind {
            0 => Ok(i64::from(self.read_u8()?)),
            1 => Ok(i64::from(i8::from_le_bytes(self.read_exact_array::<1>()?))),
            2 => Ok(i64::from(self.read_u16()?)),
            3 => Ok(i64::from(i16::from_le_bytes(self.read_exact_array::<2>()?))),
            4 => Ok(i64::from(self.read_u32()?)),
            5 => Ok(i64::from(i32::from_le_bytes(self.read_exact_array::<4>()?))),
            10 => i64::try_from(self.read_u64()?).map_err(|_| "GGUF integer overflow".into()),
            11 => Ok(i64::from_le_bytes(self.read_exact_array::<8>()?)),
            _ => Err("Expected GGUF integer metadata value".into()),
        }
    }

    fn read_u64_scalar(&mut self, kind: u32) -> crate::Result<u64> {
        let signed = self.read_i64_scalar(kind)?;
        u64::try_from(signed).map_err(|_| "GGUF unsigned integer cannot be negative".into())
    }

    fn read_bool(&mut self, kind: u32) -> crate::Result<bool> {
        require(kind == 7, "Expected GGUF boolean metadata value")?;
        let byte = self.read_u8()?;
        require(byte <= 1, "Invalid GGUF boolean byte")?;
        Ok(byte != 0)
    }

    fn read_string(&mut self, limit: u64) -> crate::Result<String> {
        let len = self.read_u64()?;
        require(len <= limit, "GGUF string exceeds byte bound")?;
        self.charge(len)?;
        let len_usize = usize::try_from(len).map_err(|e| e.to_string())?;
        let mut buf = vec![0_u8; len_usize];
        self.reader
            .read_exact(&mut buf)
            .map_err(|e| e.to_string())?;
        String::from_utf8(buf).map_err(|e| e.to_string())
    }

    fn skip_value(&mut self, kind: u32, depth: u32) -> crate::Result<()> {
        require(depth <= 2, "GGUF metadata nesting exceeds bound")?;
        if let Some(width) = scalar_width(kind) {
            return self.skip_exact(width);
        }
        match kind {
            7 => {
                let b = self.read_u8()?;
                require(b <= 1, "Invalid GGUF boolean byte")
            }
            8 => {
                let len = self.read_u64()?;
                require(len <= MAX_STRING_BYTES, "Skipped GGUF string exceeds bound")?;
                self.skip_exact(len)
            }
            9 => {
                let elem = self.read_u32()?;
                let count = self.read_u64()?;
                require(count <= MAX_SKIP_ARRAY_LEN, "GGUF array exceeds skip bound")?;
                if let Some(width) = scalar_width(elem) {
                    let bytes = count
                        .checked_mul(width)
                        .ok_or("GGUF array byte extent overflow")?;
                    return self.skip_exact(bytes);
                }
                for _ in 0..count {
                    self.skip_value(elem, depth + 1)?;
                }
                Ok(())
            }
            _ => Err("Unsupported GGUF metadata type".into()),
        }
    }
}

const fn scalar_width(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

struct HadamardContract {
    version: u64,
    tied_output: bool,
    block_size: usize,
    transform: String,
    axis: String,
    sign_mode: String,
    sign_widths: Vec<usize>,
    signs_by_width: BTreeMap<usize, Vec<f64>>,
    weight_names: BTreeSet<String>,
    inverse_weight_names: BTreeSet<String>,
    gdn_v_grouped: bool,
}

#[derive(Default)]
struct RawHadamardFields {
    architecture: Option<String>,
    alignment: Option<u64>,
    version: Option<u64>,
    tied_output: Option<bool>,
    block_size: Option<u64>,
    transform: Option<String>,
    axis: Option<String>,
    sign_mode: Option<String>,
    sign_widths: Option<Vec<usize>>,
    sign_values: Option<Vec<f64>>,
    weight_names: Option<Vec<String>>,
    inverse_weight_names: Option<Vec<String>>,
    gdn_v_grouped: Option<bool>,
}

impl RawHadamardFields {
    fn read_entry(&mut self, stream: &mut StreamGguf, key: &str, kind: u32) -> crate::Result<()> {
        match key {
            "general.architecture" => {
                require(kind == 8, "general.architecture must be a GGUF string")?;
                self.architecture = Some(stream.read_string(MAX_KEY_BYTES)?);
            }
            "general.alignment" => self.alignment = Some(stream.read_u64_scalar(kind)?),
            "prism.hadamard.version" => self.version = Some(stream.read_u64_scalar(kind)?),
            "prism.hadamard.tied_output" => self.tied_output = Some(stream.read_bool(kind)?),
            "prism.hadamard.block_size" => self.block_size = Some(stream.read_u64_scalar(kind)?),
            "prism.hadamard.transform" => {
                require(kind == 8, "prism.hadamard.transform must be a string")?;
                self.transform = Some(stream.read_string(MAX_KEY_BYTES)?);
            }
            "prism.hadamard.axis" => {
                require(kind == 8, "prism.hadamard.axis must be a string")?;
                self.axis = Some(stream.read_string(MAX_KEY_BYTES)?);
            }
            "prism.hadamard.sign_mode" => {
                require(kind == 8, "prism.hadamard.sign_mode must be a string")?;
                self.sign_mode = Some(stream.read_string(MAX_KEY_BYTES)?);
            }
            "prism.hadamard.sign_widths" => self.sign_widths = Some(read_widths(stream, kind)?),
            "prism.hadamard.sign_values" => self.sign_values = Some(read_signs(stream, kind)?),
            "prism.hadamard.weight_names" => {
                self.weight_names = Some(read_name_array(stream, kind, 4_096)?);
            }
            "prism.hadamard.inverse_weight_names" => {
                self.inverse_weight_names = Some(read_name_array(stream, kind, 4_096)?);
            }
            "prism.hadamard.gdn_v_grouped" => self.gdn_v_grouped = Some(stream.read_bool(kind)?),
            _ => stream.skip_value(kind, 0)?,
        }
        Ok(())
    }

    fn build_contract(self) -> crate::Result<(u64, HadamardContract)> {
        require(
            self.architecture.as_deref() == Some("qwen35"),
            "Base model general.architecture must be qwen35",
        )?;
        let alignment = self.alignment.unwrap_or(DEFAULT_ALIGNMENT);
        require(
            alignment.is_power_of_two() && (1..=4_096).contains(&alignment),
            "Invalid base GGUF general.alignment",
        )?;
        let version = self
            .version
            .ok_or("Base model is missing prism.hadamard.version")?;
        let tied_output = self.tied_output.unwrap_or(false);
        require(
            matches!(version, 1 | 2) && (version == 2) == tied_output,
            "Invalid prism.hadamard.version or tied_output pairing",
        )?;
        let block_u64 = self
            .block_size
            .ok_or("Base model is missing prism.hadamard.block_size")?;
        let block_size = usize::try_from(block_u64).map_err(|e| e.to_string())?;
        require(
            block_size.is_power_of_two() && (1..=MAX_HADAMARD_BLOCK).contains(&block_size),
            "Invalid prism.hadamard.block_size",
        )?;
        let transform = self
            .transform
            .ok_or("Base model is missing prism.hadamard.transform")?;
        let axis = self
            .axis
            .ok_or("Base model is missing prism.hadamard.axis")?;
        require(
            transform == "normalized-sylvester-walsh-hadamard" && axis == "input-last-dimension",
            "Unsupported prism.hadamard transform or axis",
        )?;
        let sign_mode = self
            .sign_mode
            .ok_or("Base model is missing prism.hadamard.sign_mode")?;
        let (sign_widths, signs_by_width) =
            parse_sign_map(&sign_mode, block_size, self.sign_widths, self.sign_values)?;
        let weight_vec = self
            .weight_names
            .ok_or("Base model is missing prism.hadamard.weight_names")?;
        let weight_names = unique_name_set(weight_vec, "prism.hadamard.weight_names")?;
        require(
            !weight_names.is_empty() || tied_output,
            "prism.hadamard.weight_names must not be empty",
        )?;
        let inverse_weight_names = match self.inverse_weight_names {
            Some(names) => unique_name_set(names, "prism.hadamard.inverse_weight_names")?,
            None => BTreeSet::new(),
        };
        Ok((
            alignment,
            HadamardContract {
                version,
                tied_output,
                block_size,
                transform,
                axis,
                sign_mode,
                sign_widths,
                signs_by_width,
                weight_names,
                inverse_weight_names,
                gdn_v_grouped: self.gdn_v_grouped.unwrap_or(false),
            },
        ))
    }
}

fn read_widths(stream: &mut StreamGguf, kind: u32) -> crate::Result<Vec<usize>> {
    require(kind == 9, "prism.hadamard.sign_widths must be an array")?;
    let elem = stream.read_u32()?;
    let count = stream.read_u64()?;
    require(
        (1..=64).contains(&count),
        "prism.hadamard.sign_widths count out of bounds",
    )?;
    let mut widths = Vec::with_capacity(usize::try_from(count).map_err(|e| e.to_string())?);
    for _ in 0..count {
        let width = usize::try_from(stream.read_u64_scalar(elem)?).map_err(|e| e.to_string())?;
        widths.push(width);
    }
    Ok(widths)
}

fn read_signs(stream: &mut StreamGguf, kind: u32) -> crate::Result<Vec<f64>> {
    require(kind == 9, "prism.hadamard.sign_values must be an array")?;
    let elem = stream.read_u32()?;
    let count = stream.read_u64()?;
    require(
        count <= 262_144,
        "prism.hadamard.sign_values exceeds element bound",
    )?;
    let mut signs = Vec::with_capacity(usize::try_from(count).map_err(|e| e.to_string())?);
    for _ in 0..count {
        let val = stream.read_i64_scalar(elem)?;
        match val {
            -1 => signs.push(-1.0),
            1 => signs.push(1.0),
            _ => return Err("prism.hadamard.sign_values entries must be +1 or -1".into()),
        }
    }
    Ok(signs)
}

fn read_name_array(stream: &mut StreamGguf, kind: u32, max_len: u64) -> crate::Result<Vec<String>> {
    require(kind == 9, "Expected GGUF string array")?;
    let elem = stream.read_u32()?;
    let count = stream.read_u64()?;
    require(
        elem == 8 && count <= max_len,
        "GGUF string array type or length invalid",
    )?;
    let mut out = Vec::with_capacity(usize::try_from(count).map_err(|e| e.to_string())?);
    for _ in 0..count {
        out.push(stream.read_string(MAX_KEY_BYTES)?);
    }
    Ok(out)
}

fn unique_name_set(names: Vec<String>, label: &str) -> crate::Result<BTreeSet<String>> {
    let mut set = BTreeSet::new();
    for name in names {
        if !set.insert(name) {
            return Err(format!("Duplicate entry in {label}"));
        }
    }
    Ok(set)
}

fn parse_sign_map(
    sign_mode: &str,
    block_size: usize,
    widths: Option<Vec<usize>>,
    values: Option<Vec<f64>>,
) -> crate::Result<(Vec<usize>, BTreeMap<usize, Vec<f64>>)> {
    match sign_mode {
        "identity" => Ok((Vec::new(), BTreeMap::new())),
        "explicit" => {
            let widths = widths.ok_or("Missing prism.hadamard.sign_widths")?;
            let values = values.ok_or("Missing prism.hadamard.sign_values")?;
            let mut offset = 0_usize;
            let mut map = BTreeMap::new();
            for &width in &widths {
                let end = offset
                    .checked_add(width)
                    .ok_or("Hadamard sign_widths length overflow")?;
                require(
                    width > 0
                        && width <= MAX_SIGN_WIDTH
                        && width.is_multiple_of(block_size)
                        && end <= values.len(),
                    "Invalid prism.hadamard.sign_widths entry",
                )?;
                let prev = map.insert(width, values[offset..end].to_vec());
                require(prev.is_none(), "Duplicate prism.hadamard.sign_widths entry")?;
                offset = end;
            }
            require(
                offset == values.len(),
                "prism.hadamard.sign_values length disagrees with sign_widths",
            )?;
            Ok((widths, map))
        }
        _ => Err("Unsupported prism.hadamard.sign_mode".into()),
    }
}

struct BaseModelHeader {
    contract: HadamardContract,
    tensor_dims: BTreeMap<String, Vec<usize>>,
}

fn inspect_base_model(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> crate::Result<BaseModelHeader> {
    let mut file = crate::bounded_input::open_regular_file(path)?;
    let _ = hash_reader_checked(
        &mut file,
        Some(expected_bytes),
        Some(expected_sha256),
        &mut crate::startup_cancel::checkpoint,
    )?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut stream = StreamGguf::new(file);
    let magic = stream.read_exact_array::<4>()?;
    let version = stream.read_u32()?;
    require(
        &magic == b"GGUF" && version == 3,
        "Base model is not GGUF v3",
    )?;
    let tensor_count = stream.read_u64()?;
    let metadata_count = stream.read_u64()?;
    require(
        tensor_count <= MAX_TENSOR_COUNT && metadata_count <= MAX_METADATA_COUNT,
        "Base GGUF header inventory exceeds bound",
    )?;
    let mut seen_keys = BTreeSet::new();
    let mut fields = RawHadamardFields::default();
    for _ in 0..metadata_count {
        crate::startup_cancel::checkpoint()?;
        let key = stream.read_string(MAX_KEY_BYTES)?;
        require(
            seen_keys.insert(key.clone()),
            "Duplicate base GGUF metadata key",
        )?;
        let kind = stream.read_u32()?;
        fields.read_entry(&mut stream, &key, kind)?;
    }
    let (alignment, contract) = fields.build_contract()?;
    let mut tensor_dims = BTreeMap::new();
    let mut max_offset = 0_u64;
    for _ in 0..tensor_count {
        let name = stream.read_string(MAX_KEY_BYTES)?;
        let n_dims = stream.read_u32()?;
        require((1..=4).contains(&n_dims), "Invalid base GGUF tensor rank")?;
        let mut dims = Vec::with_capacity(usize::try_from(n_dims).map_err(|e| e.to_string())?);
        for _ in 0..n_dims {
            dims.push(usize::try_from(stream.read_u64()?).map_err(|e| e.to_string())?);
        }
        let _ggml_type = stream.read_u32()?;
        let offset = stream.read_u64()?;
        require(
            offset.is_multiple_of(alignment),
            "Misaligned base GGUF tensor offset",
        )?;
        max_offset = max_offset.max(offset);
        require(
            tensor_dims.insert(name, dims).is_none(),
            "Duplicate base GGUF tensor name",
        )?;
    }
    let data_start = stream
        .bytes_read
        .checked_next_multiple_of(alignment)
        .ok_or("Base GGUF alignment overflow")?;
    require(
        data_start
            .checked_add(max_offset)
            .is_some_and(|end| end <= expected_bytes),
        "Base GGUF tensor offset exceeds file extent",
    )?;
    Ok(BaseModelHeader {
        contract,
        tensor_dims,
    })
}

struct AdapterPair {
    rank: usize,
    in_features: usize,
    out_features: usize,
    a_rows_f64: Vec<f64>,
    b_rows_f64: Vec<f64>,
}

struct ParsedAdapter {
    alpha: f32,
    lineage: Map<String, Value>,
    pairs: BTreeMap<String, AdapterPair>,
}

struct RawAdapterTensor {
    dims: [usize; 2],
    kind: u32,
    offset: u64,
}

fn read_adapter_bytes(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> crate::Result<Vec<u8>> {
    require(
        expected_bytes > 0 && expected_bytes <= MAX_ADAPTER_BYTES,
        "Adapter byte count out of bounds",
    )?;
    let mut file = crate::bounded_input::open_regular_file(path)?;
    let _ = hash_reader_checked(
        &mut file,
        Some(expected_bytes),
        Some(expected_sha256),
        &mut crate::startup_cancel::checkpoint,
    )?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let capacity = usize::try_from(expected_bytes).map_err(|e| e.to_string())?;
    let mut bytes = Vec::with_capacity(capacity);
    file.take(expected_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    require(
        u64::try_from(bytes.len()).ok() == Some(expected_bytes),
        "Adapter file length changed after verification",
    )?;
    Ok(bytes)
}

fn read_slice_string(reader: &mut SliceReader<'_>) -> crate::Result<String> {
    let count = reader.u64()?;
    require(count <= MAX_KEY_BYTES, "Oversized adapter GGUF text")?;
    let len = usize::try_from(count).map_err(|e| e.to_string())?;
    String::from_utf8(reader.take(len)?.to_vec()).map_err(|e| e.to_string())
}

enum AdapterMetaValue {
    Json(Value),
    F32(f32),
}

impl AdapterMetaValue {
    fn to_json(&self) -> Value {
        match self {
            Self::Json(v) => v.clone(),
            Self::F32(v) => Value::from(*v),
        }
    }
}

fn read_slice_metadata(
    reader: &mut SliceReader<'_>,
    kind: u32,
    depth: u32,
) -> crate::Result<AdapterMetaValue> {
    require(depth <= 2, "Adapter GGUF metadata nesting exceeds bound")?;
    Ok(match kind {
        0 => AdapterMetaValue::Json(u64::from(reader.take(1)?[0]).into()),
        1 => AdapterMetaValue::Json(i64::from(i8::from_le_bytes([reader.take(1)?[0]])).into()),
        2 => AdapterMetaValue::Json(
            u64::from(u16::from_le_bytes(
                reader.take(2)?.try_into().map_err(|_| "truncated u16")?,
            ))
            .into(),
        ),
        3 => AdapterMetaValue::Json(
            i64::from(i16::from_le_bytes(
                reader.take(2)?.try_into().map_err(|_| "truncated i16")?,
            ))
            .into(),
        ),
        4 => AdapterMetaValue::Json(u64::from(reader.u32()?).into()),
        5 => AdapterMetaValue::Json(
            i64::from(i32::from_le_bytes(
                reader.take(4)?.try_into().map_err(|_| "truncated i32")?,
            ))
            .into(),
        ),
        6 => {
            let value = f32::from_bits(reader.u32()?);
            require(value.is_finite(), "Nonfinite adapter GGUF f32 metadata")?;
            AdapterMetaValue::F32(value)
        }
        7 => {
            let value = reader.take(1)?[0];
            require(value <= 1, "Invalid adapter GGUF bool")?;
            AdapterMetaValue::Json((value != 0).into())
        }
        8 => AdapterMetaValue::Json(read_slice_string(reader)?.into()),
        9 => {
            let elem = reader.u32()?;
            let count = reader.u64()?;
            require(count <= 65_536, "Adapter GGUF array exceeds bound")?;
            let mut values = Vec::with_capacity(usize::try_from(count).map_err(|e| e.to_string())?);
            for _ in 0..count {
                values.push(read_slice_metadata(reader, elem, depth + 1)?.to_json());
            }
            AdapterMetaValue::Json(values.into())
        }
        10 => AdapterMetaValue::Json(reader.u64()?.into()),
        11 => AdapterMetaValue::Json(
            i64::from_le_bytes(reader.take(8)?.try_into().map_err(|_| "truncated i64")?).into(),
        ),
        12 => {
            let value = f64::from_bits(reader.u64()?);
            require(value.is_finite(), "Nonfinite adapter GGUF f64 metadata")?;
            AdapterMetaValue::Json(Value::from(value))
        }
        _ => return Err("Unsupported adapter GGUF metadata type".into()),
    })
}

fn validate_adapter_metadata(
    meta: &BTreeMap<String, (u32, AdapterMetaValue)>,
) -> crate::Result<(f32, Map<String, Value>)> {
    require(
        !meta.keys().any(|k| k.starts_with("tokenizer.")),
        "Adapter must not carry tokenizer metadata",
    )?;
    let str_eq = |key: &str, expected: &str| {
        meta.get(key).is_some_and(
            |(_, v)| matches!(v, AdapterMetaValue::Json(j) if j.as_str() == Some(expected)),
        )
    };
    require(
        str_eq("general.architecture", "qwen35")
            && str_eq("general.type", "adapter")
            && str_eq("adapter.type", "lora"),
        "Adapter metadata requires general.architecture=qwen35, general.type=adapter, adapter.type=lora",
    )?;
    if let Some((_, align)) = meta.get("general.alignment") {
        require(
            matches!(align, AdapterMetaValue::Json(j) if j.as_u64() == Some(ADAPTER_ALIGNMENT)),
            "Adapter general.alignment must be 32",
        )?;
    }
    let read_alpha = |key: &str| -> crate::Result<f32> {
        let (kind, val) = meta
            .get(key)
            .ok_or_else(|| format!("Adapter missing {key}"))?;
        require(*kind == 6, "Adapter alpha must be F32")?;
        let AdapterMetaValue::F32(alpha_f32) = *val else {
            return Err("Adapter alpha missing F32 value".into());
        };
        require(
            alpha_f32.is_finite() && alpha_f32 > 0.0,
            "Adapter alpha must be finite and positive",
        )?;
        Ok(alpha_f32)
    };
    let alpha_dot = read_alpha("adapter.lora.alpha")?;
    let alpha_under = read_alpha("adapter.lora_alpha")?;
    require(
        alpha_dot.to_bits() == alpha_under.to_bits(),
        "adapter.lora.alpha disagrees with adapter.lora_alpha",
    )?;
    let mut lineage = Map::new();
    for (k, (_, v)) in meta {
        if let Some(short) = k.strip_prefix("bonsai.composition.") {
            lineage.insert(short.to_owned(), v.to_json());
        }
    }
    Ok((alpha_dot, lineage))
}

fn decode_factor_slice(raw: &[u8], kind: u32, elements: usize) -> crate::Result<Vec<f64>> {
    let elem_width = match kind {
        0 => 4,
        1 => 2,
        _ => return Err("Adapter factor must be F16 or F32".into()),
    };
    require(
        raw.len()
            == elements
                .checked_mul(elem_width)
                .ok_or("Factor size overflow")?,
        "Adapter factor byte length mismatch",
    )?;
    let mut out = Vec::with_capacity(elements);
    for chunk in raw.chunks_exact(elem_width) {
        let val = if kind == 1 {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let f = f64::from(half(bits));
            require(
                f.is_finite() && f.abs() < F16_FINITE_LIMIT,
                "Adapter F16 factor out of finite range (< 65520)",
            )?;
            f
        } else {
            let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let f = f64::from(f32::from_bits(bits));
            require(f.is_finite(), "Adapter F32 factor is nonfinite")?;
            f
        };
        out.push(val);
    }
    Ok(out)
}

fn parse_adapter(
    raw: &[u8],
    targets: &[TargetExpectation],
    max_rank: usize,
) -> crate::Result<ParsedAdapter> {
    let mut reader = SliceReader::new(raw);
    require(
        reader.take(4)? == b"GGUF" && reader.u32()? == 3,
        "Adapter is not GGUF v3",
    )?;
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    let expected_tensors = u64::try_from(targets.len())
        .ok()
        .and_then(|n| n.checked_mul(2))
        .ok_or("Target tensor count overflow")?;
    require(
        tensor_count == expected_tensors && metadata_count <= MAX_METADATA_COUNT,
        "Adapter tensor count disagrees with expected NPU-friendly inventory",
    )?;
    let mut meta = BTreeMap::new();
    for _ in 0..metadata_count {
        let key = read_slice_string(&mut reader)?;
        let kind = reader.u32()?;
        let val = read_slice_metadata(&mut reader, kind, 0)?;
        require(
            meta.insert(key, (kind, val)).is_none(),
            "Duplicate adapter GGUF metadata",
        )?;
    }
    let (alpha, lineage) = validate_adapter_metadata(&meta)?;
    let mut raw_tensors = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = read_slice_string(&mut reader)?;
        require(reader.u32()? == 2, "Adapter tensor must be 2D")?;
        let d0 = usize::try_from(reader.u64()?).map_err(|e| e.to_string())?;
        let d1 = usize::try_from(reader.u64()?).map_err(|e| e.to_string())?;
        let kind = reader.u32()?;
        require(matches!(kind, 0 | 1), "Adapter tensor must be F16 or F32")?;
        let offset = reader.u64()?;
        require(
            offset.is_multiple_of(ADAPTER_ALIGNMENT),
            "Misaligned adapter GGUF tensor",
        )?;
        require(
            raw_tensors
                .insert(
                    name,
                    RawAdapterTensor {
                        dims: [d0, d1],
                        kind,
                        offset,
                    },
                )
                .is_none(),
            "Duplicate adapter tensor name",
        )?;
    }
    let data_base = reader
        .cursor
        .checked_next_multiple_of(usize::try_from(ADAPTER_ALIGNMENT).map_err(|e| e.to_string())?)
        .ok_or("Adapter GGUF alignment overflow")?;
    let mut extents = Vec::with_capacity(raw_tensors.len());
    let mut pairs = BTreeMap::new();
    for target in targets {
        crate::startup_cancel::checkpoint()?;
        let a_desc = raw_tensors
            .remove(&format!("{}.lora_a", target.name))
            .ok_or_else(|| format!("Adapter missing {}.lora_a", target.name))?;
        let b_desc = raw_tensors
            .remove(&format!("{}.lora_b", target.name))
            .ok_or_else(|| format!("Adapter missing {}.lora_b", target.name))?;
        require(
            a_desc.kind == b_desc.kind,
            "Adapter factor encoding mismatch within pair",
        )?;
        let rank = a_desc.dims[1];
        require(
            (1..=max_rank).contains(&rank)
                && a_desc.dims[0] == target.in_features
                && b_desc.dims == [rank, target.out_features],
            "Adapter factor dimensions mismatch locked target geometry",
        )?;
        let a_elems = rank
            .checked_mul(target.in_features)
            .ok_or("Adapter A element count overflow")?;
        let b_elems = target
            .out_features
            .checked_mul(rank)
            .ok_or("Adapter B element count overflow")?;
        let a_slice = slice_tensor_bytes(raw, data_base, &a_desc, a_elems, &mut extents)?;
        let b_slice = slice_tensor_bytes(raw, data_base, &b_desc, b_elems, &mut extents)?;
        pairs.insert(
            target.name.clone(),
            AdapterPair {
                rank,
                in_features: target.in_features,
                out_features: target.out_features,
                a_rows_f64: decode_factor_slice(a_slice, a_desc.kind, a_elems)?,
                b_rows_f64: decode_factor_slice(b_slice, b_desc.kind, b_elems)?,
            },
        );
    }
    require(
        raw_tensors.is_empty(),
        "Adapter contains unexpected or forbidden tensors outside the NPU-friendly envelope",
    )?;
    extents.sort_unstable();
    let mut cursor = data_base;
    for (begin, end) in extents {
        require(begin >= cursor, "Adapter GGUF tensor payloads overlap")?;
        cursor = end;
    }
    Ok(ParsedAdapter {
        alpha,
        lineage,
        pairs,
    })
}

fn slice_tensor_bytes<'a>(
    raw: &'a [u8],
    data_base: usize,
    desc: &RawAdapterTensor,
    elements: usize,
    extents: &mut Vec<(usize, usize)>,
) -> crate::Result<&'a [u8]> {
    let elem_width = if desc.kind == 1 { 2 } else { 4 };
    let byte_len = elements
        .checked_mul(elem_width)
        .ok_or("Adapter tensor byte length overflow")?;
    let rel_offset = usize::try_from(desc.offset).map_err(|e| e.to_string())?;
    let begin = data_base
        .checked_add(rel_offset)
        .ok_or("Adapter tensor offset overflow")?;
    let end = begin
        .checked_add(byte_len)
        .ok_or("Adapter tensor end overflow")?;
    let slice = raw
        .get(begin..end)
        .ok_or("Adapter tensor extends past EOF")?;
    extents.push((begin, end));
    Ok(slice)
}

fn apply_signs_and_hadamard(
    values: &mut [f64],
    block_size: usize,
    signs: Option<&[f64]>,
) -> crate::Result<()> {
    require(
        block_size.is_power_of_two() && values.len().is_multiple_of(block_size),
        "Hadamard block size incompatible with vector length",
    )?;
    if let Some(signs) = signs {
        require(
            signs.len() == values.len(),
            "Hadamard sign width disagrees with vector length",
        )?;
        for (val, &sign) in values.iter_mut().zip(signs) {
            *val *= sign;
        }
    }
    let norm = 1.0 / f64::from(u32::try_from(block_size).map_err(|e| e.to_string())?).sqrt();
    for block in values.chunks_exact_mut(block_size) {
        let mut half_span = 1_usize;
        while half_span < block_size {
            for sub in block.chunks_exact_mut(half_span * 2) {
                let (left, right) = sub.split_at_mut(half_span);
                for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                    let a = *l;
                    let b = *r;
                    *l = a + b;
                    *r = a - b;
                }
            }
            half_span *= 2;
        }
        for v in block {
            *v *= norm;
        }
    }
    Ok(())
}

fn deterministic_probe(len: usize) -> crate::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let centered = i16::try_from(idx % 17).map_err(|e| e.to_string())? - 8;
        out.push(f64::from(f32::from(centered) / 16.0));
    }
    Ok(out)
}

fn eval_lora(pair: &AdapterPair, a_rows: &[f64], input: &[f64], effective_scale: f64) -> Vec<f64> {
    let mut hidden = vec![0.0_f64; pair.rank];
    for (r_idx, h_val) in hidden.iter_mut().enumerate() {
        let row = &a_rows[r_idx * pair.in_features..(r_idx + 1) * pair.in_features];
        let mut acc = 0.0_f64;
        for (&a, &x) in row.iter().zip(input) {
            acc += a * x;
        }
        *h_val = acc * effective_scale;
    }
    let mut out = vec![0.0_f64; pair.out_features];
    for (o_idx, o_val) in out.iter_mut().enumerate() {
        let b_row = &pair.b_rows_f64[o_idx * pair.rank..(o_idx + 1) * pair.rank];
        let mut acc = 0.0_f64;
        for (&b, &h) in b_row.iter().zip(&hidden) {
            acc += b * h;
        }
        *o_val = acc;
    }
    out
}

struct FamilyAccumulator {
    site_count: usize,
    in_features: usize,
    out_features: usize,
    min_rank: usize,
    max_rank: usize,
    hadamard_folded: usize,
    inverse_output: usize,
    all_finite: bool,
    zero_scale_bit_exact: bool,
    nonzero_sites: usize,
    max_roundtrip_error: f64,
    passed: bool,
}

impl FamilyAccumulator {
    const fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            site_count: 0,
            in_features,
            out_features,
            min_rank: usize::MAX,
            max_rank: 0,
            hadamard_folded: 0,
            inverse_output: 0,
            all_finite: true,
            zero_scale_bit_exact: true,
            nonzero_sites: 0,
            max_roundtrip_error: 0.0,
            passed: true,
        }
    }

    fn to_json(&self, family: &str) -> Value {
        json!({
            "family": family,
            "siteCount": self.site_count,
            "inFeatures": self.in_features,
            "outFeatures": self.out_features,
            "minRank": if self.site_count == 0 { 0 } else { self.min_rank },
            "maxRank": self.max_rank,
            "hadamardInputFoldedCount": self.hadamard_folded,
            "inverseOutputCount": self.inverse_output,
            "allFinite": self.all_finite,
            "zeroScaleBitExact": self.zero_scale_bit_exact,
            "nonzeroSiteCount": self.nonzero_sites,
            "maxBasisRoundtripError": self.max_roundtrip_error,
            "passed": self.passed,
        })
    }
}

fn verify_site_basis(
    target: &TargetExpectation,
    pair: &AdapterPair,
    alpha: f32,
    configured_scale: f32,
    contract: &HadamardContract,
    probe: &[f64],
    rotated_probe: Option<&[f64]>,
    acc: &mut FamilyAccumulator,
) -> crate::Result<()> {
    acc.site_count += 1;
    acc.min_rank = acc.min_rank.min(pair.rank);
    acc.max_rank = acc.max_rank.max(pair.rank);
    let scaling =
        f64::from(alpha) / f64::from(u32::try_from(pair.rank).map_err(|e| e.to_string())?);
    let y_zero = eval_lora(pair, &pair.a_rows_f64, probe, 0.0 * scaling);
    if !y_zero.iter().all(|v| v.to_bits() == 0) {
        acc.zero_scale_bit_exact = false;
        acc.passed = false;
    }
    let y_orig = eval_lora(
        pair,
        &pair.a_rows_f64,
        probe,
        f64::from(configured_scale) * scaling,
    );
    if !y_orig.iter().all(|v| v.is_finite()) {
        acc.all_finite = false;
        acc.passed = false;
        return Ok(());
    }
    let max_abs_y = y_orig.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if max_abs_y > 0.0 {
        acc.nonzero_sites += 1;
    }
    if let Some(x_rot) = rotated_probe {
        acc.hadamard_folded += 1;
        let signs = contract
            .signs_by_width
            .get(&target.in_features)
            .map(Vec::as_slice);
        let mut a_rot = pair.a_rows_f64.clone();
        for r_idx in 0..pair.rank {
            let row = &mut a_rot[r_idx * pair.in_features..(r_idx + 1) * pair.in_features];
            apply_signs_and_hadamard(row, contract.block_size, signs)?;
        }
        let y_rot = eval_lora(pair, &a_rot, x_rot, f64::from(configured_scale) * scaling);
        if !y_rot.iter().all(|v| v.is_finite()) {
            acc.all_finite = false;
            acc.passed = false;
            return Ok(());
        }
        let max_diff = y_orig
            .iter()
            .zip(&y_rot)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        acc.max_roundtrip_error = acc.max_roundtrip_error.max(max_diff);
        if max_diff > BASIS_ROUNDTRIP_TOLERANCE * (1.0 + max_abs_y) {
            acc.passed = false;
        }
    }
    Ok(())
}

fn default_npu_friendly_targets() -> Vec<TargetExpectation> {
    let mut targets = Vec::with_capacity(128);
    for layer in 0..64 {
        targets.push(TargetExpectation {
            name: format!("blk.{layer}.ffn_down.weight"),
            family: "ffn_down",
            in_features: 17_408,
            out_features: 5_120,
        });
        if layer % 4 == 3 {
            for (suffix, family, out_features) in [
                ("attn_q", "attn_q", 12_288),
                ("attn_k", "attn_k", 1_024),
                ("attn_v", "attn_v", 1_024),
            ] {
                targets.push(TargetExpectation {
                    name: format!("blk.{layer}.{suffix}.weight"),
                    family,
                    in_features: 5_120,
                    out_features,
                });
            }
            targets.push(TargetExpectation {
                name: format!("blk.{layer}.attn_output.weight"),
                family: "attn_output",
                in_features: 6_144,
                out_features: 5_120,
            });
        }
    }
    targets
}

pub(super) fn verify(request: &Value) -> crate::Result<Value> {
    let model_lock = decode(include_bytes!(
        "../../../../../config/bonsai-2-5-27b.lock.json"
    ))?;
    let model = &model_lock["variants"]["pq2"];
    let adapter = decode(include_bytes!(
        "../../../../../config/daisyrose-lora.lock.json"
    ))?;
    require(
        adapter["baseModelSha256"] == model["sha256"],
        "Compiled DaisyRose adapter lock disagrees with active PQ2 base lock",
    )?;
    let scale = configured_scale(&adapter)?;
    let lock = LockSpec {
        model_bytes: integer(model, "bytes")?,
        model_sha256: text(model, "sha256")?.to_owned(),
        adapter_bytes: integer(&adapter, "bytes")?,
        adapter_sha256: text(&adapter, "sha256")?.to_owned(),
        adapter_max_rank: usize::try_from(integer(&adapter, "maxRank")?)
            .map_err(|e| e.to_string())?,
        configured_scale: scale,
        configured_scale_bits: format!("{:08x}", scale.to_bits()),
        targets: default_npu_friendly_targets(),
    };
    let model_path = path(request, "modelPath")?;
    let adapter_path = path(request, "adapterPath")?;
    crate::bounded_input::validate_plain_absolute(&model_path)?;
    crate::bounded_input::validate_plain_absolute(&adapter_path)?;
    let donor_request = provenance::parse_request(request)?;
    verify_with_contract_and_provenance(&model_path, &adapter_path, &lock, donor_request.as_ref())
}

#[cfg(test)]
pub(super) fn verify_with_contract(
    model_path: &Path,
    adapter_path: &Path,
    lock: &LockSpec,
) -> crate::Result<Value> {
    verify_with_contract_and_provenance(model_path, adapter_path, lock, None)
}

pub(super) fn verify_with_contract_and_provenance(
    model_path: &Path,
    adapter_path: &Path,
    lock: &LockSpec,
    donor_request: Option<&DonorProvenanceRequest>,
) -> crate::Result<Value> {
    let base = inspect_base_model(model_path, lock.model_bytes, &lock.model_sha256)?;
    for target in &lock.targets {
        let dims = base
            .tensor_dims
            .get(&target.name)
            .ok_or_else(|| format!("Base model missing expected target {}", target.name))?;
        require(
            dims == &[target.in_features, target.out_features],
            &format!("Base model tensor dimensions disagree for {}", target.name),
        )?;
        require(
            !base.contract.inverse_weight_names.contains(&target.name),
            &format!(
                "Target {} uses unsupported inverse Hadamard output",
                target.name
            ),
        )?;
        if base.contract.weight_names.contains(&target.name) {
            require(
                target.in_features.is_multiple_of(base.contract.block_size),
                "Hadamard-folded target input width is not a multiple of block_size",
            )?;
            if base.contract.sign_mode == "explicit" {
                require(
                    base.contract
                        .signs_by_width
                        .contains_key(&target.in_features),
                    "Missing explicit Hadamard signs for target input width",
                )?;
            }
        }
    }
    let raw_adapter = read_adapter_bytes(adapter_path, lock.adapter_bytes, &lock.adapter_sha256)?;
    let parsed_adapter = parse_adapter(&raw_adapter, &lock.targets, lock.adapter_max_rank)?;

    let mut probes = BTreeMap::<usize, Vec<f64>>::new();
    let mut rotated_probes = BTreeMap::<usize, Vec<f64>>::new();
    let mut accumulators = BTreeMap::<&'static str, FamilyAccumulator>::new();
    for target in &lock.targets {
        crate::startup_cancel::checkpoint()?;
        let pair = parsed_adapter
            .pairs
            .get(&target.name)
            .ok_or_else(|| format!("Missing parsed adapter pair {}", target.name))?;
        if let std::collections::btree_map::Entry::Vacant(entry) = probes.entry(target.in_features)
        {
            let probe = deterministic_probe(target.in_features)?;
            let mut rot = probe.clone();
            let signs = base
                .contract
                .signs_by_width
                .get(&target.in_features)
                .map(Vec::as_slice);
            apply_signs_and_hadamard(&mut rot, base.contract.block_size, signs)?;
            entry.insert(probe);
            rotated_probes.insert(target.in_features, rot);
        }
        let probe = &probes[&target.in_features];
        let rotated = base
            .contract
            .weight_names
            .contains(&target.name)
            .then(|| rotated_probes[&target.in_features].as_slice());
        let acc = accumulators
            .entry(target.family)
            .or_insert_with(|| FamilyAccumulator::new(target.in_features, target.out_features));
        verify_site_basis(
            target,
            pair,
            parsed_adapter.alpha,
            lock.configured_scale,
            &base.contract,
            probe,
            rotated,
            acc,
        )?;
    }

    let mut family_reports = Vec::new();
    let mut all_passed = true;
    for family in FAMILIES {
        if let Some(acc) = accumulators.get(family) {
            all_passed &= acc.passed && acc.nonzero_sites > 0;
            family_reports.push(acc.to_json(family));
        }
    }
    let status = if all_passed {
        "passed-static-writer-basis-check"
    } else {
        "failed-static-writer-basis-check"
    };
    let donor_provenance = donor_request
        .map(|spec| {
            provenance::verify_donor_provenance(spec, &parsed_adapter.lineage, &lock.targets)
        })
        .transpose()?;
    let donor_verified = donor_provenance.is_some();
    let inverse_names: Vec<&String> = base.contract.inverse_weight_names.iter().collect();
    let mut report = json!({
        "schemaVersion": 1,
        "status": status,
        "modelSha256": lock.model_sha256,
        "modelBytes": lock.model_bytes,
        "adapterSha256": lock.adapter_sha256,
        "adapterBytes": lock.adapter_bytes,
        "adapterMaxRank": lock.adapter_max_rank,
        "adapterTargetCount": lock.targets.len(),
        "adapterAlpha": parsed_adapter.alpha,
        "configuredScale": lock.configured_scale,
        "configuredScaleBits": lock.configured_scale_bits,
        "hadamardContract": {
            "version": base.contract.version,
            "blockSize": base.contract.block_size,
            "transform": base.contract.transform,
            "axis": base.contract.axis,
            "signMode": base.contract.sign_mode,
            "signWidths": base.contract.sign_widths,
            "gdnVGrouped": base.contract.gdn_v_grouped,
            "tiedOutput": base.contract.tied_output,
            "foldedWeightCount": base.contract.weight_names.len(),
            "inverseWeightNames": inverse_names,
        },
        "adapterLineage": Value::Object(parsed_adapter.lineage),
        "prismBoundaryContract": PRISM_BOUNDARY_CONTRACT,
        "families": family_reports,
        "staticBasisAndLineageVerified": all_passed,
        "writerBasisQualified": false,
        "livePrismRuntimeParityQualified": false,
        "donorTensorProvenanceVerified": donor_verified,
        "defaultMayChange": false,
    });
    if let Some(provenance_report) = donor_provenance {
        report["donorProvenance"] = provenance_report;
    }
    Ok(report)
}
