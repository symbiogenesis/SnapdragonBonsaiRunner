//! Offline intake for the reserved Bonsai 2.5 PQ2 draft checkpoint.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_gguf::{IndexedTensor, MetadataArray, MetadataValue, ParsedIndex};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{INFERENCE, PRISM, count, external, pin, split, text};
use split::checkpoint;

const BLOCK_COUNT: usize = 64;
const DRAFT_PREFIX: &str = "blk.64.";
const EXTRA_TENSORS: usize = 15;
const TOKEN_EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";
const RECURRENT: &str = "qwen35.attention.recurrent_layers";
const BLOCKS: &str = "qwen35.block_count";
const NEXTN: &str = "qwen35.nextn_predict_layers";
const FILE_TYPE: &str = "general.file_type";
const FORWARD_NAMES: &str = "prism.hadamard.weight_names";
const INVERSE_NAMES: &str = "prism.hadamard.inverse_weight_names";
const SIGN_WIDTHS: &str = "prism.hadamard.sign_widths";
const SIGN_VALUES: &str = "prism.hadamard.sign_values";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Request {
    base_model_path: PathBuf,
    mtp_model_path: PathBuf,
    #[serde(default = "super::inspection_timeout")]
    timeout_seconds: u64,
}

fn metadata<'a>(index: &'a ParsedIndex, key: &str) -> Option<&'a MetadataValue> {
    index.metadata.get(key)?.as_metadata()
}

fn integer(index: &ParsedIndex, key: &str) -> crate::Result<u64> {
    metadata(index, key)
        .and_then(MetadataValue::as_u64)
        .ok_or_else(|| format!("Bonsai 2.5 GGUF requires integer {key}."))
}

fn strings<'a>(index: &'a ParsedIndex, key: &str) -> crate::Result<&'a [String]> {
    match metadata(index, key).and_then(MetadataValue::as_array) {
        Some(MetadataArray::String(values)) => Ok(values),
        None if !index.metadata.contains_key(key) => Ok(&[]),
        _ => Err(format!(
            "Bonsai 2.5 GGUF requires a STRING array for {key}."
        )),
    }
}

fn retain_metadata(key: &str) -> bool {
    key.starts_with("tokenizer.")
        || key.starts_with("qwen35.")
        || key.starts_with("prism.hadamard.")
}

fn stable_metadata(key: &str) -> bool {
    retain_metadata(key)
        && !matches!(
            key,
            BLOCKS | NEXTN | RECURRENT | FORWARD_NAMES | INVERSE_NAMES | SIGN_WIDTHS | SIGN_VALUES
        )
}

fn compare_metadata(
    base: &ParsedIndex,
    draft: &ParsedIndex,
    deadline: Instant,
) -> crate::Result<()> {
    let draft_only = draft
        .metadata
        .keys()
        .filter(|key| !base.metadata.contains_key(*key));
    for key in base.metadata.keys().chain(draft_only) {
        checkpoint(deadline)?;
        if stable_metadata(key) && base.metadata.get(key) != draft.metadata.get(key) {
            return Err(format!("Bonsai 2.5 MTP changed shared metadata {key}."));
        }
    }
    match (
        metadata(base, RECURRENT).and_then(MetadataValue::as_array),
        metadata(draft, RECURRENT).and_then(MetadataValue::as_array),
    ) {
        (None, None)
            if !base.metadata.contains_key(RECURRENT)
                && !draft.metadata.contains_key(RECURRENT) =>
        {
            Ok(())
        }
        (Some(MetadataArray::Bool(base)), Some(MetadataArray::Bool(draft)))
            if base.len() == BLOCK_COUNT
                && draft.split_last() == Some((&false, base.as_slice())) =>
        {
            Ok(())
        }
        _ => {
            Err("Bonsai 2.5 MTP did not preserve the recurrent trunk and append attention.".into())
        }
    }
}

fn transformed_weights<'a>(
    index: &'a ParsedIndex,
    key: &str,
    draft: bool,
) -> crate::Result<BTreeSet<&'a str>> {
    let mut seen = BTreeSet::new();
    for name in strings(index, key)? {
        if !index.tensors.contains_key(name) || !seen.insert(name.as_str()) {
            return Err(format!(
                "Invalid or duplicate Hadamard binding {name} in {key}."
            ));
        }
    }
    if draft {
        seen.retain(|name| !name.starts_with(DRAFT_PREFIX));
    }
    Ok(seen)
}

fn sign_vectors(index: &ParsedIndex) -> crate::Result<BTreeMap<u64, Vec<i64>>> {
    let (widths, values) = match (
        metadata(index, SIGN_WIDTHS).and_then(MetadataValue::as_array),
        metadata(index, SIGN_VALUES).and_then(MetadataValue::as_array),
    ) {
        (Some(widths), Some(values)) => (widths, values),
        (None, None)
            if !index.metadata.contains_key(SIGN_WIDTHS)
                && !index.metadata.contains_key(SIGN_VALUES) =>
        {
            return Ok(BTreeMap::new());
        }
        _ => return Err("Incomplete Hadamard sign tables.".into()),
    };
    let mut signs = values.iter();
    let mut by_width = BTreeMap::new();
    for width in widths.iter() {
        let width = width
            .as_u64()
            .filter(|width| *width > 0)
            .ok_or("Invalid Hadamard sign width.")?;
        let width_elements = usize::try_from(width).map_err(|error| error.to_string())?;
        let vector = signs
            .by_ref()
            .take(width_elements)
            .map(|element| match element.as_i64() {
                Some(sign @ (-1 | 1)) => Ok(sign),
                _ => Err("Invalid Hadamard sign value.".to_owned()),
            })
            .collect::<crate::Result<Vec<_>>>()?;
        if vector.len() != width_elements || by_width.insert(width, vector).is_some() {
            return Err("Incomplete or duplicate Hadamard sign vector.".into());
        }
    }
    if signs.next().is_some() {
        return Err("Hadamard sign table contains unused values.".into());
    }
    Ok(by_width)
}

fn compare_transforms(base: &ParsedIndex, draft: &ParsedIndex) -> crate::Result<()> {
    for key in [FORWARD_NAMES, INVERSE_NAMES] {
        if transformed_weights(base, key, false)? != transformed_weights(draft, key, true)? {
            return Err(format!(
                "Bonsai 2.5 MTP changed shared Hadamard membership in {key}."
            ));
        }
    }
    let draft_signs = sign_vectors(draft)?;
    for (width, signs) in sign_vectors(base)? {
        if draft_signs.get(&width) != Some(&signs) {
            return Err(format!(
                "Bonsai 2.5 MTP changed shared Hadamard signs for width {width}."
            ));
        }
    }
    Ok(())
}

fn check_header(
    index: &ParsedIndex,
    file_type: u64,
    tensor_count: u64,
    mtp_layers: u64,
) -> crate::Result<()> {
    let declared_nextn = if index.metadata.contains_key(NEXTN) {
        integer(index, NEXTN)?
    } else {
        0
    };
    let blocks = u64::try_from(BLOCK_COUNT).map_err(|error| error.to_string())?;
    if metadata(index, "general.architecture").and_then(MetadataValue::as_str) != Some("qwen35")
        || integer(index, FILE_TYPE)? != file_type
        || integer(index, BLOCKS)? != blocks + mtp_layers
        || declared_nextn != mtp_layers
        || u64::try_from(index.tensors.len()).map_err(|error| error.to_string())? != tensor_count
        || index.metadata.keys().any(|key| key.starts_with("split."))
    {
        return Err("Bonsai 2.5 PQ2 GGUF header differs from the locked profile.".into());
    }
    Ok(())
}

fn tensor<'a>(index: &'a ParsedIndex, name: &str) -> crate::Result<&'a IndexedTensor> {
    index
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing required GGUF tensor {name}."))
}

fn tensor_report(tensor: &IndexedTensor) -> Value {
    json!({
        "typeId": tensor.type_id, "dimensions": tensor.dimensions,
        "offset": tensor.offset, "bytes": tensor.bytes,
    })
}

fn draft_layout(draft: &ParsedIndex) -> crate::Result<BTreeMap<String, Value>> {
    let hidden = integer(draft, "qwen35.embedding_length")?;
    let intermediate = integer(draft, "qwen35.feed_forward_length")?;
    let heads = integer(draft, "qwen35.attention.head_count")?;
    let kv_heads = integer(draft, "qwen35.attention.head_count_kv")?;
    let head_dim = integer(draft, "qwen35.attention.key_length")?;
    if [hidden, intermediate, heads, kv_heads, head_dim] != [5120, 17408, 24, 4, 256]
        || integer(draft, "qwen35.attention.value_length")? != head_dim
    {
        return Err("Bonsai 2.5 MTP has unsupported hidden, FFN or attention geometry.".into());
    }
    let query = heads * head_dim;
    let kv = kv_heads * head_dim;
    let expected: [(&str, &[u64]); EXTRA_TENSORS] = [
        ("attn_k.weight", &[hidden, kv]),
        ("attn_k_norm.weight", &[head_dim]),
        ("attn_norm.weight", &[hidden]),
        ("attn_output.weight", &[query, hidden]),
        ("attn_q.weight", &[hidden, 2 * query]),
        ("attn_q_norm.weight", &[head_dim]),
        ("attn_v.weight", &[hidden, kv]),
        ("ffn_down.weight", &[intermediate, hidden]),
        ("ffn_gate.weight", &[hidden, intermediate]),
        ("ffn_up.weight", &[hidden, intermediate]),
        ("nextn.eh_proj.weight", &[2 * hidden, hidden]),
        ("nextn.enorm.weight", &[hidden]),
        ("nextn.hnorm.weight", &[hidden]),
        ("nextn.shared_head_norm.weight", &[hidden]),
        ("post_attention_norm.weight", &[hidden]),
    ];
    expected
        .into_iter()
        .map(|(suffix, dimensions)| {
            let name = format!("{DRAFT_PREFIX}{suffix}");
            let row = tensor(draft, &name)?;
            // The digest-pinned PQ2 MTP artifact stores all eight draft
            // matrices as Q4_0 and all seven norms as F32, unlike its PQ2
            // trunk. Use the pinned GGUF reader's exact block geometry;
            // alternative encodings (including equally sized Q4_K) are not
            // interchangeable with this reserved artifact's layout.
            let (type_id, block_elements, block_bytes) = match dimensions {
                [columns, _] if columns.is_multiple_of(32) => (2, 32, 18),
                [_] => (0, 1, 4),
                _ => return Err(format!("Invalid expected MTP tensor layout for {name}.")),
            };
            let elements = dimensions
                .iter()
                .try_fold(1_u64, |count, width| count.checked_mul(*width))
                .ok_or("MTP tensor element count overflow.")?;
            let bytes = (elements / block_elements)
                .checked_mul(block_bytes)
                .ok_or("MTP tensor payload length overflow.")?;
            if row.dimensions != dimensions
                || row.type_id != type_id
                || row.bytes != bytes
                || row.elements != elements
            {
                return Err(format!(
                    "Unsupported Bonsai 2.5 MTP tensor layout for {name}: expected dimensions {dimensions:?}, typeId {type_id}, {bytes} bytes and {elements} elements; found dimensions {:?}, typeId {}, {} bytes and {} elements.",
                    row.dimensions, row.type_id, row.bytes, row.elements,
                ));
            }
            Ok((name, tensor_report(row)))
        })
        .collect()
}

fn compare_trunk(base: &ParsedIndex, draft: &ParsedIndex, deadline: Instant) -> crate::Result<()> {
    for (name, from) in &base.tensors {
        checkpoint(deadline)?;
        let to = tensor(draft, name)?;
        if name.starts_with(DRAFT_PREFIX)
            || from.dimensions != to.dimensions
            || from.type_id != to.type_id
            || from.bytes != to.bytes
        {
            return Err(format!(
                "Bonsai 2.5 MTP changed the shared tensor layout for {name}."
            ));
        }
    }
    Ok(())
}

fn compare_payloads(
    base: &mut impl Read,
    draft: &mut impl Read,
    bytes: u64,
    deadline: Instant,
) -> crate::Result<()> {
    const BUFFER: u32 = 64 * 1024;
    let capacity = usize::try_from(BUFFER).map_err(|error| error.to_string())?;
    let mut left = vec![0; capacity];
    let mut right = vec![0; capacity];
    let mut remaining = bytes;
    while remaining != 0 {
        checkpoint(deadline)?;
        let bytes = remaining.min(u64::from(BUFFER));
        let len = usize::try_from(bytes).map_err(|error| error.to_string())?;
        base.read_exact(&mut left[..len])
            .map_err(|error| error.to_string())?;
        draft
            .read_exact(&mut right[..len])
            .map_err(|error| error.to_string())?;
        checkpoint(deadline)?;
        if left[..len] != right[..len] {
            return Err("Shared weight payload bytes differ.".into());
        }
        remaining -= bytes;
    }
    Ok(())
}

// Reject an incomplete offline pair before spending the inspection allowance
// on either multi-GiB digest. This is only a negative preflight: the locked
// index reader must still verify both file identities before using any bytes.
fn preflight(path: &Path, artifact: &Value, deadline: Instant) -> crate::Result<()> {
    let bytes = count(artifact, "bytes")?;
    super::validate_identity(bytes, text(artifact, "sha256")?)?;
    checkpoint(deadline)?;
    let metadata = fs::symlink_metadata(path);
    checkpoint(deadline)?;
    let metadata = metadata.map_err(|error| format!("{}: {error}", path.display()))?;
    if !metadata.is_file() || bonsai_artifacts::is_redirect(&metadata) {
        return Err(format!("{}: expected a regular GGUF file.", path.display()));
    }
    if metadata.len() != bytes {
        return Err(format!(
            "{}: expected {bytes} GGUF bytes, found {}.",
            path.display(),
            metadata.len()
        ));
    }
    Ok(())
}

fn inspect(
    path: &Path,
    artifact: &Value,
    deadline: Instant,
) -> crate::Result<(bonsai_artifacts::VerifiedFile, ParsedIndex)> {
    let bytes = count(artifact, "bytes")?;
    let sha256 = text(artifact, "sha256")?;
    super::validate_identity(bytes, sha256)?;
    let mut policy = split::index_policy(PRISM, false, count(artifact, "tensorCount")?);
    policy.retain_string_array = retain_metadata;
    policy.retain_scalar_array = |key, _| retain_metadata(key);
    split::read_verified_index(path, bytes, sha256, &policy, deadline)
        .map_err(|error| format!("{}: {error}", path.display()))
}

pub(super) fn run(request: Request) -> crate::Result<Value> {
    let start = Instant::now();
    if !(1..=3600).contains(&request.timeout_seconds) {
        return Err("GGUF inspection timeout must be between 1 and 3600 seconds.".into());
    }
    let deadline = start + Duration::from_secs(request.timeout_seconds);
    checkpoint(deadline)?;
    external(&request.base_model_path)?;
    checkpoint(deadline)?;
    external(&request.mtp_model_path)?;
    checkpoint(deadline)?;
    if request.base_model_path == request.mtp_model_path {
        return Err("Use distinct standard PQ2 and reserved MTP model files.".into());
    }
    let lock = pin(bonsai_cpu_policy::BONSAI_2_5_LOCK)?;
    let base_pin = &lock["variants"]["pq2"];
    let draft_pin = &lock["mtpReserved"]["pq2-mtp"];
    let file_type = count(base_pin, "fileType")?;
    let base_count = count(base_pin, "tensorCount")?;
    let draft_count = count(draft_pin, "tensorCount")?;
    if draft_count
        .checked_sub(base_count)
        .and_then(|count| usize::try_from(count).ok())
        != Some(EXTRA_TENSORS)
        || count(draft_pin, "nextnPredictLayers")? != 1
        || draft_pin["runtimeWired"].as_bool() != Some(false)
    {
        return Err("The compiled MTP lock does not describe the reserved PQ2 checkpoint.".into());
    }
    preflight(&request.mtp_model_path, draft_pin, deadline)?;
    preflight(&request.base_model_path, base_pin, deadline)?;
    let (base_guard, base) = inspect(&request.base_model_path, base_pin, deadline)?;
    check_header(&base, file_type, base_count, 0)?;
    let (draft_guard, draft) = inspect(&request.mtp_model_path, draft_pin, deadline)?;
    check_header(&draft, file_type, draft_count, 1)?;
    compare_metadata(&base, &draft, deadline)?;
    compare_transforms(&base, &draft)?;
    compare_trunk(&base, &draft, deadline)?;
    let draft_tensors = draft_layout(&draft)?;
    let vocabulary = u64::try_from(strings(&base, "tokenizer.ggml.tokens")?.len())
        .map_err(|error| error.to_string())?;
    let hidden = integer(&base, "qwen35.embedding_length")?;
    let head = if base.tensors.contains_key(OUTPUT) {
        OUTPUT
    } else {
        TOKEN_EMBEDDING
    };
    let mut base_file = base_guard
        .file()
        .ok_or("Missing verified base GGUF handle.")?;
    let mut draft_file = draft_guard
        .file()
        .ok_or("Missing verified MTP GGUF handle.")?;
    let mut shared = BTreeMap::new();
    for name in BTreeSet::from([TOKEN_EMBEDDING, head]) {
        let from = tensor(&base, name)?;
        let to = tensor(&draft, name)?;
        if vocabulary == 0 || from.dimensions != [hidden, vocabulary] {
            return Err(format!(
                "Shared weight {name} does not match the locked tokenizer."
            ));
        }
        base_file
            .seek(SeekFrom::Start(from.offset))
            .map_err(|error| error.to_string())?;
        draft_file
            .seek(SeekFrom::Start(to.offset))
            .map_err(|error| error.to_string())?;
        compare_payloads(&mut base_file, &mut draft_file, from.bytes, deadline)
            .map_err(|error| format!("{name}: {error}"))?;
        shared.insert(
            name,
            json!({"base": tensor_report(from), "mtp": tensor_report(to)}),
        );
    }
    let inference = pin(INFERENCE)?;
    let report = json!({
        "schemaVersion": 1,
        "operation": "inspect-bonsai25-mtp",
        "repository": text(&lock, "repository")?, "revision": text(&lock, "revision")?,
        "prismRevision": text(&inference, "commit")?, "dialect": PRISM,
        "base": base_pin, "mtp": draft_pin,
        "sharedTrunkLayouts": base_count,
        "sharedTokenEmbedding": TOKEN_EMBEDDING, "sharedVocabularyHead": head,
        "sharedWeights": shared, "draftTensors": draft_tensors,
    });
    checkpoint(deadline)?;
    Ok(report)
}

#[cfg(test)]
mod tests;
