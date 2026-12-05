//! Index intake for a digest-pinned GGUF model or its numbered partitions.

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_gguf::{IndexPolicy, IndexValue, MetadataValue, ParsedIndex, read_index_cancellable};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_SHARDS: usize = 64;
const MAX_TENSORS: u64 = 100_000;
const MAX_INLINE_STRING_BYTES: usize = 512;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Request {
    shards: Vec<ShardPin>,
    #[serde(default = "super::stock")]
    dialect: String,
    #[serde(default = "super::inspection_timeout")]
    timeout_seconds: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct SingleRequest {
    model_path: PathBuf,
    expected_bytes: u64,
    expected_sha256: String,
    #[serde(default = "super::stock")]
    dialect: String,
    #[serde(default = "super::inspection_timeout")]
    timeout_seconds: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ShardPin {
    model_path: PathBuf,
    expected_bytes: u64,
    expected_sha256: String,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct Shard {
    index: usize,
    model_path: PathBuf,
    bytes: u64,
    sha256: String,
    tensor_count: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct Tensor {
    shard: usize,
    type_id: u32,
    dimensions: Vec<u64>,
    offset: u64,
    bytes: u64,
}

#[derive(Serialize)]
#[serde(untagged, rename_all_fields = "PascalCase")]
enum MetadataField {
    Scalar {
        type_id: u32,
        value: Value,
    },
    StringDigest {
        type_id: u32,
        bytes: usize,
        sha256: String,
    },
    Array {
        type_id: u32,
        element_type_id: u32,
        count: usize,
    },
}

#[derive(Default, Serialize)]
#[serde(rename_all = "PascalCase")]
struct Inventory {
    dialect: String,
    architecture: String,
    tensor_count: usize,
    total_bytes: u64,
    shards: Vec<Shard>,
    metadata: BTreeMap<String, MetadataField>,
    tensors: BTreeMap<String, Tensor>,
}

fn validate(shards: &mut [ShardPin], dialect: &str, timeout_seconds: u64) -> crate::Result<u64> {
    if dialect != "Stock" && dialect != super::PRISM {
        return Err("Use Stock or the explicitly pinned Prism dialect.".into());
    }
    if !(1..=3600).contains(&timeout_seconds) {
        return Err("GGUF inspection timeout must be between 1 and 3600 seconds.".into());
    }

    let mut total_bytes = 0_u64;
    let mut paths = BTreeSet::<&Path>::new();
    for shard in shards {
        shard.expected_sha256.make_ascii_lowercase();
        super::validate_identity(shard.expected_bytes, &shard.expected_sha256)?;
        super::external(&shard.model_path)?;
        if !paths.insert(&shard.model_path) {
            return Err("GGUF shard paths must be distinct.".into());
        }
        total_bytes = total_bytes
            .checked_add(shard.expected_bytes)
            .ok_or("GGUF shard lengths exceed the supported total.")?;
    }
    Ok(total_bytes)
}

pub(super) fn checkpoint(deadline: Instant) -> crate::Result<()> {
    if Instant::now() >= deadline {
        return Err("GGUF index inspection exceeded its aggregate deadline.".into());
    }
    crate::startup_cancel::checkpoint()
}

pub(super) fn index_policy(
    dialect: &str,
    metadata_only_shard: bool,
    max_tensors: u64,
) -> IndexPolicy<'static> {
    IndexPolicy {
        allow_zero_tensors: metadata_only_shard,
        allow_zero_metadata: false,
        max_file_bytes: i64::MAX.unsigned_abs(),
        max_tensors,
        max_metadata: 10_000,
        max_key_bytes: 1024,
        kv_overhead_bytes: 96,
        tensor_overhead_bytes: 128,
        retain_string_array: |_| false,
        retain_scalar_array: |_, _| false,
        prism_dialect: dialect == super::PRISM,
        ..IndexPolicy::new()
    }
}

fn metadata<'a>(index: &'a ParsedIndex, key: &str) -> Option<&'a MetadataValue> {
    index.metadata.get(key)?.as_metadata()
}

pub(super) fn read_verified_index(
    path: &Path,
    bytes: u64,
    sha256: &str,
    policy: &IndexPolicy<'_>,
    deadline: Instant,
) -> crate::Result<(VerifiedFile, ParsedIndex)> {
    let verified = VerifiedFile::verify_with(path, bytes, sha256, || {
        checkpoint(deadline).map_err(|_| ArtifactError::Cancelled)
    });
    checkpoint(deadline)?;
    let verified = verified.map_err(|error| error.to_string())?;
    let mut file = verified
        .file()
        .ok_or("Missing verified GGUF file handle.")?;
    let index = read_index_cancellable(&mut file, bytes, policy, &mut || {
        checkpoint(deadline).is_err()
    });
    checkpoint(deadline)?;
    Ok((verified, index.map_err(|error| error.to_string())?))
}

fn metadata_field(name: &str, entry: IndexValue) -> crate::Result<MetadataField> {
    let value = match entry {
        IndexValue::SkippedArray {
            element_type_id,
            count,
        } => {
            return Ok(MetadataField::Array {
                type_id: 9,
                element_type_id,
                count,
            });
        }
        IndexValue::Metadata(value) => value,
    };
    let (type_id, value) = match value {
        MetadataValue::U8(value) => (0, json!(value)),
        MetadataValue::I8(value) => (1, json!(value)),
        MetadataValue::U16(value) => (2, json!(value)),
        MetadataValue::I16(value) => (3, json!(value)),
        MetadataValue::U32(value) => (4, json!(value)),
        MetadataValue::I32(value) => (5, json!(value)),
        MetadataValue::F32(value) => (6, json!(value)),
        MetadataValue::Bool(value) => (7, json!(value)),
        MetadataValue::String(value)
            if value.len() > MAX_INLINE_STRING_BYTES
                || name.starts_with("tokenizer.chat_template") =>
        {
            let mut hasher = crate::identity::Hasher::new()?;
            hasher.update(value.as_bytes())?;
            return Ok(MetadataField::StringDigest {
                type_id: 8,
                bytes: value.len(),
                sha256: hasher.finalize_hex()?,
            });
        }
        MetadataValue::String(value) => (8, json!(value)),
        MetadataValue::U64(value) => (10, json!(value)),
        MetadataValue::I64(value) => (11, json!(value)),
        MetadataValue::F64(value) => (12, json!(value)),
        MetadataValue::Array(_) => return Err("Unexpected retained GGUF metadata array.".into()),
    };
    Ok(MetadataField::Scalar { type_id, value })
}

fn declared_tensor_count(
    index: &ParsedIndex,
    position: usize,
    shard_count: usize,
) -> crate::Result<usize> {
    if shard_count == 1
        && ["split.no", "split.count", "split.tensors.count"]
            .into_iter()
            .all(|name| !index.metadata.contains_key(name))
    {
        return Ok(index.tensors.len());
    }
    let Some(MetadataValue::U16(number)) = metadata(index, "split.no") else {
        return Err(format!("GGUF shard {position} requires UINT16 split.no."));
    };
    if usize::from(*number) != position {
        return Err(format!(
            "GGUF shard {position} has out-of-order split.no {number}."
        ));
    }
    if !matches!(metadata(index, "split.count"), Some(MetadataValue::U16(count)) if usize::from(*count) == shard_count)
    {
        return Err(format!(
            "GGUF shard {position} split.count must equal {shard_count}."
        ));
    }
    let Some(MetadataValue::I32(count)) = metadata(index, "split.tensors.count") else {
        return Err(format!(
            "GGUF shard {position} requires INT32 split.tensors.count."
        ));
    };
    let total = u64::try_from(*count)
        .ok()
        .filter(|total| (1..=MAX_TENSORS).contains(total))
        .ok_or_else(|| format!("GGUF shard {position} has an invalid total tensor count."))?;
    usize::try_from(total).map_err(|error| error.to_string())
}

impl Inventory {
    fn append(
        &mut self,
        index: ParsedIndex,
        pin: ShardPin,
        shard_count: usize,
        deadline: Instant,
    ) -> crate::Result<()> {
        let position = self.shards.len();
        let total = declared_tensor_count(&index, position, shard_count)?;
        let architecture = metadata(&index, "general.architecture");
        if position == 0 {
            let Some(MetadataValue::String(architecture)) = architecture else {
                return Err("First GGUF shard requires general.architecture.".into());
            };
            if architecture.is_empty() {
                return Err("First GGUF shard requires a nonempty general.architecture.".into());
            }
            self.architecture.clone_from(architecture);
            self.tensor_count = total;
            for (name, entry) in index.metadata {
                checkpoint(deadline)?;
                let field = metadata_field(&name, entry)?;
                self.metadata.insert(name, field);
            }
        } else if architecture.is_some_and(
            |value| !matches!(value, MetadataValue::String(name) if *name == self.architecture),
        ) || total != self.tensor_count
        {
            return Err(format!(
                "GGUF shard {position} disagrees with the initial architecture or tensor total."
            ));
        }

        if index.tensors.len() > self.tensor_count - self.tensors.len() {
            return Err("GGUF shards exceed the declared tensor total.".into());
        }
        let tensor_count = index.tensors.len();
        for (name, descriptor) in index.tensors {
            checkpoint(deadline)?;
            match self.tensors.entry(name) {
                Entry::Occupied(entry) => {
                    return Err(format!(
                        "GGUF tensor {} occurs in more than one shard.",
                        entry.key()
                    ));
                }
                Entry::Vacant(entry) => {
                    entry.insert(Tensor {
                        shard: position,
                        type_id: descriptor.type_id,
                        dimensions: descriptor.dimensions,
                        offset: descriptor.offset,
                        bytes: descriptor.bytes,
                    });
                }
            }
        }
        self.shards.push(Shard {
            index: position,
            model_path: pin.model_path,
            bytes: pin.expected_bytes,
            sha256: pin.expected_sha256,
            tensor_count,
        });
        Ok(())
    }
}

pub(super) fn run(request: Request) -> crate::Result<Value> {
    if !(2..=MAX_SHARDS).contains(&request.shards.len()) {
        return Err(format!(
            "Provide 2 to {MAX_SHARDS} GGUF shards in split order."
        ));
    }
    inspect(request.shards, request.dialect, request.timeout_seconds)
}

pub(super) fn run_single(request: SingleRequest) -> crate::Result<Value> {
    inspect(
        vec![ShardPin {
            model_path: request.model_path,
            expected_bytes: request.expected_bytes,
            expected_sha256: request.expected_sha256,
        }],
        request.dialect,
        request.timeout_seconds,
    )
}

fn inspect(
    mut shards: Vec<ShardPin>,
    dialect: String,
    timeout_seconds: u64,
) -> crate::Result<Value> {
    let start = Instant::now();
    let total_bytes = validate(&mut shards, &dialect, timeout_seconds)?;
    let deadline = start + Duration::from_secs(timeout_seconds);
    let shard_count = shards.len();
    let mut inventory = Inventory {
        dialect,
        total_bytes,
        ..Inventory::default()
    };
    let mut guards = Vec::with_capacity(shard_count);
    for (position, pin) in shards.into_iter().enumerate() {
        let max_tensors = if position == 0 {
            MAX_TENSORS
        } else {
            u64::try_from(inventory.tensor_count - inventory.tensors.len())
                .map_err(|error| error.to_string())?
        };
        let (verified, index) = read_verified_index(
            &pin.model_path,
            pin.expected_bytes,
            &pin.expected_sha256,
            &index_policy(
                &inventory.dialect,
                position == 0 && shard_count > 1,
                max_tensors,
            ),
            deadline,
        )
        .map_err(|error| format!("GGUF shard {position}: {error}"))?;
        inventory.append(index, pin, shard_count, deadline)?;
        guards.push(verified);
    }
    if inventory.tensor_count != inventory.tensors.len() {
        return Err(format!(
            "GGUF set declares {} tensors but contains {}.",
            inventory.tensor_count,
            inventory.tensors.len()
        ));
    }
    let report = serde_json::to_value(inventory).map_err(|error| error.to_string())?;
    checkpoint(deadline)?;
    Ok(report)
}

#[cfg(all(test, windows))]
mod tests;
