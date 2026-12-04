//! Intake for digest-pinned, numbered GGUF partitions of one model.

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_gguf::{IndexPolicy, MetadataValue, ParsedIndex, read_index_cancellable};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const MAX_SHARDS: usize = 64;
const MAX_TENSORS: u64 = 100_000;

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

#[derive(Default, Serialize)]
#[serde(rename_all = "PascalCase")]
struct Inventory {
    dialect: String,
    architecture: String,
    tensor_count: usize,
    total_bytes: u64,
    shards: Vec<Shard>,
    tensors: BTreeMap<String, Tensor>,
}

impl Request {
    fn validate(&mut self) -> crate::Result<u64> {
        if !(2..=MAX_SHARDS).contains(&self.shards.len()) {
            return Err(format!(
                "Provide 2 to {MAX_SHARDS} GGUF shards in split order."
            ));
        }
        if self.dialect != "Stock" && self.dialect != super::PRISM {
            return Err("Use Stock or the explicitly pinned Prism dialect.".into());
        }
        if !(1..=3600).contains(&self.timeout_seconds) {
            return Err("GGUF inspection timeout must be between 1 and 3600 seconds.".into());
        }

        let mut total_bytes = 0_u64;
        let mut paths = BTreeSet::<&Path>::new();
        for shard in &mut self.shards {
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
}

fn checkpoint(deadline: Instant) -> crate::Result<()> {
    if Instant::now() >= deadline {
        return Err("GGUF split inspection exceeded its aggregate deadline.".into());
    }
    crate::startup_cancel::checkpoint()
}

fn index_policy(dialect: &str, first: bool, max_tensors: u64) -> IndexPolicy<'static> {
    IndexPolicy {
        allow_zero_tensors: first,
        allow_zero_metadata: false,
        max_file_bytes: i64::MAX.unsigned_abs(),
        max_tensors,
        max_metadata: 10_000,
        max_key_bytes: 1024,
        kv_overhead_bytes: 96,
        tensor_overhead_bytes: 128,
        retain_string_array: |_| false,
        prism_dialect: dialect == super::PRISM,
        ..IndexPolicy::new()
    }
}

fn metadata<'a>(index: &'a ParsedIndex, key: &str) -> Option<&'a MetadataValue> {
    index.metadata.get(key)?.as_metadata()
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
        let Some(MetadataValue::U16(number)) = metadata(&index, "split.no") else {
            return Err(format!("GGUF shard {position} requires UINT16 split.no."));
        };
        if usize::from(*number) != position {
            return Err(format!(
                "GGUF shard {position} has out-of-order split.no {number}."
            ));
        }
        if !matches!(metadata(&index, "split.count"), Some(MetadataValue::U16(count)) if usize::from(*count) == shard_count)
        {
            return Err(format!(
                "GGUF shard {position} split.count must equal {shard_count}."
            ));
        }
        let Some(MetadataValue::I32(count)) = metadata(&index, "split.tensors.count") else {
            return Err(format!(
                "GGUF shard {position} requires INT32 split.tensors.count."
            ));
        };
        let total = u64::try_from(*count)
            .ok()
            .filter(|total| (1..=MAX_TENSORS).contains(total))
            .ok_or_else(|| format!("GGUF shard {position} has an invalid total tensor count."))?;
        let total = usize::try_from(total).map_err(|error| error.to_string())?;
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

pub(super) fn run(mut request: Request) -> crate::Result<Value> {
    let start = Instant::now();
    let total_bytes = request.validate()?;
    let deadline = start + Duration::from_secs(request.timeout_seconds);
    let shard_count = request.shards.len();
    let mut inventory = Inventory {
        dialect: request.dialect,
        total_bytes,
        ..Inventory::default()
    };
    let mut guards = Vec::with_capacity(shard_count);
    for (position, pin) in request.shards.into_iter().enumerate() {
        let verified = VerifiedFile::verify_with(
            &pin.model_path,
            pin.expected_bytes,
            &pin.expected_sha256,
            || checkpoint(deadline).map_err(|_| ArtifactError::Cancelled),
        );
        checkpoint(deadline)?;
        let verified = verified.map_err(|error| format!("GGUF shard {position}: {error}"))?;
        let mut file = verified
            .file()
            .ok_or("Missing verified GGUF file handle.")?;
        let max_tensors = if position == 0 {
            MAX_TENSORS
        } else {
            u64::try_from(inventory.tensor_count - inventory.tensors.len())
                .map_err(|error| error.to_string())?
        };
        let result = read_index_cancellable(
            &mut file,
            pin.expected_bytes,
            &index_policy(&inventory.dialect, position == 0, max_tensors),
            &mut || checkpoint(deadline).is_err(),
        );
        checkpoint(deadline)?;
        let index = result.map_err(|error| format!("GGUF shard {position}: {error}"))?;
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
