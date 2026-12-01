//! Donor and base safetensors index/shard-header provenance verification for `daisyrose-writer-basis`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use super::super::require;
use super::basis::{MAX_ADAPTER_BYTES, TargetExpectation};
use crate::identity::{hash_reader_checked, is_lower_hex};
use crate::lora_diff_audit::safetensors::{FloatDtype, ShardSource, swift_tensor_inventory};
use crate::lora_diff_audit::{
    DAISYROSE_REPO, DAISYROSE_REVISION, HUGGINGFACE_BASE_URL, QWEN38_REPO, QWEN38_REVISION,
};

const DEFAULT_TIME_BUDGET_SECONDS: u64 = 60;
const MAX_TIME_BUDGET_SECONDS: u64 = 300;
const EXPECTED_EXTRACTION_METHOD: &str = "rademacher-null-gavish-donoho-v1";
const EXPECTED_EDIT_METHOD: &str = "algebraic-multi-rank-edit-v1";
const HTTP_CONCURRENCY: usize = 2;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DonorProvenanceInput {
    kind: String,
    #[serde(default)]
    candidate_directory: Option<PathBuf>,
    #[serde(default)]
    base_directory: Option<PathBuf>,
    #[serde(default)]
    time_budget_seconds: Option<u64>,
    #[serde(default)]
    edit_parent_path: Option<PathBuf>,
}

pub(super) enum DonorSourceKind {
    PinnedDaisyRose,
    LocalDirectories {
        candidate_directory: PathBuf,
        base_directory: PathBuf,
    },
}

pub(super) struct DonorProvenanceRequest {
    pub(super) kind: DonorSourceKind,
    pub(super) time_budget_seconds: u64,
    pub(super) edit_parent_path: Option<PathBuf>,
}

pub(super) fn parse_request(value: &Value) -> crate::Result<Option<DonorProvenanceRequest>> {
    let Some(raw) = value.get("donorProvenance") else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let parsed: DonorProvenanceInput = serde_json::from_value(raw.clone())
        .map_err(|e| format!("Invalid donorProvenance request: {e}"))?;
    let time_budget_seconds = parsed
        .time_budget_seconds
        .unwrap_or(DEFAULT_TIME_BUDGET_SECONDS);
    require(
        (1..=MAX_TIME_BUDGET_SECONDS).contains(&time_budget_seconds),
        "donorProvenance.timeBudgetSeconds must be within 1..=300",
    )?;
    if let Some(parent_path) = parsed.edit_parent_path.as_ref() {
        crate::bounded_input::validate_plain_absolute(parent_path)?;
    }
    let kind = match parsed.kind.as_str() {
        "pinned-daisyrose" => {
            require(
                parsed.candidate_directory.is_none() && parsed.base_directory.is_none(),
                "donorProvenance pinned-daisyrose rejects candidateDirectory/baseDirectory",
            )?;
            DonorSourceKind::PinnedDaisyRose
        }
        "local-directories" => {
            let candidate_directory = parsed
                .candidate_directory
                .ok_or("donorProvenance local-directories requires candidateDirectory")?;
            let base_directory = parsed
                .base_directory
                .ok_or("donorProvenance local-directories requires baseDirectory")?;
            crate::bounded_input::validate_plain_absolute(&candidate_directory)?;
            crate::bounded_input::validate_plain_absolute(&base_directory)?;
            DonorSourceKind::LocalDirectories {
                candidate_directory,
                base_directory,
            }
        }
        other => {
            return Err(format!(
                "Unsupported donorProvenance.kind '{other}'; expected 'pinned-daisyrose' or 'local-directories'"
            ));
        }
    };
    Ok(Some(DonorProvenanceRequest {
        kind,
        time_budget_seconds,
        edit_parent_path: parsed.edit_parent_path,
    }))
}

struct VerifiedLineage<'a> {
    candidate_index_sha256: &'a str,
    base_index_sha256: &'a str,
    edit_parent_sha256: &'a str,
}

fn lineage_str<'a>(
    lineage: &'a serde_json::Map<String, Value>,
    key: &str,
) -> crate::Result<&'a str> {
    lineage
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Adapter lineage missing string bonsai.composition.{key}"))
}

fn validate_lineage(
    lineage: &serde_json::Map<String, Value>,
) -> crate::Result<VerifiedLineage<'_>> {
    require(
        lineage_str(lineage, "method")? == EXPECTED_EXTRACTION_METHOD,
        "Adapter lineage bonsai.composition.method differs from pinned DaisyRose extraction",
    )?;
    require(
        lineage_str(lineage, "candidate_repo")? == DAISYROSE_REPO
            && lineage_str(lineage, "candidate_revision")? == DAISYROSE_REVISION,
        "Adapter lineage disagrees with pinned RadixArk/DaisyRose-27B donor revision",
    )?;
    require(
        lineage_str(lineage, "base_repo")? == QWEN38_REPO
            && lineage_str(lineage, "base_revision")? == QWEN38_REVISION,
        "Adapter lineage disagrees with pinned Qwen/Qwen3.8-27B base revision",
    )?;
    let candidate_index_sha256 = lineage_str(lineage, "candidate_index_sha256")?;
    let base_index_sha256 = lineage_str(lineage, "base_index_sha256")?;
    let edit_parent_sha256 = lineage_str(lineage, "edit_parent_sha256")?;
    require(
        is_lower_hex(candidate_index_sha256, 64)
            && is_lower_hex(base_index_sha256, 64)
            && is_lower_hex(edit_parent_sha256, 64),
        "Adapter lineage contains invalid SHA-256 digest",
    )?;
    require(
        lineage_str(lineage, "edit_method")? == EXPECTED_EDIT_METHOD,
        "Adapter lineage bonsai.composition.edit_method differs from algebraic-multi-rank-edit-v1",
    )?;
    Ok(VerifiedLineage {
        candidate_index_sha256,
        base_index_sha256,
        edit_parent_sha256,
    })
}

fn verify_edit_parent(path: &std::path::Path, expected_sha256: &str) -> crate::Result<bool> {
    let mut file = crate::bounded_input::open_regular_file(path)?;
    let bytes = file.metadata().map_err(|e| e.to_string())?.len();
    require(
        (1..=MAX_ADAPTER_BYTES).contains(&bytes),
        "Adapter edit parent file size is out of bounds",
    )?;
    let (actual_bytes, actual_sha256) = hash_reader_checked(
        &mut file,
        Some(bytes),
        Some(expected_sha256),
        &mut crate::startup_cancel::checkpoint,
    )?;
    require(
        actual_bytes == bytes && actual_sha256 == expected_sha256,
        "Adapter edit parent SHA-256 disagrees with bonsai.composition.edit_parent_sha256",
    )?;
    Ok(true)
}

fn verify_target_descriptor(
    source: &ShardSource,
    index: &crate::lora_diff_audit::safetensors::SafetensorsIndex,
    hf_name: &str,
    target: &TargetExpectation,
    label: &str,
    deadline: Instant,
    shards: &mut BTreeSet<String>,
) -> crate::Result<()> {
    let shard = index
        .weight_map
        .get(hf_name)
        .ok_or_else(|| format!("{label} safetensors index missing tensor '{hf_name}'"))?;
    source.ensure_shard_header(shard, deadline)?;
    shards.insert(shard.clone());
    let desc = source.descriptor(shard, hf_name)?;
    require(
        desc.float_dtype()? == FloatDtype::Bf16,
        &format!("{label} tensor '{hf_name}' must have BF16 dtype"),
    )?;
    let expected_shape = [target.out_features, target.in_features];
    require(
        desc.shape.as_slice() == expected_shape,
        &format!(
            "{label} tensor '{hf_name}' shape {:?} disagrees with expected transposed PQ2 shape {:?}",
            desc.shape, expected_shape
        ),
    )?;
    let expected_bytes = u64::try_from(target.out_features)
        .ok()
        .and_then(|rows| rows.checked_mul(u64::try_from(target.in_features).ok()?))
        .and_then(|elems| elems.checked_mul(2))
        .ok_or("Expected BF16 byte count overflow")?;
    let actual_bytes = desc
        .abs_end
        .checked_sub(desc.abs_begin)
        .ok_or("Invalid safetensors tensor byte range")?;
    require(
        actual_bytes == expected_bytes,
        &format!(
            "{label} tensor '{hf_name}' byte length {actual_bytes} disagrees with {expected_bytes}"
        ),
    )?;
    Ok(())
}

pub(super) fn verify_donor_provenance(
    spec: &DonorProvenanceRequest,
    lineage: &serde_json::Map<String, Value>,
    targets: &[TargetExpectation],
) -> crate::Result<Value> {
    let checked_lineage = validate_lineage(lineage)?;
    let edit_parent_verified = match spec.edit_parent_path.as_deref() {
        Some(path) => verify_edit_parent(path, checked_lineage.edit_parent_sha256)?,
        None => false,
    };

    let (kind_label, candidate_source, base_source) = match &spec.kind {
        DonorSourceKind::PinnedDaisyRose => (
            "pinned-daisyrose",
            ShardSource::https(
                HUGGINGFACE_BASE_URL.to_owned(),
                DAISYROSE_REPO.to_owned(),
                DAISYROSE_REVISION.to_owned(),
                HTTP_CONCURRENCY,
            )?,
            ShardSource::https(
                HUGGINGFACE_BASE_URL.to_owned(),
                QWEN38_REPO.to_owned(),
                QWEN38_REVISION.to_owned(),
                HTTP_CONCURRENCY,
            )?,
        ),
        DonorSourceKind::LocalDirectories {
            candidate_directory,
            base_directory,
        } => (
            "local-directories",
            ShardSource::local(candidate_directory.clone())?,
            ShardSource::local(base_directory.clone())?,
        ),
    };

    let deadline = Instant::now() + Duration::from_secs(spec.time_budget_seconds);
    let candidate_index = candidate_source.fetch_index(deadline)?;
    require(
        candidate_index.sha256 == checked_lineage.candidate_index_sha256,
        "Candidate donor model.safetensors.index.json SHA-256 disagrees with adapter lineage",
    )?;
    let base_index = base_source.fetch_index(deadline)?;
    require(
        base_index.sha256 == checked_lineage.base_index_sha256,
        "Base Qwen model.safetensors.index.json SHA-256 disagrees with adapter lineage",
    )?;

    let inventory: BTreeMap<String, String> = swift_tensor_inventory()
        .into_iter()
        .map(|item| (item.gguf_name, item.hf_name))
        .collect();
    let mut candidate_shards = BTreeSet::new();
    let mut base_shards = BTreeSet::new();
    let mut family_counts = BTreeMap::<&'static str, usize>::new();

    for target in targets {
        crate::startup_cancel::checkpoint()?;
        require(
            Instant::now() <= deadline,
            "Donor provenance verification time budget exceeded",
        )?;
        let hf_name = inventory
            .get(&target.name)
            .ok_or_else(|| format!("Target '{}' has no HF safetensors mapping", target.name))?;
        verify_target_descriptor(
            &candidate_source,
            &candidate_index,
            hf_name,
            target,
            "Donor",
            deadline,
            &mut candidate_shards,
        )?;
        verify_target_descriptor(
            &base_source,
            &base_index,
            hf_name,
            target,
            "Base",
            deadline,
            &mut base_shards,
        )?;
        *family_counts.entry(target.family).or_insert(0) += 1;
    }

    Ok(json!({
        "kind": kind_label,
        "candidateRepo": DAISYROSE_REPO,
        "candidateRevision": DAISYROSE_REVISION,
        "baseRepo": QWEN38_REPO,
        "baseRevision": QWEN38_REVISION,
        "candidateIndexSha256": candidate_index.sha256,
        "baseIndexSha256": base_index.sha256,
        "verifiedTargetCount": targets.len(),
        "candidateShardHeaderCount": candidate_shards.len(),
        "baseShardHeaderCount": base_shards.len(),
        "candidateTransferredBytes": candidate_source.transferred_bytes(),
        "baseTransferredBytes": base_source.transferred_bytes(),
        "editParentSha256": checked_lineage.edit_parent_sha256,
        "editParentVerified": edit_parent_verified,
        "familyVerifiedCounts": family_counts,
    }))
}
