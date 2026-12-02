//! Windows locking and file mapping for the LoRA adapter verifier.

use std::{
    collections::BTreeSet,
    io::{Seek, SeekFrom},
    path::Path,
};

use super::{
    MultiRankEnvelope, VerifiedMultiRankAdapter,
    format::{
        parse_gguf_header, scan_mapped_spans_finite, validate_header_and_pairs,
        verify_locked_file_stream, verify_mapped_padding_zeros,
    },
};
use crate::{ArtifactError, hold_ancestors, open_locked_file_with_access};

pub(super) fn verify(
    path: &Path,
    max_rank_limit: u16,
    max_bytes: u64,
    envelope: MultiRankEnvelope,
) -> Result<VerifiedMultiRankAdapter, ArtifactError> {
    if max_rank_limit == 0 || max_bytes == 0 {
        return Err(ArtifactError::Configuration);
    }
    let mut checkpoint = || Ok(());
    let mut handles = Vec::new();
    let mut held_ancestors = BTreeSet::new();
    hold_ancestors(path, &mut handles, &mut held_ancestors, &mut checkpoint)?;
    let mut file = open_locked_file_with_access(path, true)?;
    let file_len = file.metadata().map_err(|_| ArtifactError::Path)?.len();
    if file_len == 0 || file_len > max_bytes {
        return Err(ArtifactError::Identity);
    }

    let (sha256, plan) = if let Some(mapped) =
        bonsai_windows_credentials::MappedLockedFile::try_open(&file, file_len)
    {
        let mapped_bytes = mapped.as_bytes();
        let parsed = parse_gguf_header(mapped_bytes, file_len)?;
        let plan = validate_header_and_pairs(&parsed, file_len, max_rank_limit, envelope)?;
        let (sha_result, scan_result) = std::thread::scope(|scope| {
            let hash_task = || {
                bonsai_windows_credentials::hash_mapped_bytes(mapped_bytes, &mut || Ok(()), |_| {
                    ArtifactError::Identity
                })
            };
            if let Ok(hash_handle) = std::thread::Builder::new()
                .name("lora-sha256".into())
                .spawn_scoped(scope, hash_task)
            {
                let scan_result = scan_mapped_spans_finite(mapped_bytes, &plan.spans)
                    .and_then(|()| verify_mapped_padding_zeros(mapped_bytes, &plan.padding_ranges));
                let hash_result = hash_handle.join().unwrap_or(Err(ArtifactError::Identity));
                (hash_result, scan_result)
            } else {
                let scan_result = scan_mapped_spans_finite(mapped_bytes, &plan.spans)
                    .and_then(|()| verify_mapped_padding_zeros(mapped_bytes, &plan.padding_ranges));
                let hash_result = hash_task();
                (hash_result, scan_result)
            }
        });
        drop(mapped);
        scan_result?;
        let sha256 = crate::digest_hex(sha_result?);
        (sha256, plan)
    } else {
        verify_locked_file_stream(&mut file, file_len, max_rank_limit, envelope)?
    };

    file.seek(SeekFrom::Start(0))
        .map_err(|_| ArtifactError::Identity)?;
    handles.push(file);

    Ok(VerifiedMultiRankAdapter {
        path: path.to_owned(),
        bytes: file_len,
        sha256,
        max_rank: plan.max_rank,
        target_count: plan.target_count,
        payload_bytes: plan.payload_bytes,
        uniform_factor_dtype: plan.uniform_factor_dtype,
        envelope,
        _handles: handles,
    })
}
