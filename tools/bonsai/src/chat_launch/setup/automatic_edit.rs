//! Derive the frozen W2 recipe once for an installed, locked local PQ2
//! parent. Never change the user's separately protected stack selection.

use super::Request;
use crate::{Result, startup_cancel, startup_download};
use bonsai_cpu_policy::chat_startup::weight_edits::{self, Pin, Role};
use bonsai_cpu_policy::{Bonsai25Variant, DaisyRoseLoraArtifact};
use std::path::Path;

fn eligible(request: &Request, base: &str) -> bool {
    request.native_engine
        && base == Bonsai25Variant::Pq2.sha256()
        && !request.no_daisyrose_lora
        && request.daisyrose_lora.is_none()
        && request.extra_loras.is_empty()
        && request.compacted_ffn_plan.is_none()
        && request.ffn_compensation.is_none()
        && request.residual_direction.is_none()
        && !request.no_residual_direction
        && matches!(
            weight_edits::selection_path(&request.data_directory, Bonsai25Variant::Pq2)
                .try_exists(),
            Ok(false)
        )
}

fn cached(data: &Path, receipt: &Path) -> Option<Pin> {
    let bytes = crate::bounded_input::read_regular_file(
        receipt,
        weight_edits::MAX_SELECTION_BYTES,
        "Invalid local edit cache.",
    )
    .ok()?;
    let clear = bonsai_windows_credentials::unprotect_private_data_zeroizing(&bytes).ok()?;
    let pin = weight_edits::decode_automatic_daisyrose(&clear)?;
    let file = pin.path(data, Role::Adapter).ok()?;
    startup_download::cached_file_matches(&file, pin.bytes, &pin.sha256)
        .ok()?
        .then_some(pin)
}

pub(super) fn prepare(request: &Request, base: &str) -> Result<()> {
    if !eligible(request, base) {
        return Ok(());
    }
    let data = &request.data_directory;
    let Some(parent) = DaisyRoseLoraArtifact::pinned_for_base_sha256(data, base)?
        .filter(|parent| parent.default_enabled && !parent.has_remote_source())
    else {
        return Ok(());
    };
    let receipt = weight_edits::automatic_daisyrose_path(data);
    let _parents = startup_download::repair_parents(&receipt)?;
    let _lock = crate::startup_cache::lock_file(&receipt.with_added_extension("lock"))?;
    if cached(data, &receipt).is_some() {
        return Ok(());
    }
    // Bind the exact parent before parsing the factors. Leave the original
    // untouched, even if storage or cancellation interrupts publication.
    let _source =
        bonsai_artifacts::VerifiedFile::verify(&parent.path, parent.bytes, &parent.sha256)
            .map_err(|err| err.to_string())?;
    startup_cancel::checkpoint()?;
    let staging = crate::fs_guard::TempDirGuard::staging("DaisyRose")?;
    let candidate = staging.join("quarter.gguf");
    let replay = crate::lora_diff_audit::transform::prepare_w2(&parent.path, &candidate)?;
    startup_cancel::checkpoint()?;
    let pin = Pin {
        bytes: replay["candidateBytes"]
            .as_u64()
            .ok_or("Missing replay size.")?,
        sha256: replay["pins"]["candidateSha256"]
            .as_str()
            .ok_or("Missing replay pin.")?
            .into(),
    };
    let destination = pin.path(data, Role::Adapter)?;
    let clear = weight_edits::encode_automatic_daisyrose(pin.clone())?;
    startup_download::install_local(
        &candidate,
        &destination,
        pin.bytes,
        &pin.sha256,
        data,
        |file| {
            if !bonsai_artifacts::lora_adapter::matches_multi_rank_lora_metadata(
                file,
                pin.bytes,
                parent.max_rank,
                parent.target_count,
                &parent.dtype,
                bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
            )
            .map_err(|err| err.to_string())?
            {
                return Err("Unexpected generated DaisyRose geometry.".into());
            }
            Ok(())
        },
    )?;
    let sealed =
        bonsai_windows_credentials::protect_private_data(&clear).map_err(|err| err.to_string())?;
    startup_cancel::checkpoint()?;
    crate::fs_guard::write_atomic_bytes(&receipt, &sealed).map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn automatic_edit_requires_pq2_and_yields_to_saved_or_explicit_choices() -> Result<()> {
        let data = crate::bounded_input::ScratchDir::new("Bonsai-Automatic")?;
        let mut request: Request = serde_json::from_value(json!({
            "DataDirectory":data.path(),"RepositoryRoot":data.join("source"),
        }))
        .map_err(|err| err.to_string())?;
        let base = Bonsai25Variant::Pq2;
        assert!(eligible(&request, base.sha256()));
        assert!(!eligible(&request, Bonsai25Variant::Ptq1.sha256()));
        prepare(&request, base.sha256())?;
        assert!(!weight_edits::automatic_daisyrose_path(&data).exists());
        request.no_residual_direction = true;
        assert!(!eligible(&request, base.sha256()));
        request.no_residual_direction = false;
        request.no_daisyrose_lora = true;
        assert!(!eligible(&request, base.sha256()));
        request.no_daisyrose_lora = false;
        std::fs::write(
            weight_edits::selection_path(&data, base),
            weight_edits::encode(base, None)?,
        )
        .map_err(|err| err.to_string())?;
        assert!(!eligible(&request, base.sha256()));
        Ok(())
    }
}
