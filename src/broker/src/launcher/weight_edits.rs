//! Resolve a locally installed composition after model selection. Explicit options
//! replace it as a unit so a comparison never acquires a subset of the saved edits.

use std::io::{self, Read as _};

use bonsai_cpu_policy::chat_startup::weight_edits::{self, MAX_SELECTION_BYTES, Role, Stack};

use super::{LaunchConfig, LaunchError, VerifiedLaunchGuards};

impl LaunchConfig {
    /// A local derived edit is optional and sheddable just like its parent.
    /// Explicit graphs, a saved selection, or a deactivation take precedence.
    pub(super) fn automatic_daisyrose(
        &self,
        parent: &bonsai_cpu_policy::DaisyRoseLoraArtifact,
    ) -> Option<bonsai_cpu_policy::DaisyRoseLoraArtifact> {
        let pq2 = bonsai_cpu_policy::Bonsai25Variant::Pq2;
        if parent.has_remote_source()
            || !parent.default_enabled
            || parent.base_model_sha256 != pq2.sha256()
            || self.residual_direction.is_some()
            || self.no_residual_direction
            || weight_edits::selection_path(&self.data, pq2)
                .try_exists()
                .ok()?
        {
            return None;
        }
        let path = weight_edits::automatic_daisyrose_path(&self.data);
        let meta = std::fs::symlink_metadata(&path).ok()?;
        if !meta.is_file()
            || bonsai_artifacts::is_redirect(&meta)
            || !(1..=MAX_SELECTION_BYTES).contains(&meta.len())
        {
            return None;
        }
        let mut bytes = Vec::new();
        bonsai_artifacts::open_locked_file(&path)
            .ok()?
            .take(MAX_SELECTION_BYTES + 1)
            .read_to_end(&mut bytes)
            .ok()?;
        if u64::try_from(bytes.len()).ok()? != meta.len() {
            return None;
        }
        let clear = bonsai_windows_credentials::unprotect_private_data_zeroizing(&bytes).ok()?;
        let pin = weight_edits::decode_automatic_daisyrose(&clear)?;
        Some(bonsai_cpu_policy::DaisyRoseLoraArtifact {
            path: pin.path(&self.data, Role::Adapter).ok()?,
            filename: "adapter.gguf".into(),
            bytes: pin.bytes,
            sha256: pin.sha256,
            ..parent.clone()
        })
    }

    pub(super) fn select_installed_edits(&mut self) -> Result<bool, LaunchError> {
        let Some(variant) = self.bonsai25_variant() else {
            return Ok(false);
        };
        if !self.uses_native_engine()
            || self.daisyrose_lora.is_some()
            || self.no_daisyrose_lora
            || !self.extra_loras.is_empty()
            || self.compacted_ffn_plan.is_some()
            || self.ffn_compensation.is_some()
            || self.residual_direction.is_some()
            || self.no_residual_direction
        {
            return Ok(false);
        }
        let path = weight_edits::selection_path(&self.data, variant);
        match std::fs::symlink_metadata(&path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Ok(meta)
                if meta.is_file()
                    && !bonsai_artifacts::is_redirect(&meta)
                    && (1..=MAX_SELECTION_BYTES).contains(&meta.len()) => {}
            _ => return Err(LaunchError::Adapter),
        }
        let mut bytes = Vec::new();
        let len = bonsai_artifacts::open_locked_file(&path)
            .map_err(|_| LaunchError::Adapter)?
            .take(MAX_SELECTION_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| LaunchError::Adapter)?;
        if u64::try_from(len).map_err(|_| LaunchError::Adapter)? > MAX_SELECTION_BYTES {
            return Err(LaunchError::Adapter);
        }
        let clear = bonsai_windows_credentials::unprotect_private_data_zeroizing(&bytes)
            .map_err(|_| LaunchError::Adapter)?;
        let Some(stack) =
            weight_edits::decode(&clear, variant).map_err(|_| LaunchError::Adapter)?
        else {
            return Ok(false);
        };
        let resolve = |pin: &weight_edits::Pin, role| {
            pin.path(&self.data, role).map_err(|_| LaunchError::Adapter)
        };
        self.daisyrose_lora = stack
            .primary
            .as_ref()
            .map(|p| resolve(p, Role::Adapter))
            .transpose()?;
        self.no_daisyrose_lora = self.daisyrose_lora.is_none();
        self.extra_loras = stack
            .extras
            .iter()
            .map(|p| resolve(p, Role::Adapter))
            .collect::<Result<_, _>>()?;
        self.compacted_ffn_plan = stack
            .plan
            .as_ref()
            .map(|p| resolve(p, Role::Plan))
            .transpose()?;
        self.ffn_compensation = stack
            .recovery
            .as_ref()
            .map(|p| resolve(p, Role::Recovery))
            .transpose()?;
        self.residual_direction = stack
            .steering
            .as_ref()
            .map(|p| resolve(p, Role::Steering))
            .transpose()?;
        self.no_residual_direction = self.residual_direction.is_none();
        self.installed_edits = Some(stack);
        Ok(true)
    }
}

impl VerifiedLaunchGuards {
    pub(super) fn confirm_installed_edits(&self, stack: &Stack) -> Result<(), LaunchError> {
        let matches = |adapter: &super::VerifiedDaisyRose, pin: &weight_edits::Pin| {
            adapter.guard.bytes() == pin.bytes && adapter.guard.sha256() == pin.sha256
        };
        if self.daisyrose.is_some() != stack.primary.is_some()
            || self
                .daisyrose
                .as_ref()
                .zip(stack.primary.as_ref())
                .is_some_and(|(a, p)| !matches(a, p))
            || self.extra_loras.len() != stack.extras.len()
            || self
                .extra_loras
                .iter()
                .zip(&stack.extras)
                .any(|(a, p)| !matches(a, p))
            || self.residual_projection.is_some() != stack.steering.is_some()
            || self
                .residual_projection
                .as_ref()
                .zip(stack.steering.as_ref())
                .is_some_and(|(v, p)| !v.is_v2 || v.bytes != p.bytes || v.sha256 != p.sha256)
        {
            return Err(LaunchError::Adapter);
        }
        // The original launch guards keep these JSON files immutable through
        // worker shutdown. Check the saved identities while those guards are held.
        for (file, pin) in [
            (&self.compacted_ffn_plan, &stack.plan),
            (&self.ffn_compensation, &stack.recovery),
        ] {
            match (file, pin) {
                (Some((path, _)), Some(pin)) => {
                    bonsai_artifacts::VerifiedFile::verify(path, pin.bytes, &pin.sha256)
                        .map_err(|_| LaunchError::Adapter)?;
                }
                (None, None) => {}
                _ => return Err(LaunchError::Adapter),
            }
        }
        Ok(())
    }
}
