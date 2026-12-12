//! A device-local default graph. Only content identities cross the settings boundary.
//! Files are always resolved below the selected data directory.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{Bonsai25Variant, MAX_EXTRA_LORAS, pinned_prism_version};

/// Upper bound for the protected selection record, including DPAPI framing.
pub const MAX_SELECTION_BYTES: u64 = 16_384;

/// Role determines the only allowed name in an object's cache directory.
#[derive(Clone, Copy)]
pub enum Role {
    /// Primary or stacked adapter.
    Adapter,
    /// Structured omission plan.
    Plan,
    /// Frozen recovery factors.
    Recovery,
    /// Native v2 steering bundle.
    Steering,
}

/// Identity determined at installation, checked again by the broker.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Pin {
    /// Exact file length.
    pub bytes: u64,
    /// Lowercase digest of the complete artifact.
    pub sha256: String,
}

impl Pin {
    /// Returns the fixed cache location after validating the digest component.
    ///
    /// # Errors
    /// Rejects empty artifacts and noncanonical digests.
    pub fn path(&self, data: &Path, role: Role) -> Result<PathBuf, String> {
        if self.bytes == 0
            || self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        {
            return Err("Invalid weight edit identity.".into());
        }
        Ok(data
            .join("weight-edits")
            .join(&self.sha256)
            .join(match role {
                Role::Adapter => "adapter.gguf",
                Role::Plan => "plan.json",
                Role::Recovery => "recovery.json",
                Role::Steering => "steering.sb2str02",
            }))
    }
}

/// One complete composition. A missing primary means adapter-free slot zero,
/// even if a separately installed DaisyRose exists.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Stack {
    /// Primary adapter in slot zero.
    pub primary: Option<Pin>,
    /// Additional adapters, in slot order.
    pub extras: Vec<Pin>,
    /// Compacted FFN plan.
    pub plan: Option<Pin>,
    /// Optional recovery for the selected plan.
    pub recovery: Option<Pin>,
    /// Optional v2 steering bundle.
    pub steering: Option<Pin>,
}

impl Stack {
    /// Iterate in the same order as the launcher.
    pub fn pins(&self) -> impl Iterator<Item = (&Pin, Role)> {
        self.primary
            .iter()
            .chain(&self.extras)
            .map(|p| (p, Role::Adapter))
            .chain(self.plan.iter().map(|p| (p, Role::Plan)))
            .chain(self.recovery.iter().map(|p| (p, Role::Recovery)))
            .chain(self.steering.iter().map(|p| (p, Role::Steering)))
    }

    fn validate(&self, variant: Bonsai25Variant) -> Result<(), String> {
        if self.extras.len() > MAX_EXTRA_LORAS
            || (self.recovery.is_some() && self.plan.is_none())
            || self.pins().next().is_none()
        {
            return Err("Incomplete or oversized weight edit selection.".into());
        }
        let mut digests = BTreeSet::new();
        let lock = crate::DaisyRoseLoraLock::compiled()?;
        for (pin, role) in self.pins() {
            pin.path(Path::new(""), role)?;
            if !digests.insert(&pin.sha256) {
                return Err("Repeated weight edit digest.".into());
            }
            if pin.sha256 == lock.sha256 && variant.sha256() != lock.base_model_sha256 {
                return Err("The pinned DaisyRose adapter targets a different base.".into());
            }
        }
        Ok(())
    }
}

/// Fixed per-representation settings location, independent of artifact paths.
#[must_use]
pub fn selection_path(data: &Path, variant: Bonsai25Variant) -> PathBuf {
    data.join(format!("weight-edits-{}.dpapi", variant.as_str()))
}

/// A disposable cache of the frozen quarter-density A-factor edit. It is
/// separate from the user's selected stack, including an explicit opt-out.
#[must_use]
pub fn automatic_daisyrose_path(data: &Path) -> PathBuf {
    data.join("weight-edits-pq2-w2.dpapi")
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AutomaticDaisyRose {
    recipe: String,
    prism_version: String,
    base_sha256: String,
    parent_sha256: String,
    candidate: Pin,
}

impl AutomaticDaisyRose {
    fn current(candidate: Pin) -> Result<Self, String> {
        let parent = crate::DaisyRoseLoraLock::compiled()?;
        let variant = Bonsai25Variant::Pq2;
        candidate.path(Path::new(""), Role::Adapter)?;
        if parent.source.is_some()
            || parent.base_model_sha256 != variant.sha256()
            || parent.verified_copy_scale_tenths(variant.sha256(), &parent.sha256) == 0
            || parent.sha256 == candidate.sha256
            || candidate.bytes > parent.bytes.saturating_add(1024 * 1024)
        {
            return Err("Invalid local DaisyRose derivation.".into());
        }
        Ok(Self {
            recipe: "w2-quarter-a-f16-v1".into(),
            prism_version: pinned_prism_version().ok_or("Missing pinned runtime.")?,
            base_sha256: parent.base_model_sha256,
            parent_sha256: parent.sha256,
            candidate,
        })
    }
}

/// Encode the replayed local edit for user-scoped protection.
///
/// # Errors
/// Rejects invalid pins or an inapplicable parent lock.
pub fn encode_automatic_daisyrose(candidate: Pin) -> Result<Vec<u8>, String> {
    serde_json::to_vec(&AutomaticDaisyRose::current(candidate)?).map_err(|err| err.to_string())
}

/// Recover a cache pin only for the current recipe, parent, base and runtime.
/// The caller must independently verify the actual GGUF bytes.
#[must_use]
pub fn decode_automatic_daisyrose(clear: &[u8]) -> Option<Pin> {
    let saved: AutomaticDaisyRose = serde_json::from_slice(clear).ok()?;
    (saved == AutomaticDaisyRose::current(saved.candidate.clone()).ok()?).then_some(saved.candidate)
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Selection {
    schema_version: u32,
    base_model_sha256: String,
    prism_version: String,
    stack: Option<Stack>,
}

/// Encode a validated selection for user-scoped protection and atomic publication.
/// Passing `None` restores ordinary discovery without deleting installed files.
///
/// # Errors
/// Rejects invalid selection geometry or an unavailable runtime identity.
pub fn encode(variant: Bonsai25Variant, stack: Option<Stack>) -> Result<Vec<u8>, String> {
    if let Some(stack) = &stack {
        stack.validate(variant)?;
    }
    serde_json::to_vec(&Selection {
        schema_version: 1,
        base_model_sha256: variant.sha256().to_owned(),
        prism_version: pinned_prism_version().ok_or("Missing pinned runtime.")?,
        stack,
    })
    .map_err(|err| err.to_string())
}

/// Decode unprotected settings. Runtime upgrades restore the ordinary selection
/// until the stack has been installed against that version.
///
/// # Errors
/// Rejects malformed settings, crossed base identities and invalid compositions.
pub fn decode(bytes: &[u8], variant: Bonsai25Variant) -> Result<Option<Stack>, String> {
    let saved: Selection =
        serde_json::from_slice(bytes).map_err(|_| "Invalid weight edit settings.".to_owned())?;
    if saved.schema_version != 1 || saved.base_model_sha256 != variant.sha256() {
        return Err("Weight edit settings do not match the selected model.".into());
    }
    if pinned_prism_version().as_ref() != Some(&saved.prism_version) {
        return Ok(None);
    }
    if let Some(stack) = &saved.stack {
        stack.validate(variant)?;
    }
    Ok(saved.stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_daisyrose_is_distinct_from_explicit_choices_and_binds_the_recipe()
    -> Result<(), String> {
        let pin = Pin {
            bytes: 4096,
            sha256: "d".repeat(64),
        };
        let raw = encode_automatic_daisyrose(pin.clone())?;
        assert_eq!(decode_automatic_daisyrose(&raw), Some(pin));
        let variant = Bonsai25Variant::Pq2;
        assert!(decode(&raw, variant).is_err());
        assert!(decode_automatic_daisyrose(&encode(variant, None)?).is_none());
        for key in ["baseSha256", "parentSha256", "recipe", "prismVersion"] {
            let mut value: serde_json::Value =
                serde_json::from_slice(&raw).map_err(|err| err.to_string())?;
            value[key] = serde_json::json!("different");
            assert!(decode_automatic_daisyrose(value.to_string().as_bytes()).is_none());
        }
        Ok(())
    }

    #[test]
    fn local_weight_edits_pin_model_runtime_and_unique_immutable_objects() -> Result<(), String> {
        let pq2 = Bonsai25Variant::Pq2;
        let pin = Pin {
            bytes: 10,
            sha256: "1".repeat(64),
        };
        let mut stack = Stack {
            primary: Some(pin.clone()),
            extras: vec![],
            plan: None,
            recovery: None,
            steering: None,
        };
        let encoded = encode(pq2, Some(stack.clone()))?;
        assert_eq!(decode(&encoded, pq2)?, Some(stack.clone()));
        assert!(decode(&encoded, Bonsai25Variant::Ptq1).is_err());
        let mut old: Selection = serde_json::from_slice(&encoded).map_err(|err| err.to_string())?;
        old.prism_version = "0.0.1".into();
        assert_eq!(
            decode(
                &serde_json::to_vec(&old).map_err(|err| err.to_string())?,
                pq2
            )?,
            None
        );
        assert_eq!(decode(&encode(pq2, None)?, pq2)?, None);
        stack.extras.push(pin.clone());
        assert!(encode(pq2, Some(stack.clone())).is_err());
        stack.extras.clear();
        stack.primary = None;
        stack.recovery = Some(pin);
        assert!(encode(pq2, Some(stack)).is_err());
        let bad = Pin {
            bytes: 10,
            sha256: "../".repeat(21) + "0",
        };
        assert!(bad.path(Path::new("data"), Role::Adapter).is_err());
        Ok(())
    }
}
