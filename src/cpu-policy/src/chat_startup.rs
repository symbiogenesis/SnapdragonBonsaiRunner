//! Private native launcher response after model or speech preparation.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{Bonsai25Variant, NariqVariant};

/// Negotiates the private response while preserving mixed-version startup.
#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
pub enum PreparedOutput {
    /// The launcher can return a typed response if the UI requests it.
    #[serde(rename = "prepared-v1")]
    AdvertisedV1,
    /// The UI understands this response and requests it for this stage.
    #[serde(rename = "use-prepared-v1")]
    SelectedV1,
    /// An unknown response version leaves the legacy response in use.
    #[serde(other)]
    Unknown,
}

/// Typed output envelope with an explicit, private response version.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct PreparedResponse {
    /// Current completed preparation stages return this configuration.
    pub configuration_v1: PreparedChat,
}

/// Fixed response selected by both the launcher and the UI.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct PreparedChat {
    /// Prepared broker image.
    pub broker: PathBuf,
    /// Provisioned user data directory.
    pub data: PathBuf,
    /// Current owned preparation directory.
    pub evidence: PathBuf,
    /// Local broker frontend port.
    pub frontend_port: u16,
    /// Local backend port.
    pub backend_port: u16,
    /// Require the broker's private pipe.
    pub require_broker_pipe: bool,
    /// Explicit DaisyRose adapter.
    pub daisyrose_lora: Option<PathBuf>,
    /// Disable DaisyRose discovery and application.
    pub no_daisyrose_lora: bool,
    /// Explicit residual direction.
    pub residual_direction: Option<PathBuf>,
    /// Disable residual direction use.
    pub no_residual_direction: bool,
    /// Disable the vision projector.
    pub no_mmproj: bool,
    /// Selected Bonsai 2.5 representation.
    pub bonsai25_variant: Option<Bonsai25Variant>,
    /// Explicit NariQ representation.
    pub nariq_variant: Option<NariqVariant>,
    /// Effective native decode row workers.
    pub native_row_workers: u8,
    /// Canonical prompt reuse policy spelling.
    pub prompt_reuse: Option<String>,
    /// Explicit prompt reuse checkpoint count.
    pub prompt_reuse_checkpoints: Option<u8>,
    /// Explicit prompt reuse checkpoint byte budget.
    pub prompt_reuse_checkpoint_bytes: Option<usize>,
    /// Canonical KV cache policy spelling.
    pub kv_cache: Option<String>,
    /// Explicit CPU prefill tile length.
    pub cpu_prefill_tokens: Option<u8>,
    /// Canonical CPU prefill GDN mode spelling.
    pub cpu_prefill_gdn: Option<String>,
    /// Canonical speculation mode spelling.
    pub spec_type: Option<String>,
    /// Explicit maximum draft tokens.
    pub draft_max: Option<u8>,
    /// Canonical CPU family spelling.
    pub cpu_family: Option<String>,
    /// Canonical placement spelling.
    pub placement: Option<String>,
    /// Optional authenticated recognition service.
    pub canary: Option<Speech<Recognition>>,
    /// Optional authenticated synthesis service.
    pub tts: Option<Speech<Synthesis>>,
}

/// Authenticated speech service with optional owned process settings.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct Speech<T> {
    /// Local service port.
    pub port: u16,
    /// Private frontend credential path.
    pub key_file: PathBuf,
    /// Native process settings for a launcher-owned service.
    pub owned: Option<T>,
}

/// Owned recognition service inputs.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct Recognition {
    /// Prepared recognizer image.
    pub executable: PathBuf,
    /// Prepared recognizer model.
    pub model: PathBuf,
}

/// Owned speech synthesis service inputs.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct Synthesis {
    /// Prepared synthesis image.
    pub executable: PathBuf,
    /// Prepared synthesis model.
    pub model: PathBuf,
    /// Prepared codec model.
    pub codec: PathBuf,
    /// Prepared voice model.
    pub voice_model: PathBuf,
    /// Canonical synthesis model quantization.
    pub quantization: String,
    /// Optional override of synthesis threads.
    pub threads: Option<usize>,
}
