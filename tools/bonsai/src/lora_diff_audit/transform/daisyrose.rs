//! Prepare a local PQ2 primary, independently reproduce the GGUF bytes and
//! offer only that exact digest to the native stack installer.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use bonsai_cpu_policy::{DaisyRoseLoraArtifact, DaisyRoseLoraLock};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use super::{
    Request, locked_daisyrose, prepare_w2_with_dims, publish_and_replay, swift_base_dims_map,
};
use crate::Result;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct Prepare {
    #[serde(default = "schema_version")]
    schema_version: u32,
    data_directory: Option<PathBuf>,
    adapter_path: Option<PathBuf>,
    output_path: PathBuf,
    #[serde(default)]
    no_activate: bool,
    #[serde(default)]
    replace_existing: bool,
    #[serde(default, deserialize_with = "recipe")]
    edit_config: Option<Map<String, Value>>,
    #[serde(default, deserialize_with = "recipe")]
    reallocate_config: Option<Map<String, Value>>,
}

fn schema_version() -> u32 {
    1
}

// An explicit null or empty recipe must never silently select quarter pruning.
fn recipe<'de, D: Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<Map<String, Value>>, D::Error> {
    let config = Map::<String, Value>::deserialize(d)?;
    if config.is_empty() {
        return Err(serde::de::Error::custom(
            "Expected a nonempty DaisyRose recipe.",
        ));
    }
    Ok(Some(config))
}

fn require(config: &mut Map<String, Value>, key: &str, expected: Value) -> Result<()> {
    if config.entry(key).or_insert_with(|| expected.clone()) != &expected {
        return Err(format!(
            "DaisyRose preparation requires the locked {key} setting."
        ));
    }
    Ok(())
}

impl Prepare {
    pub(crate) fn run(self) -> Result<Value> {
        self.run_for(&locked_daisyrose()?)
    }

    fn run_for(&self, source: &DaisyRoseLoraLock) -> Result<Value> {
        if self.schema_version != schema_version() {
            return Err("prepare-daisyrose requires schemaVersion 1.".into());
        }
        if self.no_activate && self.replace_existing {
            return Err("Cannot combine noActivate and replaceExisting.".into());
        }
        if !self.no_activate && !cfg!(windows) {
            return Err(
                "Local activation requires Windows. Use --no-activate for offline edits.".into(),
            );
        }
        let data = match &self.data_directory {
            Some(data) => data.clone(),
            None if self.no_activate && self.adapter_path.is_some() => PathBuf::new(),
            None => crate::data_dir::default_data_directory()?,
        };
        if !self.no_activate || self.adapter_path.is_none() {
            bonsai_artifacts::validate_external_path(&data).map_err(|err| err.to_string())?;
            if !data.is_dir() {
                return Err(
                    "DaisyRose activation or cache lookup requires an existing data directory."
                        .into(),
                );
            }
        }
        let adapter = match &self.adapter_path {
            Some(path) => path.clone(),
            None => DaisyRoseLoraArtifact::pinned_for_base_sha256(
                &data,
                &source.base_model_sha256,
            )?
            .ok_or(
                "No pinned DaisyRose parent found. Supply --parent or install the locked adapter.",
            )?
            .path,
        };
        let mut result = self.prepare(&adapter, source, &swift_base_dims_map())?;
        result["operation"] = json!("prepare-daisyrose");
        result["activation"] = if self.no_activate {
            json!({"activated":false,"reason":"no-activate"})
        } else {
            activate(
                &data,
                &self.output_path,
                result["pins"]["candidateSha256"]
                    .as_str()
                    .ok_or("Missing replayed digest.")?,
                self.replace_existing,
            )?
        };
        Ok(result)
    }

    fn prepare(
        &self,
        adapter: &Path,
        source: &DaisyRoseLoraLock,
        dims: &BTreeMap<String, (usize, usize, &'static str)>,
    ) -> Result<Value> {
        let (operation, key, mut recipe) = match (&self.edit_config, &self.reallocate_config) {
            (None, None) => return prepare_w2_with_dims(adapter, &self.output_path, source, dims),
            (Some(config), None) => ("edit-adapter", "editConfig", config.clone()),
            (None, Some(config)) => {
                let mut config = config.clone();
                require(&mut config, "requireSmaller", json!(true))?;
                require(&mut config, "preserveUnmeasured", json!(true))?;
                ("reallocate-ranks", "reallocateConfig", config)
            }
            (Some(_), Some(_)) => return Err("Choose one DaisyRose edit recipe.".into()),
        };
        require(&mut recipe, "expectedInputSha256", json!(source.sha256))?;
        let mut request: Request = serde_json::from_value(json!({
            "schemaVersion":1, "operation":operation, "adapterPath":adapter,
            "outputPath":self.output_path, (key):recipe,
        }))
        .map_err(|err| crate::cli::bounded_json_error(&err))?;
        if let Some(config) = &mut request.reallocate_config {
            config.consume_capture()?;
        }
        let replay = publish_and_replay(request, source, dims)?;
        Ok(json!({
            "schemaVersion":1,
            "status":"published-and-replayed",
            "pins":{
                "baseSha256":source.base_model_sha256,
                "parentSha256":source.sha256,
                "candidateSha256":replay["sha256"]
            },
            "inputBytes":source.bytes,
            "candidateBytes":replay["bytes"],
            "factorPayloadBytes":replay["factorPayloadBytes"],
            "storedFactors":replay["verification"]["storedFactors"],
            "targetCount":replay["pairCount"],
            "qualityEvaluated":false,
            "replay":replay
        }))
    }
}

fn activate(data: &Path, output: &Path, digest: &str, replace_existing: bool) -> Result<Value> {
    #[cfg(windows)]
    {
        crate::adapter_stack::activate_primary(data, output, digest, replace_existing)
    }
    #[cfg(not(windows))]
    {
        let _ = (data, output, digest, replace_existing);
        Err("Local activation requires Windows.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_input::ScratchDir;
    use crate::lora_diff_audit::gguf_adapter::{ExportDtype, ExportTensorPair, write_lora_gguf};

    fn fixture(path: &Path) -> Result<DaisyRoseLoraLock> {
        let pair = |name: &str| ExportTensorPair {
            gguf_base_name: name.into(),
            in_features: 17_408,
            out_features: 5_120,
            rank: 2,
            lora_a_f32: vec![0.25; 2 * 17_408],
            lora_b_f32: vec![0.5; 2 * 5_120],
        };
        let parent = write_lora_gguf(
            path,
            ExportDtype::F16,
            2.0,
            &[],
            &[pair("blk.0.ffn_down.weight"), pair("blk.1.ffn_down.weight")],
        )?;
        Ok(DaisyRoseLoraLock {
            bytes: parent.bytes,
            sha256: parent.sha256,
            max_rank: 2,
            target_count: 2,
            envelope: "residual-writers".into(),
            ..locked_daisyrose()?
        })
    }

    #[test]
    fn prepare_daisyrose_replays_pinned_size_reduction_without_changing_defaults() -> Result<()> {
        let scratch = ScratchDir::new("DaisyRose-Prepare-Shrink")?;
        let parent = scratch.join("source.gguf");
        let source = fixture(&parent)?;
        let output = scratch.join("smaller.gguf");
        let capture = scratch.join("private-capture.json");
        let measured = "blk.0.ffn_down.weight";
        let bytes = serde_json::to_vec(&json!({
            "expectedInputSha256":source.sha256,
            "diagnosticPromptSha256s":["ab".repeat(32)],
            "siteSensitivities":[{"target":measured,"reasoningKlGap":0.01,"softmaxFisherWeight":0.5}]
        })).map_err(|err|err.to_string())?;
        std::fs::write(&capture, &bytes).map_err(|err| err.to_string())?;
        let pin = json!({"path":capture, "expectedSha256":crate::identity::sha256(&bytes)});
        let prepare = |config: Value| -> Result<Value> {
            let req: Prepare = serde_json::from_value(json!({
                "outputPath":output, "adapterPath":parent, "noActivate":true,
                "reallocateConfig":config
            }))
            .map_err(|err| err.to_string())?;
            req.run_for(&source)
        };
        for bad in [
            json!({"sensitivityCapturePin":pin,"expectedInputSha256":"00".repeat(32)}),
            json!({"sensitivityCapturePin":pin,"requireSmaller":false}),
            json!({"sensitivityCapturePin":pin,"preserveUnmeasured":false}),
            json!({"sensitivityCapturePin":{"path":capture,"expectedSha256":"11".repeat(32)}}),
            json!({"maxRank":2}),
            Value::Null,
        ] {
            assert!(prepare(bad).is_err());
            assert!(!output.exists());
        }
        let result = prepare(json!({"sensitivityCapturePin":pin}))?;
        assert_eq!(result["operation"], "prepare-daisyrose");
        assert_eq!(result["activation"]["activated"], false);
        assert_eq!(result["replay"]["perSiteRanks"][measured], 1);
        assert_eq!(result["replay"]["perSiteRanks"]["blk.1.ffn_down.weight"], 2);
        assert_eq!(
            result["replay"]["sensitivityCaptureSha256"],
            pin["expectedSha256"]
        );
        assert!(
            result["candidateBytes"]
                .as_u64()
                .is_some_and(|bytes| bytes < source.bytes)
        );
        assert!(!result.to_string().contains("private-capture.json"));
        assert!(!result.to_string().contains("source.gguf"));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn prepare_daisyrose_installs_exact_replay_and_preserves_existing_selection() -> Result<()> {
        let scratch = ScratchDir::new("DaisyRose-Prepare-Local")?;
        let parent = scratch.join("source.gguf");
        let source = fixture(&parent)?;
        let mut req: Prepare = serde_json::from_value(json!({
            "dataDirectory":scratch.path(), "adapterPath":parent, "outputPath":scratch.join("quarter.gguf")
        })).map_err(|err|err.to_string())?;
        let first = req.run_for(&source)?;
        assert_eq!(first["activation"]["activated"], true);
        assert_eq!(
            first["activation"]["stack"]["primary"]["sha256"],
            first["pins"]["candidateSha256"]
        );
        assert_eq!(first["qualityEvaluated"], false);
        req.output_path = scratch.join("surgical.gguf");
        req.edit_config =
            Some(serde_json::from_value(json!({"layerMin":1})).map_err(|err| err.to_string())?);
        assert!(req.run_for(&source).is_err());
        assert!(!req.output_path.exists());
        req.edit_config = Some(
            serde_json::from_value(json!({"siteGains":{"blk.0.ffn_down.weight":2.25}}))
                .map_err(|err| err.to_string())?,
        );
        let preserved = req.run_for(&source)?;
        assert_eq!(preserved["activation"]["activated"], false);
        assert_eq!(preserved["activation"]["reason"], "selection-exists");
        req.output_path = scratch.join("replacement.gguf");
        req.replace_existing = true;
        let changed = req.run_for(&source)?;
        assert_eq!(changed["activation"]["activated"], true);
        assert_eq!(
            changed["activation"]["stack"]["primary"]["sha256"],
            preserved["pins"]["candidateSha256"]
        );
        assert_ne!(
            first["pins"]["candidateSha256"],
            changed["pins"]["candidateSha256"]
        );
        Ok(())
    }
}
