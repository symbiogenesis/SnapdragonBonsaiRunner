//! Model-free intake of the custodian's sealed W1 task and rubric bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::assessment::{Assessment, Goal, Task};
use super::objective_replay::Policy;
use super::source_replay::{FilePin, ReadBudget};
use super::{PromptSplits, Result, require_nonempty_token, require_sha256};
use crate::identity::sha256;

const MAX_SPLIT_BYTES: u64 = 4 * 1024 * 1024;
const MAX_RUBRIC_BYTES: u64 = 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 4096;
const MAX_RENDER_RECEIPT_BYTES: u64 = 1024 * 1024;
const MAX_EXCLUSIONS_BYTES: u64 = 4 * 1024 * 1024;
const PQ2_TEMPLATE_SHA256: &str =
    "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Request {
    packet_directory: PathBuf,
    expected_manifest_sha256: String,
    execution_settings_sha256: String,
    render_replay: Option<RenderReplay>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RenderReplay {
    receipt: FilePin,
    expected_helper_sha256: String,
    historical_exclusions: Option<FilePin>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct RenderPins {
    receipt_sha256: String,
    helper_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    historical_exclusions_sha256: Option<String>,
}

impl RenderPins {
    pub(super) fn validate(&self, base: &str) -> Result<()> {
        if base != bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256() {
            return Err("W1 tokenization replay is specific to the locked PQ2 base.".into());
        }
        require_sha256(&self.receipt_sha256, "W1 render receipt")?;
        require_sha256(&self.helper_sha256, "W1 tokenizer helper")?;
        if let Some(pin) = &self.historical_exclusions_sha256 {
            require_sha256(pin, "W1 historical exclusions")?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RenderReceipt {
    schema_version: u32,
    operation: String,
    manifest_sha256: String,
    helper_sha256: String,
    model_sha256: String,
    model_bytes: u64,
    template_sha256: String,
    enable_thinking: bool,
    reserved_output_tokens: usize,
    power_before: Value,
    power_after: Value,
    cases: Vec<RenderCase>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RenderCase {
    split: String,
    task_sha256: String,
    rendered_sha256: String,
    token_ids_sha256: String,
    sensitivity_tokens_sha256: String,
    token_count: usize,
}

fn valid_snapshot(value: &Value) -> bool {
    value.as_object().is_some_and(|map| {
        map.len() == 3
            && ["acOnline", "batterySaver"]
                .iter()
                .all(|key| map.get(*key).is_some_and(|v| v.is_boolean() || v.is_null()))
            && map
                .get("batteryPercent")
                .is_some_and(|v| v.is_null() || v.as_u64().is_some_and(|percent| percent <= 100))
    })
}

impl RenderReplay {
    fn verify(
        &self,
        manifest: &str,
        splits: &PromptSplits,
        inventory: &Inventory,
    ) -> Result<RenderPins> {
        let mut budget = ReadBudget(MAX_RENDER_RECEIPT_BYTES + MAX_EXCLUSIONS_BYTES);
        let receipt: RenderReceipt = self
            .receipt
            .read_json(&mut budget, MAX_RENDER_RECEIPT_BYTES)?;
        let pins = RenderPins {
            receipt_sha256: self.receipt.sha256.clone(),
            helper_sha256: self.expected_helper_sha256.clone(),
            historical_exclusions_sha256: self
                .historical_exclusions
                .as_ref()
                .map(|pin| pin.sha256.clone()),
        };
        pins.validate(&receipt.model_sha256)?;
        if receipt.schema_version != 1
            || receipt.operation != "w1-pq2-tokenizer"
            || receipt.manifest_sha256 != manifest
            || receipt.helper_sha256 != self.expected_helper_sha256
            || receipt.model_bytes != bonsai_cpu_policy::Bonsai25Variant::Pq2.weight_bytes()
            || receipt.template_sha256 != PQ2_TEMPLATE_SHA256
            || receipt.enable_thinking
            || receipt.reserved_output_tokens != 1024
            || !valid_snapshot(&receipt.power_before)
            || !valid_snapshot(&receipt.power_after)
            || receipt.cases.len() != inventory.tasks.len()
        {
            return Err("W1 render receipt differs from the frozen PQ2 tokenizer workload.".into());
        }
        let mut excluded = BTreeSet::new();
        if let Some(pin) = &self.historical_exclusions {
            let digests: Vec<String> = pin.read_json(&mut budget, MAX_EXCLUSIONS_BYTES)?;
            if digests.is_empty() {
                return Err("Historical exclusions require a nonempty digest list.".into());
            }
            for id in digests {
                require_sha256(&id, "historical exclusion digest")?;
                if !excluded.insert(id) {
                    return Err("Repeated historical exclusion digest.".into());
                }
            }
        }
        if !inventory.message_hashes.is_disjoint(&excluded)
            || inventory
                .tasks
                .iter()
                .any(|(id, task)| excluded.contains(id) || excluded.contains(&task.group_id))
        {
            return Err("Historical input overlaps the W1 request or content group.".into());
        }
        let expected = [
            ("fit", &splits.fit),
            ("development", &splits.development),
            ("heldout", &splits.heldout),
        ]
        .into_iter()
        .flat_map(|(split, tasks)| tasks.iter().map(move |id| (split, id)));
        let mut seen = BTreeSet::new();
        for (case, (split, id)) in receipt.cases.iter().zip(expected) {
            if case.split != split
                || &case.task_sha256 != id
                || !(1..=262_144 - 1024).contains(&case.token_count)
            {
                return Err(
                    "W1 rendering requires exact split and task order and bounded token counts."
                        .into(),
                );
            }
            for digest in [
                &case.rendered_sha256,
                &case.token_ids_sha256,
                &case.sensitivity_tokens_sha256,
            ] {
                require_sha256(digest, "W1 rendered content or token digest")?;
                if excluded.contains(digest) || !seen.insert(digest) {
                    return Err("W1 rendering repeats a render or token sequence or overlaps historical inputs.".into());
                }
            }
        }
        Ok(pins)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    fit_sha256: String,
    development_sha256: String,
    heldout_sha256: String,
    rubric_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SourceTask {
    group_description: String,
    category: String,
    dimensions: Vec<String>,
    request: String,
    policy: String,
    anchor: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    messages: Vec<Message>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}

fn parse<T: DeserializeOwned>(source: &str) -> Result<T> {
    let value = crate::strict_json::decode(source.as_bytes())
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
    serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))
}

fn read_source<T: DeserializeOwned>(
    directory: &Path,
    file: &str,
    digest: String,
    budget: &mut ReadBudget,
    limit: u64,
) -> Result<T> {
    FilePin {
        path: directory.join(file),
        sha256: digest,
    }
    .read_json(budget, limit)
}

#[derive(Default)]
struct Inventory {
    tasks: BTreeMap<String, Task>,
    message_hashes: BTreeSet<String>,
}

impl Inventory {
    fn admit(&mut self, rows: Vec<SourceTask>) -> Result<Vec<String>> {
        let mut history_coverage = BTreeMap::<String, [bool; 2]>::new();
        let mut unicode = false;
        let mut ids = Vec::with_capacity(rows.len());
        for row in rows {
            require_nonempty_token(&row.group_description, "W1 group description")?;
            if row.anchor.trim().is_empty() {
                return Err("W1 task requires an independent grading anchor.".into());
            }
            let request: ChatRequest = parse(&row.request)?;
            let messages = &request.messages;
            if messages.len().is_multiple_of(2)
                || messages.iter().enumerate().any(|(i, m)| {
                    m.content.trim().is_empty()
                        || m.role != if i % 2 == 0 { "user" } else { "assistant" }
                })
            {
                return Err("W1 task requires complete alternating user and assistant turns ending with the user's request.".into());
            }
            unicode |= messages.iter().any(|message| !message.content.is_ascii());
            history_coverage.entry(row.category.clone()).or_default()
                [usize::from(messages.len() > 1)] = true;
            let canonical = serde_json::to_vec(&request).map_err(|error| error.to_string())?;
            if !self.message_hashes.insert(sha256(&canonical)) {
                return Err("W1 inventory repeats an ordered message history.".into());
            }
            let id = sha256(row.request.as_bytes());
            let policy: Policy = parse(&row.policy)?;
            policy.verify_task(&id)?;
            let task = Task {
                group_id: sha256(row.group_description.as_bytes()),
                category: row.category,
                dimensions: row.dimensions,
                objective_policy_sha256: Some(policy.digest()?),
            };
            self.tasks.insert(id.clone(), task);
            ids.push(id);
        }
        if !unicode
            || history_coverage
                .values()
                .any(|flags| flags != &[true, true])
        {
            return Err("W1 split requires Unicode content and both standalone and prior-turn requests in every category.".into());
        }
        Ok(ids)
    }
}

pub(super) fn prepare(request: Request) -> Result<Value> {
    require_sha256(
        &request.execution_settings_sha256,
        "executionSettingsSha256",
    )?;
    let mut budget = ReadBudget(MAX_MANIFEST_BYTES + MAX_RUBRIC_BYTES + 3 * MAX_SPLIT_BYTES);
    let directory = &request.packet_directory;
    let manifest: Manifest = read_source(
        directory,
        "manifest.json",
        request.expected_manifest_sha256.clone(),
        &mut budget,
        MAX_MANIFEST_BYTES,
    )?;
    if manifest.schema_version != 1 {
        return Err("Unsupported W1 packet manifest schema.".into());
    }
    let rubric: Value = read_source(
        directory,
        "rubric.json",
        manifest.rubric_sha256.clone(),
        &mut budget,
        MAX_RUBRIC_BYTES,
    )?;
    if !rubric
        .as_object()
        .is_some_and(|entries| !entries.is_empty())
    {
        return Err("W1 packet requires a nonempty rubric object.".into());
    }
    let mut inventory = Inventory::default();
    let mut split = |file, digest| {
        inventory.admit(read_source(
            directory,
            file,
            digest,
            &mut budget,
            MAX_SPLIT_BYTES,
        )?)
    };
    let splits = PromptSplits {
        fit: split("fit.json", manifest.fit_sha256)?,
        development: split("development.json", manifest.development_sha256)?,
        heldout: split("heldout.json", manifest.heldout_sha256)?,
    };
    let assessment = Assessment {
        render_pins: request
            .render_replay
            .as_ref()
            .map(|replay| replay.verify(&request.expected_manifest_sha256, &splits, &inventory))
            .transpose()?,
        goal: Some(Goal::CreativeExpansion),
        sealed_packet_sha256: request.expected_manifest_sha256,
        execution_settings_sha256: request.execution_settings_sha256,
        rubric_sha256: Some(manifest.rubric_sha256),
        tasks: inventory.tasks,
    };
    assessment.validate_tasks(&splits)?;
    Ok(json!({
        "schemaVersion": 1,
        "kind": "bonsai-weight-edit-w1-inventory",
        "splits": splits,
        "w1Assessment": assessment,
        "renderedInputsVerified": assessment.render_pins.is_some(),
        "historicalExclusionsChecked": assessment.render_pins.as_ref().is_some_and(|pins|pins.historical_exclusions_sha256.is_some()),
        "pathFree": true
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_input::ScratchDir;
    use std::fs;

    fn write_json(dir: &Path, file: &str, value: &Value) -> Result<String> {
        let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
        fs::write(dir.join(file), &bytes).map_err(|error| error.to_string())?;
        Ok(sha256(&bytes))
    }

    fn fixture_split(split: &str) -> Value {
        let mut tasks = Vec::new();
        for category in [
            "facts",
            "reasoning",
            "instructions",
            "creative-output",
            "intended-adapter-behavior",
        ] {
            for group in 0..4 {
                let description = format!("{split}/{category}/{group}");
                let mut messages =
                    vec![json!({"role":"user","content":format!("São {description}")})];
                if group == 3 {
                    messages.push(json!({"role":"assistant","content":"Prior answer."}));
                    messages.push(json!({"role":"user","content":"Use the prior turn."}));
                }
                let raw = json!({"messages":messages}).to_string();
                let policy = json!({"schemaVersion":1,"taskSha256":sha256(raw.as_bytes()),"checks":[
                    {"id":"first","mandatory":true,"condition":{"kind":"contains","text":"oracle"}}
                ]});
                tasks.push(json!({
                    "groupDescription":description,"category":category,"request":raw,
                    "policy":policy.to_string(),"anchor":"Independent criterion",
                    "dimensions": if category == "creative-output" {
                        json!(["prose","continuity","task-completion"])
                    } else { json!(["correctness"]) }
                }));
            }
        }
        json!(tasks)
    }

    #[test]
    fn w1_render_replay_binds_order_controls_and_historical_exclusions() -> Result<()> {
        let scratch = ScratchDir::new("W1-Rendered-Inputs")?;
        let dir = scratch.path();
        let manifest = json!({
            "schemaVersion":1,
            "fitSha256":write_json(dir, "fit.json", &fixture_split("fit"))?,
            "developmentSha256":write_json(dir, "development.json", &fixture_split("development"))?,
            "heldoutSha256":write_json(dir, "heldout.json", &fixture_split("heldout"))?,
            "rubricSha256":write_json(dir, "rubric.json", &json!({"private":"anchor"}))?
        });
        let request = json!({
            "operation":"w1-inventory","packetDirectory":dir,
            "expectedManifestSha256":write_json(dir, "manifest.json", &manifest)?,
            "executionSettingsSha256":sha256(b"frozen settings")
        });
        let inventory = super::super::run(request.clone())?;
        assert_eq!(inventory["renderedInputsVerified"], false);
        let mut cases = Vec::new();
        for split in ["fit", "development", "heldout"] {
            for id in inventory["splits"][split]
                .as_array()
                .ok_or("Missing split.")?
            {
                cases.push(json!({
                    "split":split,"taskSha256":id,
                    "renderedSha256":sha256(format!("render {id}").as_bytes()),
                    "tokenIdsSha256":sha256(format!("tokens {id}").as_bytes()),
                    "sensitivityTokensSha256":sha256(format!("sensitivity {id}").as_bytes()),
                    "tokenCount":55
                }));
            }
        }
        let pq2 = bonsai_cpu_policy::Bonsai25Variant::Pq2;
        let unknown = json!({"acOnline":null,"batterySaver":null,"batteryPercent":null});
        let receipt = json!({
            "schemaVersion":1,"operation":"w1-pq2-tokenizer",
            "manifestSha256":request["expectedManifestSha256"],
            "helperSha256":sha256(b"helper"),"modelSha256":pq2.sha256(),"modelBytes":pq2.weight_bytes(),
            "templateSha256":PQ2_TEMPLATE_SHA256,"enableThinking":false,"reservedOutputTokens":1024,
            "powerBefore":unknown,"powerAfter":unknown,"cases":cases
        });
        let replay = |body: &Value, excluded: &Value| -> Result<Value> {
            let mut checked = request.clone();
            checked["renderReplay"] = json!({
                "receipt":{"path":dir.join("receipt.json"),"sha256":write_json(dir,"receipt.json",body)?},
                "expectedHelperSha256":sha256(b"helper"),
                "historicalExclusions":{"path":dir.join("other.json"),"sha256":write_json(dir,"other.json",excluded)?}
            });
            super::super::run(checked)
        };
        let other = json!([sha256(b"separate historical task")]);
        let result = replay(&receipt, &other)?;
        assert_eq!(result["renderedInputsVerified"], true);
        assert_eq!(result["historicalExclusionsChecked"], true);
        assert_eq!(
            result["w1Assessment"]["renderPins"]["helperSha256"],
            sha256(b"helper")
        );
        for field in [
            "taskSha256",
            "tokenIdsSha256",
            "renderedSha256",
            "sensitivityTokensSha256",
        ] {
            assert!(replay(&receipt, &json!([cases[0][field]])).is_err());
            let mut duplicate = receipt.clone();
            duplicate["cases"][44][field] = cases[0][field].clone();
            assert!(replay(&duplicate, &other).is_err());
        }
        let mut stale = receipt.clone();
        stale["helperSha256"] = json!(sha256(b"wrong"));
        assert!(replay(&stale, &other).is_err());
        let mut swapped = receipt;
        swapped["cases"]
            .as_array_mut()
            .ok_or("No cases")?
            .swap(1, 2);
        assert!(replay(&swapped, &other).is_err());
        Ok(())
    }

    #[test]
    fn prepares_w1_splits_from_sealed_sources_and_rejects_substitution() -> Result<()> {
        let scratch = ScratchDir::new("W1-Sealed-Cohort")?;
        let dir = scratch.path();
        let fit = fixture_split("fit");
        let mut development = fixture_split("development");
        let mut manifest = json!({
            "schemaVersion":1,
            "fitSha256":write_json(dir, "fit.json", &fit)?,
            "developmentSha256":write_json(dir, "development.json", &development)?,
            "heldoutSha256":write_json(dir, "heldout.json", &fixture_split("heldout"))?,
            "rubricSha256":write_json(dir, "rubric.json", &json!({"private":"anchor"}))?
        });
        let request = |manifest: &Value| -> Result<Value> {
            Ok(json!({
                "operation":"w1-inventory","packetDirectory":dir,
                "expectedManifestSha256":write_json(dir, "manifest.json", manifest)?,
                "executionSettingsSha256":sha256(b"frozen settings")
            }))
        };
        let good = request(&manifest)?;
        let prepared = super::super::run(good.clone())?;
        assert_eq!(
            prepared["w1Assessment"]["tasks"]
                .as_object()
                .map(serde_json::Map::len),
            Some(60)
        );
        assert_eq!(
            prepared["splits"]["heldout"].as_array().map(Vec::len),
            Some(20)
        );
        assert!(!prepared.to_string().contains("Prior answer."));
        development[0]["request"] = fit[0]["request"].clone();
        development[0]["policy"] = fit[0]["policy"].clone();
        manifest["developmentSha256"] = write_json(dir, "development.json", &development)?.into();
        assert!(super::super::run(good).is_err());
        let Err(duplicate) = super::super::run(request(&manifest)?) else {
            return Err("accepted a cross-split duplicate".into());
        };
        assert!(
            duplicate.contains("repeats an ordered message history"),
            "{duplicate}"
        );
        Ok(())
    }
}
