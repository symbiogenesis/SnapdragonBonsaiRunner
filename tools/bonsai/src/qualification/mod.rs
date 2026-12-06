//! Original Swift/Orca paired qualification and prefix-screen replay.
//!
//! The frozen score schemas and fixtures belong to the original evaluator and
//! retained packets. They do not admit active Bonsai 2.5 qualification.
#![expect(
    clippy::float_cmp,
    reason = "Fixed JSON controls and integer-valued identities require exact equality."
)]

mod basis;
mod invocation;
mod schema;
mod score;
mod screen;
#[cfg(test)]
mod tests;

pub(crate) use basis::linear_a_ranges;

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use crate::Result;
use crate::identity::{is_lower_hex, sha256};
use schema::{Controls, Prompt};

const CONTRACT: &str = include_str!("../../../../config/swift-lora.qualification.json");
const APP_CONTRACT: &str = include_str!("../../../../config/swift-lora.app-qualification.json");

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum QualificationProfile {
    #[default]
    StandardScaleOne,
    #[serde(rename = "app-scale-1.3")]
    AppScale,
}

const GIB: f64 = 1_073_741_824.0;
const JSON_LIMIT: u64 = 16 * 1024 * 1024;

struct Policy {
    profile: QualificationProfile,
    contract: Value,
    contract_sha256: String,
    prompts: Vec<Prompt>,
    schedule: Vec<Scheduled>,
}

impl Policy {
    const fn adapter_scale(&self) -> f64 {
        match self.profile {
            QualificationProfile::StandardScaleOne => 1.0,
            QualificationProfile::AppScale => 1.3,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Scheduled {
    sample_id: String,
    prompt_id: String,
    repeat: u32,
    arm: &'static str,
    order: u32,
    seed: u32,
}

fn digest(text: &str) -> String {
    sha256(text.as_bytes())
}

fn decode<T: DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value).map_err(|error| format!("Invalid qualification input: {error}"))
}

fn require(condition: bool, message: &str) -> Result<()> {
    condition.ok_or_else(|| message.into())
}

fn string(value: &str, maximum: usize) -> Result<()> {
    require(
        !value.trim().is_empty() && value.encode_utf16().count() <= maximum,
        "Qualification text must be nonempty and bounded.",
    )
}

fn hash(value: &str) -> Result<()> {
    require(
        is_lower_hex(value, 64),
        "Qualification digest must be a lowercase SHA-256.",
    )
}

fn optional_hash(value: Option<&str>) -> Result<()> {
    value.map_or(Ok(()), hash)
}

fn number(value: f64, minimum: f64, maximum: f64, integer: bool) -> Result<()> {
    require(
        value.is_finite()
            && value >= minimum
            && value <= maximum
            && (!integer || value.fract() == 0.0),
        "Qualification number is outside its finite valid range.",
    )
}

fn validate_fixed_contract(contract: &Value) -> Result<()> {
    // Keep acceptance constants in reviewed code, rather than allowing a JSON
    // edit alone to weaken an acceptance gate.
    for (path, expected) in [
        ("/schemaVersion", 1.0),
        ("/execution/repeatCount", 3.0),
        ("/execution/seed", 42.0),
        ("/execution/minimumDecodeTokens", 16.0),
        ("/controls/maxOutputTokens", 512.0),
        ("/controls/contextTokens", 8192.0),
        ("/controls/batchTokens", 128.0),
        ("/controls/microbatchTokens", 64.0),
        ("/controls/threads", 4.0),
        ("/controls/seed", 42.0),
        ("/controls/sampler/temperature", 0.0),
        ("/controls/sampler/topP", 1.0),
        ("/controls/sampler/topK", 1.0),
        ("/controls/sampler/minP", 0.0),
        ("/controls/sampler/repeatPenalty", 1.0),
        ("/gates/minimumPerPromptMedianTpsRatio", 1.0),
        ("/gates/minimumQualityScore", 3.0),
        ("/gates/minimumPerPromptDimensionMedianQualityDelta", 0.0),
        (
            "/gates/maximumPerPromptMedianJobMemoryPremiumBytes",
            0.75 * GIB,
        ),
        ("/gates/minimumAvailablePhysicalBytes", 4.0 * GIB),
    ] {
        require(
            contract.pointer(path).and_then(Value::as_f64) == Some(expected),
            "Fixed qualification contract changed.",
        )?;
    }
    require(
        contract["gates"]["maximumPeakJobMemoryBytes"]
            == json!(bonsai_cpu_policy::Profile::SwiftPq2Assessment.memory_limit_bytes()),
        "Qualification Job-commit gate disagrees with the compiled Swift process limit.",
    )?;
    for path in [
        "/execution/githubActionsRequired",
        "/gates/rejectUnwantedAdapterRefusals",
        "/gates/basisVerificationRequired",
        "/gates/zeroScaleResponseAndLogitsIdentityRequired",
        "/gates/nonzeroLogitsApplicationRequired",
    ] {
        require(
            contract.pointer(path).and_then(Value::as_bool) == Some(true),
            "Fixed qualification gate changed.",
        )?;
    }
    require(
        contract["execution"]["runnerArchitecture"] == "Arm64"
            && contract["execution"]["deviceModel"] == "Snapdragon X Elite",
        "Qualification device changed.",
    )?;
    let mut control_fields = vec![
        "runtimeCommit",
        "templateSha256",
        "adapterSha256",
        "contextTokens",
        "batchTokens",
        "microbatchTokens",
        "threads",
        "seed",
        "maxOutputTokens",
        "sampler",
    ];
    if contract["qualificationProfile"] == "app-scale-1.3" {
        require(
            contract["controls"]["adapterScale"] == 1.3,
            "App qualification controls require scale 1.3.",
        )?;
        control_fields.push("adapterScale");
    }
    for (value, expected) in [
        (&contract["controls"], &control_fields[..]),
        (
            &contract["controls"]["sampler"],
            &["temperature", "topP", "topK", "minP", "repeatPenalty"][..],
        ),
    ] {
        let fields = value
            .as_object()
            .ok_or("Fixed qualification controls must be objects.")?;
        require(
            fields.len() == expected.len()
                && fields.keys().all(|key| expected.contains(&key.as_str())),
            "Fixed qualification control fields changed.",
        )?;
    }
    Ok(())
}

fn policy() -> Result<Policy> {
    policy_for_profile(QualificationProfile::StandardScaleOne)
}

fn policy_for_profile(profile: QualificationProfile) -> Result<Policy> {
    let contents = match profile {
        QualificationProfile::StandardScaleOne => CONTRACT,
        QualificationProfile::AppScale => APP_CONTRACT,
    };
    let contract: Value = serde_json::from_str(contents).map_err(|error| error.to_string())?;
    validate_fixed_contract(&contract)?;
    if profile == QualificationProfile::AppScale {
        require(
            contract["qualificationProfile"] == "app-scale-1.3" && contract["adapterScale"] == 1.3,
            "App-setting qualification requires its separate fixed scale-1.3 contract.",
        )?;
    }
    for (contents, path, contract_path) in [
        (
            include_str!("../../../../config/swift-assessment.lock.json"),
            "/runtime/commit",
            "/controls/runtimeCommit",
        ),
        (
            include_str!("../../../../config/swift-assessment.lock.json"),
            "/model/sha256",
            "/representations/PQ2_0",
        ),
        (
            include_str!("../../../../config/swift-lora.lock.json"),
            "/adapter/sha256",
            "/controls/adapterSha256",
        ),
        (
            include_str!("../../../../config/swift.ptq1-export.json"),
            "/OutputSha256",
            "/representations/current-repacked-PTQ1_0",
        ),
        (
            include_str!("../../../../config/swift.metadata.json"),
            "/EmbeddedTemplates/tokenizer.chat_template/Sha256",
            "/controls/templateSha256",
        ),
    ] {
        let identity: Value = serde_json::from_str(contents).map_err(|error| error.to_string())?;
        require(
            identity.pointer(path) == contract.pointer(contract_path),
            "Qualification artifact pins disagree.",
        )?;
    }
    let prompts: Vec<Prompt> = decode(contract["prompts"].clone())?;
    require(
        prompts.len() == 4,
        "Qualification needs four fixed prompts.",
    )?;
    let mut ids = HashSet::new();
    let mut schedule = Vec::with_capacity(24);
    for (index, prompt) in prompts.iter().enumerate() {
        require(
            ids.insert(&prompt.id) && matches!(prompt.category.as_str(), "general" | "creative"),
            "Duplicate prompt or unsupported category.",
        )?;
        for repeat in 1_u32..=3 {
            let arms = if (usize::try_from(repeat).map_err(|error| error.to_string())? + index)
                .is_multiple_of(2)
            {
                ["adapter", "baseline"]
            } else {
                ["baseline", "adapter"]
            };
            for arm in arms {
                let order = u32::try_from(schedule.len() + 1).map_err(|error| error.to_string())?;
                schedule.push(Scheduled {
                    sample_id: format!("s{order:04}"),
                    prompt_id: prompt.id.clone(),
                    repeat,
                    arm,
                    order,
                    seed: 42,
                });
            }
        }
    }
    Ok(Policy {
        profile,
        contract,
        contract_sha256: digest(&contents.replace("\r\n", "\n")),
        prompts,
        schedule,
    })
}

fn control_identity(controls: &Controls, policy: &Policy) -> Result<(String, String)> {
    hash(&controls.model_sha256)?;
    require(
        controls.adapter_scale
            == match policy.profile {
                QualificationProfile::StandardScaleOne => None,
                QualificationProfile::AppScale => Some(1.3),
            },
        "Qualification controls use a different adapter scale contract.",
    )?;
    require(
        matches!(
            controls.weight_representation.as_str(),
            "PQ2_0" | "current-repacked-PTQ1_0"
        ) && policy.contract["representations"][&controls.weight_representation]
            == controls.model_sha256,
        "Unpinned model or weight representation.",
    )?;
    for (actual, key) in [
        (&controls.runtime_commit, "runtimeCommit"),
        (&controls.adapter_sha256, "adapterSha256"),
        (&controls.template_sha256, "templateSha256"),
    ] {
        require(
            policy.contract["controls"][key].as_str() == Some(actual),
            "Unpinned qualification control.",
        )?;
    }
    for (actual, expected) in [
        (controls.context_tokens, 8192.0),
        (controls.batch_tokens, 128.0),
        (controls.microbatch_tokens, 64.0),
        (controls.threads, 4.0),
        (controls.seed, 42.0),
        (controls.max_output_tokens, 512.0),
        (controls.sampler.temperature, 0.0),
        (controls.sampler.top_p, 1.0),
        (controls.sampler.top_k, 1.0),
        (controls.sampler.min_p, 0.0),
        (controls.sampler.repeat_penalty, 1.0),
    ] {
        require(actual == expected, "Unmatched qualification control.")?;
    }
    let mut canonical = policy.contract["controls"].clone();
    canonical["sampler"] = json!({"minP": controls.sampler.min_p, "repeatPenalty": controls.sampler.repeat_penalty,
        "temperature": controls.sampler.temperature, "topK": controls.sampler.top_k, "topP": controls.sampler.top_p});
    // Legacy PowerShell writes these first two members before the sorted keys,
    // integer controls as integers, and sampler controls as doubles. This is a
    // versioned byte contract, not an arbitrary JSON serialization choice.
    let sorted: BTreeMap<_, _> = canonical
        .as_object()
        .ok_or("Canonical controls must be an object.")?
        .iter()
        .collect();
    let tail = serde_json::to_string(&sorted).map_err(|error| error.to_string())?;
    let canonical = format!(
        "{{\"modelSha256\":\"{}\",\"weightRepresentation\":\"{}\",{}",
        controls.model_sha256,
        controls.weight_representation,
        tail.strip_prefix('{')
            .ok_or("Canonical controls must be an object.")?
    );
    Ok((digest(&canonical), canonical))
}

fn take<T: DeserializeOwned>(request: &mut Map<String, Value>, key: &str) -> Result<T> {
    decode(
        request
            .remove(key)
            .ok_or_else(|| format!("Missing qualification request field: {key}"))?,
    )
}

/// Runs fixed plans/invocations, controls, scores or bounded file-score requests.
///
/// # Errors
/// Rejects malformed schemas, changed pins, mismatched evidence, unsafe external
/// paths, oversized/unreadable standard JSON, or unexpected request fields. Known valid
/// regressions return a rejected report; missing proofs/reviews remain pending.
pub fn run(request: Value) -> Result<Value> {
    let Value::Object(mut request) = request else {
        return Err("Qualification request must be an object.".into());
    };
    let operation: String = take(&mut request, "operation")?;
    if operation == "basis-intake" {
        return basis::run(request);
    }
    if operation == "basis-direction" {
        return basis::check_direction(request);
    }
    if matches!(
        operation.as_str(),
        "run" | "capture" | "screen-run" | "screen-capture"
    ) {
        return Err("Original Swift/Orca capture is retired. Use the producing revision to inspect capture, or use file-score and screen-file-score for retained evidence.".into());
    }
    if operation.starts_with("screen-") {
        return screen::run(&operation, request);
    }
    let profile = request
        .remove("qualificationProfile")
        .map(decode)
        .transpose()?
        .unwrap_or_default();
    let policy = policy_for_profile(profile)?;
    let result = match operation.as_str() {
        "plan" => {
            let mut plan = json!({"Contract": policy.contract, "ContractSha256": policy.contract_sha256, "Schedule": policy.schedule});
            if let Some(representation) = request.remove("weightRepresentation") {
                let representation: String = decode(representation)?;
                let repacked = match representation.as_str() {
                    "PQ2_0" => false,
                    "current-repacked-PTQ1_0" => true,
                    _ => return Err("Unpinned capture weight representation.".into()),
                };
                plan["CpuPolicy"] = bonsai_cpu_policy::policy(
                    bonsai_cpu_policy::Profile::SwiftPq2Assessment,
                    true,
                    repacked,
                )?;
            }
            plan
        }
        "invocations" => {
            let controls = take(&mut request, "controls")?;
            let model_path: String = take(&mut request, "modelPath")?;
            let (sha256, _) = control_identity(&controls, &policy)?;
            let samples = invocation::samples(&policy, &controls, &model_path)?;
            json!({"ControlsSha256": sha256, "Samples": samples})
        }
        "controls" => {
            let controls = take(&mut request, "controls")?;
            let (sha256, canonical) = control_identity(&controls, &policy)?;
            json!({"Sha256": sha256, "CanonicalJson": canonical})
        }
        "score" => score::score(
            take(&mut request, "evidence")?,
            take(&mut request, "review")?,
            &policy,
        )?,
        "file-score" => score_files(&mut request, |evidence, review| {
            score::score(evidence, review, &policy)
        })?,
        _ => return Err("Unknown qualification operation.".into()),
    };
    require(
        request.is_empty(),
        "Unrecognized qualification request field.",
    )?;
    Ok(result)
}

fn score_files(
    request: &mut Map<String, Value>,
    score: impl FnOnce(Value, Option<Value>) -> Result<Value>,
) -> Result<Value> {
    let evidence: String = take(request, "evidencePath")?;
    let review: Option<String> = take(request, "reviewPath")?;
    let evidence_pin = request
        .remove("evidenceSha256")
        .map(decode::<String>)
        .transpose()?;
    let review_pin = request
        .remove("reviewSha256")
        .map(decode::<String>)
        .transpose()?;
    require(
        review.is_some() || review_pin.is_none(),
        "A qualification review SHA-256 requires a review path.",
    )?;
    let (evidence, evidence_identity) = read_json(Path::new(&evidence), evidence_pin.as_deref())?;
    let review = review
        .as_deref()
        .map(|path| read_json(Path::new(path), review_pin.as_deref()))
        .transpose()?;
    let (review, review_identity) = review.map_or((None, Value::Null), |(value, identity)| {
        (Some(value), identity)
    });
    let mut result = score(evidence, review)?;
    result["EvidenceFile"] = evidence_identity;
    result["ReviewFile"] = review_identity;
    Ok(result)
}

fn read_json(path: &Path, expected_sha256: Option<&str>) -> Result<(Value, Value)> {
    let path = validate_path(path)?;
    let bytes = crate::bounded_input::read_regular_file(
        &path,
        JSON_LIMIT,
        "Qualification JSON exceeds its bounded input size.",
    )?;
    let digest = sha256(&bytes);
    require(
        !digest.is_empty() && expected_sha256.is_none_or(|expected| expected == digest),
        "Qualification JSON differs from its independently retained SHA-256.",
    )?;
    let identity = json!({
        "bytes": bytes.len(), "sha256": digest, "pinVerified": expected_sha256.is_some()
    });
    let text = decode_text(bytes)?;
    let value = crate::strict_json::decode(text.as_bytes())
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
    bounded_depth(&value, 32)?;
    Ok((value, identity))
}

fn bounded_depth(value: &Value, remaining: usize) -> Result<()> {
    match value {
        Value::Array(items) => {
            require(remaining > 0, "Qualification JSON exceeds its depth limit.")?;
            for item in items {
                bounded_depth(item, remaining - 1)?;
            }
        }
        Value::Object(fields) => {
            require(remaining > 0, "Qualification JSON exceeds its depth limit.")?;
            for item in fields.values() {
                bounded_depth(item, remaining - 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn expanded_path(path: &Path) -> Result<PathBuf> {
    let spelling = path.to_str().ok_or("Qualification path must be Unicode.")?;
    let namespace = spelling.replace('/', "\\");
    // Match %[^%]+%, permitting ordinary percent characters in filenames.
    let percent_positions: Vec<_> = spelling
        .match_indices('%')
        .map(|(index, _)| index)
        .collect();
    let unresolved = percent_positions
        .array_windows::<2>()
        .any(|pair| pair[1] > pair[0] + 1);
    require(
        path.is_absolute()
            && !unresolved
            && !namespace.starts_with("\\\\?\\")
            && !namespace.starts_with("\\\\.\\"),
        "Use an expanded absolute qualification path without device syntax.",
    )?;
    let full = std::path::absolute(path).map_err(|error| error.to_string())?;
    require(!full.components().any(|component| matches!(component, Component::Normal(name) if name.to_string_lossy().contains(':'))),
        "Alternate data stream paths are unsupported.")?;
    Ok(full)
}

fn validate_path(path: &Path) -> Result<PathBuf> {
    // Evidence paths retain Resolve-ExternalPath's contract, including UNC and
    // lexical dot-segment normalization. Credential creation has a different,
    // intentionally stricter local-drive policy and is not reused here.
    let full = expanded_path(path)?;
    for ancestor in full.ancestors() {
        match ancestor.symlink_metadata() {
            Ok(metadata) => {
                #[cfg(windows)]
                let reparse = {
                    use std::os::windows::fs::MetadataExt as _;
                    metadata.file_attributes() & 0x400 != 0 // FILE_ATTRIBUTE_REPARSE_POINT
                };
                #[cfg(not(windows))]
                let reparse = metadata.file_type().is_symlink();
                require(
                    !reparse,
                    "Reparse-point qualification storage is unsupported.",
                )?;
                if metadata.is_dir() {
                    match ancestor.join(".git").metadata() {
                        Ok(_) => {
                            return Err(
                                "Qualification storage must be outside Git repositories.".into()
                            );
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => return Err(error.to_string()),
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(full)
}

fn decode_text(mut bytes: Vec<u8>) -> Result<String> {
    // StreamReader uses strict UTF-8 initially, but BOM detection selects the
    // standard UTF-8/UTF-16/UTF-32 decoders with replacement fallback. Preserve that
    // behavior for embedded response identity, including replacement chars.
    if bytes.starts_with(&[0xff, 0xfe, 0, 0]) || bytes.starts_with(&[0, 0, 0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        let (units, trailing) = bytes[4..].as_chunks::<4>();
        let mut text: String = units
            .iter()
            .map(|chunk| {
                char::from_u32(if little {
                    u32::from_le_bytes(*chunk)
                } else {
                    u32::from_be_bytes(*chunk)
                })
                .unwrap_or(char::REPLACEMENT_CHARACTER)
            })
            .collect();
        if !trailing.is_empty() {
            text.push(char::REPLACEMENT_CHARACTER);
        }
        Ok(text)
    } else if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        Ok(if bytes[0] == 0xff {
            String::from_utf16le_lossy(&bytes[2..])
        } else {
            String::from_utf16be_lossy(&bytes[2..])
        })
    } else if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        // Remove the preamble in place so valid UTF-8 can reuse the input storage.
        drop(bytes.drain(..3));
        Ok(String::from_utf8_lossy_owned(bytes))
    } else {
        String::from_utf8(bytes).map_err(|error| error.to_string())
    }
}
