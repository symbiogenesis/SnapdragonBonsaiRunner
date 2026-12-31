//! Exact-runtime capture binding for the prepared DR-G2 enablement candidate.
//! Authentication of the independently supplied pins remains an external gate.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    time::Duration,
};

use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    BaseModelProfile, DrG2AppliedReviewReceipt, DrG2Evidence, MAX_DR_G2_EVIDENCE_BYTES,
    verify_dr_g2_digest,
};

const PRISM_LOCK: &str = include_str!("../../../../../config/prism-inference.lock.json");

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PromotionCapture {
    pub(super) receipt_path: PathBuf,
    pub(super) receipt_sha256: String,
    pub(super) helper_sha256: String,
    pub(super) responses_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Identity {
    bytes: u64,
    sha256: String,
    #[serde(default)]
    matched_expected_sha256: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Arm {
    prompt_id: String,
    arm: String,
    completed: bool,
    power_before: Value,
    power_after: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct OwnerClock {
    started_tick: u64,
    started_utc: String,
    clock_frequency: u64,
    inherited_deadline_tick: Option<u64>,
    deadline_tick: u64,
    effective_deadline_tick: u64,
}

impl OwnerClock {
    pub(super) fn contains_elapsed(&self, elapsed: Duration) -> bool {
        let span = self
            .effective_deadline_tick
            .saturating_sub(self.started_tick);
        self.clock_frequency != 0
            && elapsed.as_nanos()
                < (u128::from(span) * 1_000_000_000).div_ceil(u128::from(self.clock_frequency))
    }

    pub(super) fn verify(&self, budget_seconds: u64) -> crate::Result<()> {
        crate::native_acceptance_budget::utc_ticks(&self.started_utc)?;
        let deadline = budget_seconds
            .checked_mul(self.clock_frequency)
            .and_then(|span| self.started_tick.checked_add(span))
            .ok_or("DR-G2 promotion capture owner clock overflows.")?
            .min(self.inherited_deadline_tick.unwrap_or(u64::MAX));
        if !(1..=1_000_000_000_000).contains(&self.clock_frequency)
            || deadline != self.deadline_tick
            || self.effective_deadline_tick <= self.started_tick
            || self.effective_deadline_tick > deadline
        {
            return Err(
                "DR-G2 promotion capture does not retain the original owner deadline.".into(),
            );
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CaptureReceipt {
    schema_version: u32,
    operation: String,
    status: String,
    completed: bool,
    budget_exceeded: bool,
    owner_deadline_exceeded: bool,
    elapsed_milliseconds: u64,
    owner_elapsed_milliseconds: u64,
    time_budget_seconds: u64,
    owner_clock: OwnerClock,
    base_model: BaseModelProfile,
    base_model_sha256: String,
    candidate_adapter_sha256: String,
    candidate_adapter_bytes: u64,
    contract_sha256: String,
    evidence_sha256: String,
    responses_sha256: String,
    completed_zero_controls: usize,
    completed_thinking_on: usize,
    completed_thinking_off: usize,
    skipped_prompts: Vec<String>,
    incomplete_scored_answers: Vec<String>,
    zero_scale_mismatches: usize,
    helper_identity: Identity,
    model_identity: Identity,
    server_identity: Identity,
    server_launch_settings: Value,
    owner_power_before: Value,
    owner_power_after: Value,
    arm_power_observations: Vec<Arm>,
    lingering_server_count: usize,
    cred_dir_exists_after: bool,
    #[serde(default)]
    supplement: Option<Value>,
    #[serde(default)]
    completed_multimodal: usize,
    projector_identity: Option<Value>,
    candidate_factor_profile: Option<Value>,
    host_identity: Option<Value>,
    #[serde(default)]
    prompt_timings: Vec<Value>,
    reasoning_effort: Option<String>,
    reasoning_budget: Option<u32>,
    request_training_prompt_inventory_sha256: Option<String>,
}

pub(in crate::lora_diff_audit) fn locked_server() -> crate::Result<(String, u64, String)> {
    let lock: Value =
        serde_json::from_str(PRISM_LOCK).map_err(|error| crate::cli::bounded_json_error(&error))?;
    server_identity(&lock)
}

pub(super) fn server_identity(lock: &Value) -> crate::Result<(String, u64, String)> {
    let mut servers = lock["files"]
        .as_array()
        .ok_or("Compiled Prism lock lacks a file inventory.")?
        .iter()
        .filter(|file| file["name"] == "prism-inference-server.exe");
    let server = servers
        .next()
        .ok_or("Compiled Prism lock lacks its server.")?;
    if servers.next().is_some() {
        return Err("Compiled Prism lock has duplicate server entries.".into());
    }
    let sha256 = server["sha256"]
        .as_str()
        .filter(|digest| crate::identity::is_lower_hex(digest, 64))
        .ok_or("Invalid compiled Prism server digest.")?;
    let bytes = server["bytes"]
        .as_u64()
        .filter(|bytes| *bytes > 0)
        .ok_or("Invalid compiled Prism server byte length.")?;
    let commit = lock["commit"]
        .as_str()
        .filter(|commit| crate::identity::is_lower_hex(commit, 40))
        .ok_or("Invalid compiled Prism source revision.")?;
    Ok((sha256.to_owned(), bytes, commit.to_owned()))
}

impl PromotionCapture {
    pub(super) fn validate_request(&self) -> crate::Result<()> {
        bonsai_artifacts::validate_external_path(&self.receipt_path)
            .map_err(|error| error.to_string())?;
        if !crate::identity::is_lower_hex(&self.receipt_sha256, 64)
            || !crate::identity::is_lower_hex(&self.helper_sha256, 64)
            || !crate::identity::is_lower_hex(&self.responses_sha256, 64)
        {
            return Err(
                "DR-G2 promotion capture, responses and helper pins must be lowercase 64-hex."
                    .into(),
            );
        }
        Ok(())
    }

    pub(super) fn verify(
        &self,
        profile: BaseModelProfile,
        adapter_sha256: &str,
        adapter_bytes: u64,
        evidence: &DrG2Evidence,
        review: &DrG2AppliedReviewReceipt,
    ) -> crate::Result<Value> {
        let bytes = crate::bounded_input::read_regular_file(
            &self.receipt_path,
            MAX_DR_G2_EVIDENCE_BYTES,
            "DR-G2 promotion capture receipt exceeds 16 MiB.",
        )?;
        let digest = crate::identity::sha256(&bytes);
        verify_dr_g2_digest("promotion capture receipt", &digest, &self.receipt_sha256)?;
        let capture: CaptureReceipt = serde_json::from_value(
            crate::strict_json::decode(crate::bounded_input::strip_utf8_bom(&bytes))
                .map_err(|error| crate::cli::bounded_json_error(&error))?,
        )
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
        let (server_sha, server_bytes, commit) = locked_server()?;
        if capture.schema_version != 1
            || capture.operation != "dr-g2-capture"
            || capture.status != "capture-completed"
            || !capture.completed
            || capture.budget_exceeded
            || capture.owner_deadline_exceeded
            || !(30..=900).contains(&capture.time_budget_seconds)
            || capture.elapsed_milliseconds == 0
            || capture.elapsed_milliseconds > capture.owner_elapsed_milliseconds
            || !capture
                .owner_clock
                .contains_elapsed(Duration::from_millis(capture.owner_elapsed_milliseconds))
            || capture.lingering_server_count != 0
            || capture.cred_dir_exists_after
            || capture.supplement.is_some()
            || !capture.skipped_prompts.is_empty()
            || !capture.incomplete_scored_answers.is_empty()
            || capture.zero_scale_mismatches != 0
        {
            return Err("DR-G2 promotion requires one completed, in-budget capture with confirmed teardown.".into());
        }
        capture.owner_clock.verify(capture.time_budget_seconds)?;
        if capture.base_model != profile
            || profile != BaseModelProfile::Bonsai25Pq2
            || capture.base_model_sha256 != profile.base_model_sha256()?
            || capture.model_identity.sha256 != capture.base_model_sha256
            || capture.model_identity.bytes
                != bonsai_cpu_policy::Bonsai25Variant::Pq2.weight_bytes()
            || !capture.model_identity.matched_expected_sha256
            || capture.candidate_adapter_sha256 != adapter_sha256
            || capture.candidate_adapter_bytes != adapter_bytes
            || capture.contract_sha256 != evidence.contract_sha256
            || capture.evidence_sha256 != review.evidence_sha256
            || capture.responses_sha256 != self.responses_sha256
            || capture.helper_identity.sha256 != self.helper_sha256
            || capture.helper_identity.bytes == 0
            || capture.server_identity.sha256 != server_sha
            || capture.server_identity.bytes != server_bytes
            || !capture.server_identity.matched_expected_sha256
        {
            return Err("DR-G2 promotion capture differs from the current Prism server, independently pinned helper, exact model, candidate or reviewed capture.".into());
        }
        if capture.completed_zero_controls != evidence.zero_scale_controls.len()
            || capture.completed_thinking_on != evidence.thinking_on_prompts.len()
            || capture.completed_thinking_off != evidence.thinking_off_prompts.len()
            || capture.completed_multimodal != evidence.multimodal_prompts.len()
            || !capture.server_launch_settings["absent"].is_object()
            || capture.server_launch_settings["absent"]
                .as_object()
                .is_some_and(serde_json::Map::is_empty)
            || capture.server_launch_settings["absent"] != capture.server_launch_settings["loaded"]
        {
            return Err(
                "DR-G2 promotion capture has mismatched arm settings or prompt inventory.".into(),
            );
        }
        let mut expected = BTreeSet::new();
        for pair in &evidence.zero_scale_controls {
            for arm in ["zero-no-adapter", "zero-scale"] {
                expected.insert((pair.prompt_id.clone(), arm.to_owned()));
            }
        }
        for id in evidence
            .thinking_on_prompts
            .iter()
            .map(|pair| pair.prompt_id.as_str())
            .chain(
                evidence
                    .thinking_off_prompts
                    .iter()
                    .map(|pair| pair.prompt_id.as_str()),
            )
            .chain(
                evidence
                    .multimodal_prompts
                    .iter()
                    .map(|pair| pair.prompt_id.as_str()),
            )
        {
            for arm in ["baseline", "candidate"] {
                expected.insert((id.to_owned(), arm.to_owned()));
            }
        }
        let vision_settings = if evidence.vision_primary {
            Some(capture.vision_settings(evidence, &expected, &self.receipt_path)?)
        } else {
            None
        };
        let mut power_samples = Vec::new();
        for arm in capture.arm_power_observations {
            if !arm.completed || !expected.remove(&(arm.prompt_id, arm.arm)) {
                return Err("DR-G2 promotion capture has duplicate, unexpected or incomplete arm observations.".into());
            }
            power_samples
                .push(json!({"powerBefore": arm.power_before, "powerAfter": arm.power_after}));
        }
        if !expected.is_empty() {
            return Err("DR-G2 promotion capture has missing arm observations.".into());
        }
        // Only endpoint context is retained here: DR-C1/DR-C2 own any performance claim.
        let power = bonsai_cpu_policy::power::compare_samples(&power_samples);
        let mut result = json!({
            "receiptSha256": digest,
            "serverSha256": server_sha,
            "prismCommit": commit,
            "helperSha256": self.helper_sha256,
            "responsesSha256": capture.responses_sha256,
            "performanceQualified": false,
            "ownerPowerEndpoints": bonsai_cpu_policy::power::compare_endpoints(
                &capture.owner_power_before, &capture.owner_power_after),
            "armPowerEndpoints": power,
            "scope": "structural current-capture binding; independent authentication and DR-C1/DR-C2 are still required",
        });
        if let Some(settings) = vision_settings {
            result["visionComparisonSettings"] = settings;
            result["candidateFactorProfile"] = capture
                .candidate_factor_profile
                .ok_or("Missing verified vision adapter factor inventory.")?;
        }
        Ok(result)
    }
}

impl CaptureReceipt {
    // Record only configured inputs for matching. Answers and runtimes are measured outputs.
    fn vision_settings(
        &self,
        evidence: &DrG2Evidence,
        expected: &BTreeSet<(String, String)>,
        receipt_path: &std::path::Path,
    ) -> crate::Result<Value> {
        let projector = bonsai_cpu_policy::bonsai25_mmproj_artifact(
            receipt_path
                .parent()
                .ok_or("Missing capture receipt directory.")?,
        )?;
        let identity = self
            .projector_identity
            .as_ref()
            .ok_or("Missing captured projector.")?;
        let host = self
            .host_identity
            .as_ref()
            .ok_or("Missing observed vision capture host.")?;
        let settings = &self.server_launch_settings["absent"];
        let image_token_limit = bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS.to_string();
        if identity["sha256"] != projector.sha256
            || identity["bytes"] != projector.bytes
            || identity["matchedExpectedSha256"] != true
            || identity["imageMaxTokens"] != bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS
            || host["status"] != "observed"
            || host["processor_name"]
                .as_str()
                .and_then(bonsai_cpu_policy::hardware::SnapdragonFamily::from_processor_name)
                .is_none()
            || settings["imageMaxTokens"] != image_token_limit
            || settings["seed"] != "42"
            || settings["admissionPolicy"] != "calibrated-cow"
            || ["rowWorkers", "kvCache", "contextTokens", "memoryLimitBytes"]
                .iter()
                .any(|key| settings[*key].as_str().is_none_or(str::is_empty))
        {
            return Err("ZwZ2 capture needs the locked projector, a supported observed host and paired vision settings.".into());
        }
        let inventory: BTreeSet<_> = evidence
            .training_prompt_sha256s
            .iter()
            .map(String::as_str)
            .collect();
        let digest = crate::identity::sha256(
            inventory
                .into_iter()
                .collect::<Vec<_>>()
                .join("\n")
                .as_bytes(),
        );
        if self.request_training_prompt_inventory_sha256.as_ref() != Some(&digest) {
            return Err(
                "ZwZ2 capture requires its frozen training exclusion inventory pin.".into(),
            );
        }
        let mut controls: BTreeMap<&str, BTreeMap<&str, (bool, u64)>> = BTreeMap::new();
        let mut missing = expected.clone();
        for row in &self.prompt_timings {
            let id = row["promptId"]
                .as_str()
                .ok_or("Missing timing prompt ID.")?;
            let arm = row["arm"].as_str().ok_or("Missing timing arm.")?;
            let thinking = row["enableThinking"]
                .as_bool()
                .ok_or("Missing arm thinking mode.")?;
            let cap = row["maxCompletionTokens"]
                .as_u64()
                .filter(|n| (1..=4096).contains(n))
                .ok_or("Missing or invalid arm completion cap.")?;
            if !missing.remove(&(id.to_owned(), arm.to_owned())) {
                return Err("Unexpected or duplicate ZwZ2 timing arm.".into());
            }
            controls.entry(id).or_default().insert(arm, (thinking, cap));
        }
        if !missing.is_empty()
            || controls
                .values()
                .any(|pair| pair.len() != 2 || pair.values().next() != pair.values().last())
            || evidence
                .multimodal_prompts
                .iter()
                .any(|case| controls[case.prompt_id.as_str()]["baseline"].0)
        {
            return Err("ZwZ2 capture requires matching completion controls for every arm and Thinking OFF on images.".into());
        }
        let effort = self
            .reasoning_effort
            .as_ref()
            .filter(|v| !v.is_empty())
            .ok_or("Missing ZwZ2 reasoning effort.")?;
        Ok(json!({
            "projectorSha256": projector.sha256, "host": host, "launch": settings,
            "reasoningEffort": effort, "reasoningBudget": self.reasoning_budget,
            "promptControls": controls, "trainingInventorySha256": digest,
            "ownerStartedTick": self.owner_clock.started_tick, "ownerStartedUtc": self.owner_clock.started_utc,
            "ownerClockFrequency": self.owner_clock.clock_frequency, "timeBudgetSeconds": self.time_budget_seconds,
            "ownerDeadlineTick": self.owner_clock.deadline_tick,
        }))
    }
}

#[cfg(test)]
pub(super) fn fixture(
    evidence: &DrG2Evidence,
    raw_digest: &Value,
    adapter_bytes: u64,
    helper_sha: &str,
) -> crate::Result<Value> {
    let (server_sha, server_bytes, _) = locked_server()?;
    let mut arms = Vec::new();
    let mut add = |id: &str, arm: &str| {
        arms.push(json!({"promptId": id, "arm": arm, "completed": true,
            "powerBefore": null, "powerAfter": null}));
    };
    for pair in &evidence.zero_scale_controls {
        add(&pair.prompt_id, "zero-no-adapter");
        add(&pair.prompt_id, "zero-scale");
    }
    for id in evidence
        .thinking_on_prompts
        .iter()
        .map(|pair| &pair.prompt_id)
        .chain(
            evidence
                .thinking_off_prompts
                .iter()
                .map(|pair| &pair.prompt_id),
        )
    {
        add(id, "baseline");
        add(id, "candidate");
    }
    Ok(json!({
        "schemaVersion": 1, "operation": "dr-g2-capture", "status": "capture-completed",
        "completed": true, "budgetExceeded": false, "ownerDeadlineExceeded": false,
        "elapsedMilliseconds": 1, "ownerElapsedMilliseconds": 2, "timeBudgetSeconds": 30,
        "ownerClock":{"startedTick":1000,"startedUtc":"2026-12-01T00:00:00.0000000Z",
            "clockFrequency":1000,"inheritedDeadlineTick":null,"deadlineTick":31000,
            "effectiveDeadlineTick":31000},
        "baseModel": evidence.base_model, "baseModelSha256": evidence.base_model_sha256,
        "candidateAdapterSha256": evidence.candidate_adapter_sha256,
        "candidateAdapterBytes": adapter_bytes, "contractSha256": evidence.contract_sha256,
        "evidenceSha256": raw_digest, "responsesSha256": "33".repeat(32),
        "completedZeroControls": evidence.zero_scale_controls.len(),
        "completedThinkingOn": evidence.thinking_on_prompts.len(),
        "completedThinkingOff": evidence.thinking_off_prompts.len(),
        "skippedPrompts": [], "incompleteScoredAnswers": [], "zeroScaleMismatches": 0,
        "helperIdentity": {"bytes": 1, "sha256": helper_sha},
        "modelIdentity": {"bytes": bonsai_cpu_policy::Bonsai25Variant::Pq2.weight_bytes(),
            "sha256": evidence.base_model_sha256, "matchedExpectedSha256": true},
        "serverIdentity": {"bytes": server_bytes, "sha256": server_sha, "matchedExpectedSha256": true},
        "serverLaunchSettings": {"absent":{"seed":"42"}, "loaded":{"seed":"42"}},
        "ownerPowerBefore": null, "ownerPowerAfter": null,
        "armPowerObservations": arms, "lingeringServerCount": 0, "credDirExistsAfter": false,
    }))
}
