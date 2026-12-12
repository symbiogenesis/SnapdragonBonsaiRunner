//! Equal-byte KL-gap and Softmax-Fisher variable-rank LoRA reallocation (`dr-w1` / `reallocate-ranks`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::calibration_metrics::{
    KnapsackOption, per_site_fisher_weighted_kl_metrics, solve_multiple_choice_knapsack_maximize,
};

use super::gguf_adapter::{
    ExportDtype, ExportTensorPair, classify_families, hash_lora_gguf,
    read_lora_gguf_pairs_with_identity, sort_pairs_canonically, swift_base_dims_map,
    write_lora_gguf_with_limit,
};
use super::transform::{
    EditOutput, check_factor_value, target_layer_and_family_map, verify_published_adapter,
    verify_replayed_adapter,
};
use super::{Operation, Request, usize_to_f32};

pub(super) const DEFAULT_MAX_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_MAX_RANK: usize = 32;
const DEFAULT_CANDIDATE_RANKS: [usize; 9] = [0, 1, 2, 4, 8, 12, 16, 24, 32];
const MAX_SENSITIVITY_CAPTURE_BYTES: u64 = 48 * 1024 * 1024;

#[expect(
    clippy::as_conversions,
    reason = "LoRA rank fits cleanly inside IEEE-754 f64 significand bounds."
)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

/// Per-site diagnostic sensitivity measurement for variable-rank allocation.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct SiteSensitivityInput {
    pub(super) target: String,
    pub(super) reasoning_kl_gap: Option<f64>,
    pub(super) thinking_off_kl_penalty: Option<f64>,
    pub(super) softmax_fisher_weight: Option<f64>,
    pub(super) teacher_reasoning_logits: Option<Vec<Vec<f64>>>,
    pub(super) base_reasoning_logits: Option<Vec<Vec<f64>>>,
    pub(super) recovered_reasoning_logits: Option<Vec<Vec<f64>>>,
    pub(super) teacher_thinking_off_logits: Option<Vec<Vec<f64>>>,
    pub(super) base_thinking_off_logits: Option<Vec<Vec<f64>>>,
    pub(super) recovered_thinking_off_logits: Option<Vec<Vec<f64>>>,
}

/// Inline exploratory measurement bundle. A pinned producer file must obey
/// the narrower `ProducerSensitivityCapture` contract below.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct SensitivityCapture {
    expected_input_sha256: String,
    diagnostic_prompt_sha256s: Vec<String>,
    site_sensitivities: Vec<SiteSensitivityInput>,
}

/// The currently pinned Prism producer measures leave-one-out KL and a
/// single common Fisher weight over one exact teacher-forced token stream.
/// Do not silently interpret another measurement format as its output.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProducerSensitivityEntry {
    target: String,
    reasoning_kl_gap: f64,
    softmax_fisher_weight: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProducerSensitivityCapture {
    expected_input_sha256: String,
    diagnostic_prompt_sha256s: Vec<String>,
    site_sensitivities: Vec<ProducerSensitivityEntry>,
}

impl ProducerSensitivityCapture {
    fn into_capture(self) -> crate::Result<SensitivityCapture> {
        let common_weight = self
            .site_sensitivities
            .first()
            .ok_or("Pinned sensitivity capture contains no sites.")?
            .softmax_fisher_weight;
        if self.diagnostic_prompt_sha256s.len() != 1
            || !common_weight.is_finite()
            || !(0.0..=1.0).contains(&common_weight)
            || self.site_sensitivities.iter().any(|entry| {
                !entry.reasoning_kl_gap.is_finite()
                    || entry.reasoning_kl_gap < 0.0
                    || entry.softmax_fisher_weight.to_bits() != common_weight.to_bits()
            })
        {
            return Err("Pinned Prism sensitivity capture must contain one diagnostic token digest, nonnegative leave-one-out KL and one common finite Fisher weight in [0, 1].".into());
        }
        Ok(SensitivityCapture {
            expected_input_sha256: self.expected_input_sha256,
            diagnostic_prompt_sha256s: self.diagnostic_prompt_sha256s,
            site_sensitivities: self
                .site_sensitivities
                .into_iter()
                .map(|entry| SiteSensitivityInput {
                    target: entry.target,
                    reasoning_kl_gap: Some(entry.reasoning_kl_gap),
                    softmax_fisher_weight: Some(entry.softmax_fisher_weight),
                    ..Default::default()
                })
                .collect(),
        })
    }
}

/// Independently pinned bytes of the original Prism site-sensitivity output.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct SensitivityCapturePin {
    path: PathBuf,
    expected_sha256: String,
}

impl SensitivityCapturePin {
    fn load(&self, remaining: &mut u64) -> crate::Result<ProducerSensitivityCapture> {
        if !crate::identity::is_lower_hex(&self.expected_sha256, 64) {
            return Err("Expected a lowercase sensitivity capture SHA-256 pin.".into());
        }
        bonsai_artifacts::validate_external_path(&self.path).map_err(|error| error.to_string())?;
        let bytes = crate::bounded_input::read_regular_file(
            &self.path,
            *remaining,
            "Site sensitivity captures exceed 48 MiB in aggregate.",
        )?;
        *remaining -= u64::try_from(bytes.len()).map_err(|e| e.to_string())?;
        if crate::identity::sha256(&bytes) != self.expected_sha256 {
            return Err(
                "Site sensitivity capture differs from its independent SHA-256 pin.".into(),
            );
        }
        crate::bounded_input::read_json_bytes(&bytes)
    }
}

// Retain the strongest observed preservation signal for each site. A low
// sensitivity on one prompt must not erase high sensitivity on another.
fn combine_pins(
    mut pins: Vec<SensitivityCapturePin>,
    parent: &str,
) -> crate::Result<(SensitivityCapture, String)> {
    if !(2..=64).contains(&pins.len()) {
        return Err("sensitivityCapturePins requires 2 to 64 independent captures.".into());
    }
    pins.sort_by(|a, b| a.expected_sha256.cmp(&b.expected_sha256));
    let mut hash = crate::identity::Hasher::new()?;
    hash.update(b"bonsai-sensitivity-max-fisher-kl-v1\0")?;
    let mut remaining = MAX_SENSITIVITY_CAPTURE_BYTES;
    let mut prompts = BTreeSet::new();
    let mut maxima = BTreeMap::<String, (f64, SiteSensitivityInput)>::new();
    for (index, pin) in pins.into_iter().enumerate() {
        let capture = pin.load(&mut remaining)?.into_capture()?;
        hash.update(pin.expected_sha256.as_bytes())?;
        if capture.expected_input_sha256 != parent
            || !prompts.insert(capture.diagnostic_prompt_sha256s[0].clone())
        {
            return Err(
                "Every sensitivity capture requires the same parent and a distinct token stream."
                    .into(),
            );
        }
        let mut measured = BTreeSet::new();
        for site in capture.site_sensitivities {
            if !measured.insert(site.target.clone())
                || (index != 0 && !maxima.contains_key(&site.target))
            {
                return Err(
                    "All sensitivity captures must measure the same distinct sites.".into(),
                );
            }
            let utility = evaluate_site_sensitivity(&site, 1.0)?.weighted_utility;
            if maxima
                .get(&site.target)
                .is_none_or(|(best, _)| *best < utility)
            {
                maxima.insert(site.target.clone(), (utility, site));
            }
        }
        if measured.len() != maxima.len() {
            return Err("Incomplete sensitivity site inventory.".into());
        }
    }
    Ok((
        SensitivityCapture {
            expected_input_sha256: parent.to_owned(),
            diagnostic_prompt_sha256s: prompts.into_iter().collect(),
            site_sensitivities: maxima.into_values().map(|(_, site)| site).collect(),
        },
        hash.finalize_hex()?,
    ))
}

/// Request configuration for `reallocate-ranks`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ReallocateRanksConfig {
    pub(super) expected_input_sha256: Option<String>,
    pub(super) preserve_unmeasured: bool,
    pub(super) require_smaller: bool,
    pub(super) max_payload_bytes: Option<u64>,
    pub(super) min_rank: Option<usize>,
    pub(super) max_rank: Option<usize>,
    pub(super) candidate_ranks: Option<Vec<usize>>,
    pub(super) export_dtype: Option<ExportDtype>,
    pub(super) diagnostic_prompt_sha256s: Vec<String>,
    pub(super) thinking_off_penalty_weight: Option<f64>,
    pub(super) site_sensitivities: Vec<SiteSensitivityInput>,
    pub(super) sensitivity_capture: Option<SensitivityCapture>,
    pub(super) sensitivity_capture_pin: Option<SensitivityCapturePin>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) sensitivity_capture_pins: Option<Vec<SensitivityCapturePin>>,
    #[serde(skip)]
    capture_sha256: Option<String>,
}

impl ReallocateRanksConfig {
    pub(super) fn validate_replay(&self) -> crate::Result<()> {
        if self.capture_sha256.is_none() || !self.require_smaller {
            return Err("Sensitivity-guided edit replay requires sensitivityCapturePin, preserveUnmeasured and requireSmaller.".into());
        }
        validate_reallocate_config(self)
    }

    pub(super) fn consume_capture(&mut self) -> crate::Result<()> {
        let capture = if let Some(pins) = self.sensitivity_capture_pins.take() {
            if self.sensitivity_capture_pin.is_some()
                || self.sensitivity_capture.is_some()
                || !self.site_sensitivities.is_empty()
                || !self.preserve_unmeasured
                || !self.require_smaller
            {
                return Err("sensitivityCapturePins is exclusive and requires preserveUnmeasured and requireSmaller.".into());
            }
            let parent = self
                .expected_input_sha256
                .as_deref()
                .ok_or("Missing expectedInputSha256.")?;
            let (capture, digest) = combine_pins(pins, parent)?;
            self.capture_sha256 = Some(digest);
            Some(capture)
        } else if let Some(pin) = self.sensitivity_capture_pin.take() {
            if self.sensitivity_capture.is_some()
                || !self.site_sensitivities.is_empty()
                || self.expected_input_sha256.is_none()
                || !crate::identity::is_lower_hex(&pin.expected_sha256, 64)
            {
                return Err("sensitivityCapturePin requires an independent parent digest and is the exclusive measurement source.".into());
            }
            let mut remaining = MAX_SENSITIVITY_CAPTURE_BYTES;
            let capture = pin.load(&mut remaining)?;
            self.capture_sha256 = Some(pin.expected_sha256);
            Some(capture.into_capture()?)
        } else {
            self.sensitivity_capture.take()
        };
        let Some(capture) = capture else {
            return Ok(());
        };
        if !self.site_sensitivities.is_empty() {
            return Err(
                "Choose sensitivityCapture or siteSensitivities as the measurement source.".into(),
            );
        }
        if self
            .expected_input_sha256
            .as_ref()
            .is_some_and(|expected| *expected != capture.expected_input_sha256)
        {
            return Err("Sensitivity capture differs from expectedInputSha256.".into());
        }
        if !self.diagnostic_prompt_sha256s.is_empty()
            && (self
                .diagnostic_prompt_sha256s
                .iter()
                .collect::<BTreeSet<_>>()
                != capture.diagnostic_prompt_sha256s.iter().collect()
                || self
                    .diagnostic_prompt_sha256s
                    .iter()
                    .collect::<BTreeSet<_>>()
                    .len()
                    != self.diagnostic_prompt_sha256s.len())
        {
            return Err(
                "Sensitivity capture differs from the selected diagnosticPromptSha256s.".into(),
            );
        }
        self.expected_input_sha256 = Some(capture.expected_input_sha256);
        self.site_sensitivities = capture.site_sensitivities;
        self.diagnostic_prompt_sha256s = capture.diagnostic_prompt_sha256s;
        Ok(())
    }
}

struct EvaluatedSensitivity {
    reasoning_kl_gap: f64,
    thinking_off_penalty: f64,
    fisher_weight: f64,
    weighted_utility: f64,
}

pub(super) fn validate_reallocate_config(config: &ReallocateRanksConfig) -> crate::Result<()> {
    if config.require_smaller
        && (!config.preserve_unmeasured || config.expected_input_sha256.is_none())
    {
        return Err(
            "reallocateConfig.requireSmaller requires expectedInputSha256 and preserveUnmeasured."
                .into(),
        );
    }
    if config
        .expected_input_sha256
        .as_ref()
        .is_some_and(|digest| !crate::identity::is_lower_hex(digest, 64))
    {
        return Err(
            "reallocateConfig.expectedInputSha256 must be a lowercase 64-hex SHA-256 digest."
                .into(),
        );
    }
    let max_payload = config
        .max_payload_bytes
        .unwrap_or(DEFAULT_MAX_PAYLOAD_BYTES);
    if max_payload == 0 || max_payload > DEFAULT_MAX_PAYLOAD_BYTES {
        return Err(format!(
            "reallocateConfig.maxPayloadBytes must be in 1..={DEFAULT_MAX_PAYLOAD_BYTES}, got {max_payload}."
        ));
    }
    let min_rank = config.min_rank.unwrap_or(0);
    let max_rank = config.max_rank.unwrap_or(DEFAULT_MAX_RANK);
    if max_rank == 0 || max_rank > DEFAULT_MAX_RANK {
        return Err(format!(
            "reallocateConfig.maxRank must lie in 1..={DEFAULT_MAX_RANK}, got {max_rank}."
        ));
    }
    if min_rank > max_rank {
        return Err(format!(
            "reallocateConfig.minRank ({min_rank}) cannot exceed maxRank ({max_rank})."
        ));
    }
    let candidates = normalized_candidates(config, min_rank, max_rank)?;
    if candidates.is_empty() {
        return Err("reallocateConfig.candidateRanks must produce at least one rank.".into());
    }
    let penalty_weight = config.thinking_off_penalty_weight.unwrap_or(1.0);
    if !penalty_weight.is_finite() || penalty_weight < 0.0 {
        return Err(
            "reallocateConfig.thinkingOffPenaltyWeight must be finite and non-negative.".into(),
        );
    }
    if config.diagnostic_prompt_sha256s.is_empty() {
        return Err(
            "reallocateConfig.diagnosticPromptSha256s must be non-empty so split disjointness can be audited."
                .into(),
        );
    }
    let mut seen_digests = BTreeSet::new();
    for digest in &config.diagnostic_prompt_sha256s {
        if !crate::identity::is_lower_hex(digest, 64) {
            return Err(
                "reallocateConfig.diagnosticPromptSha256s must contain only lowercase 64-hex SHA-256 digests."
                    .into(),
            );
        }
        if !seen_digests.insert(digest) {
            return Err(
                "reallocateConfig.diagnosticPromptSha256s must not repeat a digest.".into(),
            );
        }
    }
    if config.site_sensitivities.is_empty() {
        return Err("reallocateConfig.siteSensitivities must contain at least one site.".into());
    }
    let mut seen_targets = BTreeSet::new();
    for entry in &config.site_sensitivities {
        if entry.target.trim().is_empty() {
            return Err("reallocateConfig.siteSensitivities contains an empty target.".into());
        }
        if !seen_targets.insert(entry.target.as_str()) {
            return Err(format!(
                "Duplicate target '{}' in reallocateConfig.siteSensitivities.",
                entry.target
            ));
        }
        let _ = evaluate_site_sensitivity(entry, penalty_weight)?;
    }
    Ok(())
}

fn normalized_candidates(
    config: &ReallocateRanksConfig,
    min_rank: usize,
    max_rank: usize,
) -> crate::Result<Vec<usize>> {
    let mut ranks = match &config.candidate_ranks {
        Some(list) => list.clone(),
        None => DEFAULT_CANDIDATE_RANKS
            .into_iter()
            .filter(|&r| r >= min_rank && r <= max_rank)
            .collect(),
    };
    if ranks.is_empty() {
        return Err("reallocateConfig.candidateRanks must not be empty.".into());
    }
    ranks.sort_unstable();
    ranks.dedup();
    for &r in &ranks {
        if r < min_rank || r > max_rank {
            return Err(format!(
                "reallocateConfig.candidateRanks entry {r} is outside [{min_rank}, {max_rank}]."
            ));
        }
    }
    Ok(ranks)
}

fn evaluate_site_sensitivity(
    entry: &SiteSensitivityInput,
    penalty_weight: f64,
) -> crate::Result<EvaluatedSensitivity> {
    if (entry.reasoning_kl_gap.is_some()
        && (entry.teacher_reasoning_logits.is_some()
            || entry.base_reasoning_logits.is_some()
            || entry.recovered_reasoning_logits.is_some()))
        || (entry.thinking_off_kl_penalty.is_some()
            && (entry.teacher_thinking_off_logits.is_some()
                || entry.base_thinking_off_logits.is_some()
                || entry.recovered_thinking_off_logits.is_some()))
    {
        return Err(format!(
            "Site '{}' supplies both a scalar and raw logits for the same sensitivity measurement.",
            entry.target
        ));
    }
    let fisher_weight = entry.softmax_fisher_weight.unwrap_or(1.0);
    if !fisher_weight.is_finite() || fisher_weight < 0.0 {
        return Err(format!(
            "Site '{}' softmaxFisherWeight must be finite and non-negative.",
            entry.target
        ));
    }

    let reasoning_kl_gap = match (
        &entry.teacher_reasoning_logits,
        &entry.base_reasoning_logits,
        &entry.recovered_reasoning_logits,
    ) {
        (Some(teacher), Some(base), Some(recovered)) => {
            let (_, _, gap) = per_site_fisher_weighted_kl_metrics(teacher, base, recovered)?;
            gap
        }
        (None, None, None) => {
            let gap = entry.reasoning_kl_gap.ok_or_else(|| {
                format!(
                    "Site '{}' requires reasoningKlGap or raw reasoning logits tuple.",
                    entry.target
                )
            })?;
            if !gap.is_finite() {
                return Err(format!(
                    "Site '{}' reasoningKlGap must be finite.",
                    entry.target
                ));
            }
            gap
        }
        (None, _, _) => {
            return Err(format!(
                "Site '{}' requires teacherReasoningLogits when raw reasoning logits are supplied.",
                entry.target
            ));
        }
        (_, None, _) => {
            return Err(format!(
                "Site '{}' requires baseReasoningLogits when raw reasoning logits are supplied.",
                entry.target
            ));
        }
        (_, _, None) => {
            return Err(format!(
                "Site '{}' requires recoveredReasoningLogits when raw reasoning logits are supplied.",
                entry.target
            ));
        }
    };

    let thinking_off_penalty = match (
        &entry.teacher_thinking_off_logits,
        &entry.base_thinking_off_logits,
        &entry.recovered_thinking_off_logits,
    ) {
        (Some(teacher), Some(base), Some(recovered)) => {
            let (_, _, gap_off) = per_site_fisher_weighted_kl_metrics(teacher, base, recovered)?;
            (-gap_off).max(0.0)
        }
        (None, None, None) => {
            if let Some(penalty) = entry.thinking_off_kl_penalty {
                if !penalty.is_finite() || penalty < 0.0 {
                    return Err(format!(
                        "Site '{}' thinkingOffKlPenalty must be finite and non-negative.",
                        entry.target
                    ));
                }
                penalty
            } else {
                0.0
            }
        }
        (None, _, _) => {
            return Err(format!(
                "Site '{}' requires teacherThinkingOffLogits when raw Thinking-OFF logits are supplied.",
                entry.target
            ));
        }
        (_, None, _) => {
            return Err(format!(
                "Site '{}' requires baseThinkingOffLogits when raw Thinking-OFF logits are supplied.",
                entry.target
            ));
        }
        (_, _, None) => {
            return Err(format!(
                "Site '{}' requires recoveredThinkingOffLogits when raw Thinking-OFF logits are supplied.",
                entry.target
            ));
        }
    };

    let weighted_utility = fisher_weight * reasoning_kl_gap - penalty_weight * thinking_off_penalty;
    if !weighted_utility.is_finite() {
        return Err(format!(
            "Site '{}' weighted sensitivity utility is nonfinite.",
            entry.target
        ));
    }
    Ok(EvaluatedSensitivity {
        reasoning_kl_gap,
        thinking_off_penalty,
        fisher_weight,
        weighted_utility,
    })
}

fn ranked_mode_energy_profile(pair: &ExportTensorPair) -> crate::Result<(Vec<usize>, Vec<f64>)> {
    let mut modes: Vec<(usize, f64)> = Vec::with_capacity(pair.rank);
    let mut total_energy = 0.0_f64;
    for k in 0..pair.rank {
        let mut a_sq = 0.0_f64;
        let a_off = k * pair.in_features;
        for col in 0..pair.in_features {
            let v = f64::from(pair.lora_a_f32[a_off + col]);
            a_sq += v * v;
        }
        let mut b_sq = 0.0_f64;
        for row in 0..pair.out_features {
            let v = f64::from(pair.lora_b_f32[row * pair.rank + k]);
            b_sq += v * v;
        }
        let energy = a_sq * b_sq;
        if !energy.is_finite() {
            return Err(format!(
                "Non-finite mode Frobenius energy on '{}' mode {k}.",
                pair.gguf_base_name
            ));
        }
        total_energy += energy;
        modes.push((k, energy));
    }
    modes.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    let sorted_indices: Vec<usize> = modes.iter().map(|&(idx, _)| idx).collect();
    let mut cum_fractions = Vec::with_capacity(pair.rank + 1);
    cum_fractions.push(0.0_f64);
    let mut running = 0.0_f64;
    for (pos, &(_, energy)) in modes.iter().enumerate() {
        running += energy;
        let frac = if total_energy > 0.0 {
            (running / total_energy).clamp(0.0, 1.0)
        } else {
            usize_to_f64(pos + 1) / usize_to_f64(pair.rank)
        };
        cum_fractions.push(frac);
    }
    Ok((sorted_indices, cum_fractions))
}

/// Run `reallocate-ranks` against the built-in Swift geometry contract.
pub(super) fn run_reallocate_ranks(request: &Request) -> crate::Result<Value> {
    let base_dims = swift_base_dims_map();
    run_reallocate_ranks_with_dims(request, &base_dims)
}

/// Run `reallocate-ranks` with explicit tensor dimensions (production and test entry point).
pub(super) fn run_reallocate_ranks_with_dims(
    request: &Request,
    base_dims: &BTreeMap<String, (usize, usize, &'static str)>,
) -> crate::Result<Value> {
    if request.operation != Operation::ReallocateRanks {
        return Err("run_reallocate_ranks requires reallocate-ranks operation.".into());
    }
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("reallocate-ranks requires outputPath.")?;
    run_reallocation(
        request,
        base_dims,
        EditOutput::Publish {
            path: output_path,
            source: None,
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep allocation, canonical factors and publication or read-only replay together."
)]
pub(super) fn run_reallocation(
    request: &Request,
    base_dims: &BTreeMap<String, (usize, usize, &'static str)>,
    output: EditOutput<'_>,
) -> crate::Result<Value> {
    let adapter_path = request
        .adapter_path
        .as_ref()
        .ok_or("Rank allocation requires adapterPath.")?;
    let config = request
        .reallocate_config
        .as_ref()
        .ok_or("reallocate-ranks requires reallocateConfig.")?;
    let expected_bytes = match &output {
        EditOutput::Publish { source: None, .. } => {
            validate_reallocate_config(config)?;
            None
        }
        EditOutput::Publish {
            source: Some(source),
            ..
        }
        | EditOutput::Replay { source, .. } => {
            config.validate_replay()?;
            if config.expected_input_sha256.as_deref() != Some(source.sha256.as_str()) {
                return Err("Rank reduction replay requires the locked DaisyRose parent.".into());
            }
            Some(source.bytes)
        }
    };

    let loaded = read_lora_gguf_pairs_with_identity(
        adapter_path,
        base_dims,
        expected_bytes,
        config.expected_input_sha256.as_deref(),
    )
    .map_err(|error| {
        format!("Cannot admit reallocation parent against expectedInputSha256: {error}")
    })?;
    if config
        .expected_input_sha256
        .as_ref()
        .is_some_and(|expected| *expected != loaded.sha256)
    {
        return Err(
            "reallocate-ranks input SHA-256 differs from reallocateConfig.expectedInputSha256."
                .into(),
        );
    }
    let layer_map = target_layer_and_family_map();
    let available_targets: BTreeSet<&str> = loaded
        .pairs
        .iter()
        .map(|p| p.gguf_base_name.as_str())
        .collect();
    let penalty_weight = config.thinking_off_penalty_weight.unwrap_or(1.0);
    let mut sensitivity_by_target = BTreeMap::new();
    for entry in &config.site_sensitivities {
        if !available_targets.contains(entry.target.as_str()) {
            return Err(format!(
                "reallocateConfig.siteSensitivities target '{}' is missing from source adapter.",
                entry.target
            ));
        }
        let evaluated = evaluate_site_sensitivity(entry, penalty_weight)?;
        sensitivity_by_target.insert(entry.target.as_str(), evaluated);
    }

    let max_payload_bytes = config
        .max_payload_bytes
        .unwrap_or(DEFAULT_MAX_PAYLOAD_BYTES);
    let min_rank = config.min_rank.unwrap_or(0);
    let max_rank = config.max_rank.unwrap_or(DEFAULT_MAX_RANK);
    let candidates = normalized_candidates(config, min_rank, max_rank)?;
    let default_dtype = if config.preserve_unmeasured {
        loaded.dtype
    } else {
        ExportDtype::F16
    };
    let out_dtype = config.export_dtype.unwrap_or(default_dtype);
    if config.preserve_unmeasured && out_dtype != loaded.dtype {
        return Err("reallocateConfig.preserveUnmeasured requires the source factor dtype.".into());
    }
    let elem_bytes = u64::try_from(out_dtype.byte_width()).map_err(|e| e.to_string())?;

    let mut groups: Vec<Vec<KnapsackOption>> = Vec::with_capacity(loaded.pairs.len());
    let mut site_option_ranks: Vec<Vec<usize>> = Vec::with_capacity(loaded.pairs.len());
    let mut site_option_energy_fracs: Vec<Vec<f64>> = Vec::with_capacity(loaded.pairs.len());
    let mut site_modes: Vec<Vec<usize>> = Vec::with_capacity(loaded.pairs.len());
    let mut selected_dtype_parent_bytes = 0_u64;

    for pair in &loaded.pairs {
        let sensitivity = sensitivity_by_target.get(pair.gguf_base_name.as_str());
        let fixed = config.preserve_unmeasured && sensitivity.is_none();
        let (modes, cum_fracs) = if fixed {
            (Vec::new(), Vec::new())
        } else {
            ranked_mode_energy_profile(pair)?
        };
        let utility = sensitivity.map_or(0.0, |s| s.weighted_utility);
        let allowed_ranks = if fixed {
            if !(min_rank..=max_rank).contains(&pair.rank) {
                return Err(format!(
                    "Unmeasured target '{}' has source rank {} outside reallocateConfig rank bounds.",
                    pair.gguf_base_name, pair.rank
                ));
            }
            std::slice::from_ref(&pair.rank)
        } else {
            candidates.as_slice()
        };
        let elems_per_rank = u64::try_from(pair.in_features + pair.out_features)
            .map_err(|e| e.to_string())?
            .checked_mul(elem_bytes)
            .ok_or("Per-rank site byte size overflow.")?;
        let parent_site_bytes = elems_per_rank
            .checked_mul(u64::try_from(pair.rank).map_err(|e| e.to_string())?)
            .ok_or("Parent site factor byte size overflow.")?;
        selected_dtype_parent_bytes = selected_dtype_parent_bytes
            .checked_add(parent_site_bytes)
            .ok_or("Parent factor byte size overflow.")?;

        let mut group_opts = Vec::new();
        let mut group_ranks = Vec::new();
        let mut group_fracs = Vec::new();
        for &r in allowed_ranks {
            if r > pair.rank {
                continue;
            }
            let cost = if r == 0 {
                0
            } else {
                elems_per_rank
                    .checked_mul(u64::try_from(r).map_err(|e| e.to_string())?)
                    .ok_or("Candidate factor byte size overflow.")?
            };
            let frac = if fixed { 1.0 } else { cum_fracs[r] };
            let value = if r == 0 { 0.0 } else { utility * frac };
            group_opts.push(KnapsackOption { cost, value });
            group_ranks.push(r);
            group_fracs.push(frac);
        }
        if group_opts.is_empty() {
            return Err(format!(
                "No feasible candidate rank in {:?} fits loaded rank {} on '{}'.",
                allowed_ranks, pair.rank, pair.gguf_base_name
            ));
        }
        groups.push(group_opts);
        site_option_ranks.push(group_ranks);
        site_option_energy_fracs.push(group_fracs);
        site_modes.push(modes);
    }

    // Apply the strict reduction while choosing ranks. Checking it only after
    // solving can reject a feasible reduction when the whole parent fits.
    let allocation_budget = if config.require_smaller {
        max_payload_bytes.min(
            selected_dtype_parent_bytes
                .checked_sub(1)
                .ok_or("Empty parent factor payload.")?,
        )
    } else {
        max_payload_bytes
    };
    let chosen_indices = solve_multiple_choice_knapsack_maximize(&groups, allocation_budget)?;
    let max_allocated_rank = chosen_indices
        .iter()
        .zip(&site_option_ranks)
        .map(|(&choice, ranks)| ranks[choice])
        .max()
        .unwrap_or(0);
    if max_allocated_rank == 0 {
        return Err(
            "reallocate-ranks zeroed all target sites (increase reasoning sensitivity or budget)."
                .into(),
        );
    }
    let new_alpha = if config.preserve_unmeasured {
        loaded.alpha
    } else {
        usize_to_f32(max_allocated_rank)
    };
    let mut final_pairs = Vec::with_capacity(loaded.pairs.len());
    let mut per_site_ranks = BTreeMap::new();
    let mut allocations_json = Vec::with_capacity(loaded.pairs.len());
    let mut families_used = BTreeSet::new();
    let mut total_factor_bytes = 0_u64;
    let mut zeroed_sites = 0_usize;
    let mut total_utility = 0.0_f64;

    for (idx, pair) in loaded.pairs.into_iter().enumerate() {
        let choice = chosen_indices[idx];
        let alloc_rank = site_option_ranks[idx][choice];
        let option = groups[idx][choice];
        let frac = site_option_energy_fracs[idx][choice];
        per_site_ranks.insert(pair.gguf_base_name.clone(), alloc_rank);
        total_factor_bytes = total_factor_bytes
            .checked_add(option.cost)
            .ok_or("Total reallocated factor byte count overflow.")?;
        total_utility += option.value;

        let sensitivity = sensitivity_by_target.get(pair.gguf_base_name.as_str());
        allocations_json.push(json!({
            "target": pair.gguf_base_name,
            "sourceRank": pair.rank,
            "allocatedRank": alloc_rank,
            "sensitivityMeasured": sensitivity.is_some(),
            "factorPayloadBytes": option.cost,
            "reasoningKlGap": sensitivity.map_or(0.0, |s| s.reasoning_kl_gap),
            "thinkingOffPenalty": sensitivity.map_or(0.0, |s| s.thinking_off_penalty),
            "softmaxFisherWeight": sensitivity.map_or(1.0, |s| s.fisher_weight),
            "netUtility": option.value,
            "retainedEnergyFraction": frac,
        }));

        if alloc_rank == 0 {
            zeroed_sites += 1;
            continue;
        }
        let &(_, inv_family) = layer_map
            .get(&pair.gguf_base_name)
            .ok_or_else(|| format!("Unknown Swift layer for '{}'.", pair.gguf_base_name))?;
        let family = base_dims
            .get(&pair.gguf_base_name)
            .map_or(inv_family, |&(_, _, f)| f);
        families_used.insert(family);
        if config.preserve_unmeasured && alloc_rank == pair.rank {
            final_pairs.push(pair);
            continue;
        }
        let s1 = (f64::from(loaded.alpha) / usize_to_f64(pair.rank)).sqrt();
        let s2 = (usize_to_f64(alloc_rank) / f64::from(new_alpha)).sqrt();
        let selected = &site_modes[idx][..alloc_rank];
        let mut lora_a_f32 = Vec::with_capacity(alloc_rank * pair.in_features);
        for &src_k in selected {
            let row_off = src_k * pair.in_features;
            for col in 0..pair.in_features {
                let value = f64::from(pair.lora_a_f32[row_off + col]) * s1 * s2;
                lora_a_f32.push(check_factor_value(value, out_dtype, "reallocated lora_a")?);
            }
        }
        let mut lora_b_f32 = Vec::with_capacity(pair.out_features * alloc_rank);
        for row in 0..pair.out_features {
            let row_off = row * pair.rank;
            for &src_k in selected {
                let value = f64::from(pair.lora_b_f32[row_off + src_k]) * s1 * s2;
                lora_b_f32.push(check_factor_value(value, out_dtype, "reallocated lora_b")?);
            }
        }
        final_pairs.push(ExportTensorPair {
            gguf_base_name: pair.gguf_base_name,
            in_features: pair.in_features,
            out_features: pair.out_features,
            rank: alloc_rank,
            lora_a_f32,
            lora_b_f32,
        });
    }

    if config.require_smaller && total_factor_bytes >= selected_dtype_parent_bytes {
        return Err("Rank reduction did not decrease the parent factor payload.".into());
    }

    sort_pairs_canonically(&mut final_pairs);

    let canonical_digests: BTreeSet<String> =
        config.diagnostic_prompt_sha256s.iter().cloned().collect();
    let training_prompt_sha256s: Vec<String> = canonical_digests.into_iter().collect();
    // At this point consume_capture has resolved any path into typed
    // measurements; never bind machine-local receipt paths into derivation.
    let fit_input_sha256 = {
        let mut hasher = crate::identity::Hasher::new()?;
        hasher.update(b"bonsai-reallocate-ranks-input-v1\0")?;
        hasher.update(
            &serde_json::to_vec(&json!({
                "sourceAdapterSha256": loaded.sha256,
                "sensitivityCaptureSha256": config.capture_sha256,
                "config": config,
            }))
            .map_err(|error| error.to_string())?,
        )?;
        hasher.finalize_hex()?
    };

    let mut meta: Vec<(String, String)> = loaded
        .provenance_meta
        .into_iter()
        .filter(|(k, _)| {
            k != "bonsai.composition.reallocate_parent_sha256"
                && k != "bonsai.composition.reallocate_method"
                && k != "bonsai.composition.reallocate_fit_input_sha256"
                && k != "bonsai.composition.reallocate_capture_sha256"
        })
        .collect();
    meta.push((
        "bonsai.composition.reallocate_parent_sha256".to_owned(),
        loaded.sha256.clone(),
    ));
    meta.push((
        "bonsai.composition.reallocate_method".to_owned(),
        "kl-gap-fisher-knapsack-v1".to_owned(),
    ));
    meta.push((
        "bonsai.composition.reallocate_fit_input_sha256".to_owned(),
        fit_input_sha256.clone(),
    ));
    if let Some(digest) = &config.capture_sha256 {
        meta.push((
            "bonsai.composition.reallocate_capture_sha256".to_owned(),
            digest.clone(),
        ));
    }
    let meta_refs: Vec<(&str, &str)> = meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();

    let max_file_bytes = config.require_smaller.then_some(loaded.bytes - 1);
    let (written, verification) = match &output {
        EditOutput::Publish { path, .. } => {
            let written = write_lora_gguf_with_limit(
                path,
                out_dtype,
                new_alpha,
                &meta_refs,
                &final_pairs,
                max_file_bytes,
            )?;
            let verification = verify_published_adapter(
                path,
                &written.sha256,
                written.bytes,
                max_allocated_rank,
                final_pairs.len(),
                base_dims,
            )?;
            (written, verification)
        }
        EditOutput::Replay { candidate, .. } => {
            let replayed = hash_lora_gguf(out_dtype, new_alpha, &meta_refs, &final_pairs)?;
            if replayed.bytes >= loaded.bytes {
                return Err(
                    "Replayed candidate does not reduce the parent GGUF byte count.".into(),
                );
            }
            let (envelope, _, _) = classify_families(&families_used);
            let verification =
                verify_replayed_adapter(candidate, &loaded.sha256, envelope, &replayed, base_dims)?;
            (replayed, verification)
        }
    };

    let mut receipt = json!({
        "schemaVersion": 1,
        "operation": request.operation,
        "published": matches!(output, EditOutput::Publish { .. }),
        "sourceAdapterSha256": loaded.sha256,
        "fitInputSha256": fit_input_sha256,
        "sensitivityCaptureSha256": config.capture_sha256,
        "sourceGgufFileBytes": loaded.bytes,
        "sensitivityAggregation": if config.capture_sha256.is_some() && config.diagnostic_prompt_sha256s.len()>1 { Some("max-fisher-kl-v1") } else { None },
        "sha256": written.sha256,
        "ggufFileBytes": written.bytes,
        "factorPayloadBytes": total_factor_bytes,
        "maxPayloadBytes": max_payload_bytes,
        "effectiveAllocationBudgetBytes": allocation_budget,
        "parentFactorPayloadBytes": selected_dtype_parent_bytes,
        "preserveUnmeasured": config.preserve_unmeasured,
        "requireSmaller": config.require_smaller,
        "maxRank": max_allocated_rank,
        "pairCount": final_pairs.len(),
        "zeroedSiteCount": zeroed_sites,
        "alpha": new_alpha,
        "dtype": out_dtype,
        "totalEstimatedUtility": total_utility,
        "perSiteRanks": per_site_ranks,
        "siteAllocations": allocations_json,
        "trainingPromptSha256s": training_prompt_sha256s,
        "verification": verification,
    });
    match output {
        EditOutput::Publish { path, .. } => {
            receipt["sourceAdapterPath"] = json!(adapter_path);
            receipt["outputPath"] = json!(path);
        }
        EditOutput::Replay { source, .. } => {
            receipt["status"] = json!("exact-edit-replayed");
            receipt["editMethod"] = json!("kl-gap-fisher-knapsack-v1");
            receipt["baseModel"] = json!(request.base_model);
            receipt["baseModelSha256"] = json!(source.base_model_sha256);
            receipt["inputSha256"] = json!(loaded.sha256);
            receipt["inputBytes"] = json!(loaded.bytes);
            receipt["bytes"] = json!(written.bytes);
        }
    }
    Ok(receipt)
}
