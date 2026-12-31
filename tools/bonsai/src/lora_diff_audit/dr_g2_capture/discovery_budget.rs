//! Plan the complete six-request discovery workload from the closed X2 observation.

use std::time::Duration;

#[cfg(any(windows, test))]
use bonsai_cpu_policy::Bonsai25Variant;
use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    CLEANUP_RESERVE_SECONDS, DiscoveryProfile, MAX_TIME_BUDGET_SECONDS, MIN_TIME_BUDGET_SECONDS,
    VisionMemoryStage, VisionWorkload, vision_memory_observation,
};

pub(in crate::lora_diff_audit) const REQUESTS: u32 = 6;
const X2_RECEIPT: &[u8] =
    include_bytes!("../../../../../docs/evidence/zwz2-pq2-x2-context4352.json");
const X2_TILED_RECEIPT: &[u8] =
    include_bytes!("../../../../../docs/evidence/zwz2-pq2-x2-tiled-discovery.json");

pub(super) struct TimingReference {
    pub(super) receipt: Value,
    pub(super) completed: usize,
    pub(super) longest: Duration,
    bytes: &'static [u8],
}

impl TimingReference {
    fn load_receipt(bytes: &'static [u8]) -> crate::Result<Self> {
        let mut record: Value = serde_json::from_slice(bytes)
            .map_err(|error| crate::cli::bounded_json_error(&error))?;
        let receipt = record["discovery"].take();
        let mut completed = 0;
        let mut longest = Duration::ZERO;
        for case in receipt["cases"]
            .as_array()
            .ok_or("Missing X2 timing cases.")?
        {
            for arm in case["attempts"]
                .as_array()
                .ok_or("Missing X2 timing arms.")?
            {
                if arm["answerStatus"] == "complete" {
                    let millis = arm["wallMilliseconds"]
                        .as_u64()
                        .filter(|v| *v > 0)
                        .ok_or("Missing X2 completion time.")?;
                    longest = longest.max(Duration::from_millis(millis));
                    completed += 1;
                }
            }
        }
        if completed == 0 {
            return Err("No completed requests in the X2 timing reference.".into());
        }
        Ok(Self {
            receipt,
            completed,
            longest,
            bytes,
        })
    }

    pub(super) fn receipt_sha256(&self) -> String {
        crate::identity::sha256(self.bytes)
    }

    // Replay both historical snapshots for planning. Live availability is
    // checked again at capture, so only the required footprint belongs here.
    pub(super) fn memory_requirements(
        &self,
        profile: DiscoveryProfile,
        workload: VisionWorkload,
    ) -> crate::Result<(u64, u64)> {
        let config = profile.config("projector".into());
        let required = |stage, field: &str| -> crate::Result<u64> {
            let historical = self.receipt[field]["observedAvailablePhysicalBytes"]
                .as_u64()
                .ok_or("Missing X2 reference memory snapshot.")?;
            Ok(
                vision_memory_observation(&config, workload, historical, stage)?
                    .required_available_physical_bytes,
            )
        };
        Ok((
            required(VisionMemoryStage::Selection, "memoryBeforeIntake")?,
            required(VisionMemoryStage::BeforeSpawn, "memoryAdmission")?,
        ))
    }

    pub(super) fn x2() -> crate::Result<Self> {
        Self::load_receipt(X2_RECEIPT)
    }

    pub(super) fn x2_tiled() -> crate::Result<Self> {
        Self::load_receipt(X2_TILED_RECEIPT)
    }

    pub(super) fn for_profile(profile: DiscoveryProfile) -> crate::Result<Self> {
        match profile {
            DiscoveryProfile::SingleImage => Self::x2(),
            DiscoveryProfile::SingleImageTiled { .. } => Self::x2_tiled(),
            DiscoveryProfile::Legacy8k => Err("Legacy discovery is replay-only.".into()),
        }
    }

    // A new Prism pin cannot match a historical run. Keep the X2 projection
    // for admission only, separate from the exact-match telemetry below.
    #[cfg(any(windows, test))]
    pub(super) fn projected_pace(&self, device: &Value) -> Option<Duration> {
        (device == &self.receipt["deviceModel"]).then_some(self.longest)
    }

    #[cfg(any(windows, test))]
    pub(super) fn matching_pace(
        &self,
        host: &Value,
        power: &Value,
        server_sha: &str,
        projector_sha: &str,
        launch_settings: &Value,
    ) -> Option<Duration> {
        let receipt = &self.receipt;
        (receipt["hostIdentity"] == *host
            && receipt["serverIdentity"]["sha256"] == server_sha
            && receipt["projectorIdentity"]["sha256"] == projector_sha
            && receipt["modelIdentity"]["sha256"] == Bonsai25Variant::Pq2.sha256()
            && receipt["serverLaunchSettings"] == *launch_settings
            && power["ac_online"] == true
            && power["battery_saver"] == false)
            .then_some(self.longest)
    }
}

#[cfg(any(windows, test))]
pub(super) fn admit_estimate(pace: Duration, estimated_work_seconds: u64) -> crate::Result<()> {
    let requests = pace.saturating_mul(REQUESTS).as_millis().div_ceil(1000);
    // Like the planner, require at least one whole second for setup and controls.
    if requests >= u128::from(estimated_work_seconds) {
        return Err(format!(
            "The declared discovery estimate leaves {estimated_work_seconds} seconds after cleanup reserve. Six projected completions need {requests} seconds plus setup and controls."
        ));
    }
    Ok(())
}

// A planning estimate can decline an arm; only completed answers decide the gap.
#[cfg(any(windows, test))]
pub(super) fn admit_remaining(
    pace: Duration,
    requests: u32,
    work_remaining: Duration,
) -> crate::Result<()> {
    let estimate = pace.saturating_mul(requests);
    if estimate >= work_remaining {
        return Err(format!(
            "Estimated {} ms for the {requests} remaining discovery requests with {} ms available before the work cutoff.",
            estimate.as_millis(),
            work_remaining.as_millis(),
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Plan {
    schema_version: u32,
    operation: String,
    setup_and_control_seconds: u64,
    time_budget_seconds: Option<u64>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    measured_pace_milliseconds: Option<u64>,
}

pub(in crate::lora_diff_audit) fn plan(value: Value) -> crate::Result<Value> {
    let plan: Plan =
        serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))?;
    let budget = plan.time_budget_seconds.unwrap_or(300);
    if plan.schema_version != 1
        || plan.operation != "plan-discovery"
        || !(MIN_TIME_BUDGET_SECONDS..=MAX_TIME_BUDGET_SECONDS).contains(&budget)
        || plan.setup_and_control_seconds == 0
    {
        return Err("Expected a schema-1 discovery plan with a positive setupAndControlSeconds estimate and a 30..=900 second allowance.".into());
    }
    let profile = plan.profile.as_deref().unwrap_or("single-image");
    let capture_profile = match profile {
        "single-image" => DiscoveryProfile::SingleImage,
        "single-image-tiled" => DiscoveryProfile::SingleImageTiled {
            prefill_row_workers: SnapdragonFamily::default_native_row_worker_budget(Some(
                SnapdragonFamily::X2EliteExtreme,
            ))
            .1,
        },
        _ => {
            return Err(format!(
                "Unsupported discovery plan profile '{profile}'; expected 'single-image' or 'single-image-tiled'."
            ));
        }
    };
    if plan.measured_pace_milliseconds == Some(0) {
        return Err("measuredPaceMilliseconds must be positive.".into());
    }
    if profile == "single-image" && plan.measured_pace_milliseconds.is_some() {
        return Err(
            "measuredPaceMilliseconds is only valid for the single-image-tiled discovery profile."
                .into(),
        );
    }
    let reference = TimingReference::for_profile(capture_profile)?;
    let (pace, pace_source) = match (profile, plan.measured_pace_milliseconds) {
        ("single-image", None) => (reference.longest, "x2-reference-single-image"),
        ("single-image-tiled", Some(millis)) => (Duration::from_millis(millis), "measured-tiled"),
        ("single-image-tiled", None) => (reference.longest, "x2-reference-single-image-tiled"),
        _ => return Err("Invalid discovery plan profile configuration.".into()),
    };
    let reserve = CLEANUP_RESERVE_SECONDS.min(budget / 3);
    let requests = pace
        .checked_mul(REQUESTS)
        .ok_or("Discovery estimate overflow.")?;
    let estimate = |duration: Duration| {
        let seconds = duration.as_millis().div_ceil(1000)
            + u128::from(plan.setup_and_control_seconds)
            + u128::from(reserve);
        u64::try_from(seconds).map_err(|_| "Discovery estimate overflow.")
    };
    let total = estimate(requests)?;
    // DiscoveryPair gives each helper half the declared estimate. Each must
    // independently clear the live X2 projection and reserve before intake.
    // A faster planning pace cannot lower that admission floor.
    let per_arm = estimate(requests.max(reference.longest.saturating_mul(REQUESTS)))?;
    let pair = per_arm
        .checked_mul(2)
        .ok_or("Discovery pair estimate overflow.")?;
    let receipt = &reference.receipt;
    let (before_intake, before_spawn) =
        reference.memory_requirements(capture_profile, VisionWorkload::Comparison(None))?;
    Ok(json!({
        "schemaVersion": 1, "operation": "plan-discovery",
        "profile": profile,
        "paceSource": pace_source,
        "measuredPaceMilliseconds": plan.measured_pace_milliseconds,
        "receiptSha256": reference.receipt_sha256(),
        "processor": receipt["hostIdentity"]["processor_name"],
        "serverSha256": receipt["serverIdentity"]["sha256"],
        "modelSha256": receipt["modelIdentity"]["sha256"],
        "projectorSha256": receipt["projectorIdentity"]["sha256"],
        "serverLaunchSettings": receipt["serverLaunchSettings"],
        "requiredAvailablePhysicalBytesBeforeIntake": before_intake,
        "requiredAvailablePhysicalBytesBeforeSpawn": before_spawn,
        "referencePowerBefore": receipt["ownerPowerBefore"], "referencePowerAfter": receipt["ownerPowerAfter"],
        "observedCompletions": reference.completed,
        "longestObservedCompletionMilliseconds": reference.longest.as_millis(),
        "fixedRequests": REQUESTS, "estimatedCompletionMilliseconds": requests.as_millis(),
        "setupAndControlSeconds": plan.setup_and_control_seconds, "cleanupReserveSeconds": reserve,
        "estimatedTotalSeconds": total, "timeBudgetSeconds": budget, "estimateFits": total <= budget,
        "x2DiscoveryPair": {
            "fixedRequests": 2 * REQUESTS,
            "estimatedSecondsPerArm": per_arm,
            "estimatedTotalSeconds": pair,
            "timeBudgetSeconds": budget,
            "estimateFits": pair <= budget,
        },
        "scope": "Planning projection for six completions using the selected pace. Supply conservative time for setup, intake, reset, token-count calls and possible longer replies. Cleanup and retention are reserved separately."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zwz2_discovery_plans_six_completions_and_one_cleanup_reserve() -> crate::Result<()> {
        let request = |budget| {
            json!({
                "schemaVersion": 1, "operation": "plan-discovery",
                "setupAndControlSeconds": 55, "timeBudgetSeconds": budget,
            })
        };
        let short = crate::lora_diff_audit::zwz2_screen(request(720))?;
        assert_eq!(
            short["receiptSha256"],
            "f6d3d35adb9fbfd826f40ef1f57ebbc993ddcb269ebc9b63dc495b29b2274026"
        );
        assert_eq!(short["observedCompletions"], 5);
        assert_eq!(short["longestObservedCompletionMilliseconds"], 116870);
        assert_eq!(short["estimatedCompletionMilliseconds"], 701220);
        assert_eq!(short["estimatedTotalSeconds"], 787);
        assert_eq!(
            short["requiredAvailablePhysicalBytesBeforeIntake"],
            17_616_429_056_u64
        );
        assert_eq!(
            short["requiredAvailablePhysicalBytesBeforeSpawn"],
            17_347_993_600_u64
        );
        assert_eq!(short["estimateFits"], false);
        assert_eq!(plan(request(787))?["estimateFits"], true);
        assert!(plan(request(901)).is_err());
        Ok(())
    }

    #[test]
    fn zwz2_discovery_projects_the_selected_x2_profile_across_release_pins() -> crate::Result<()> {
        let x2 = json!(SnapdragonFamily::X2EliteExtreme.device_model());
        let x1 = json!(SnapdragonFamily::XElite.device_model());
        for (profile, millis) in [
            (DiscoveryProfile::SingleImage, 116_870),
            (
                DiscoveryProfile::SingleImageTiled {
                    prefill_row_workers: 16,
                },
                109_096,
            ),
        ] {
            let reference = TimingReference::for_profile(profile)?;
            let pace = reference
                .projected_pace(&x2)
                .ok_or("Missing X2 projection.")?;
            assert_eq!(pace, Duration::from_millis(millis));
            assert_eq!(reference.projected_pace(&x1), None);
            let receipt = &reference.receipt;
            assert_eq!(
                reference.matching_pace(
                    &receipt["hostIdentity"],
                    &receipt["ownerPowerBefore"],
                    "different-server",
                    receipt["projectorIdentity"]["sha256"]
                        .as_str()
                        .ok_or("Missing projector digest.")?,
                    &receipt["serverLaunchSettings"],
                ),
                None
            );
            let workload = pace * REQUESTS;
            assert!(admit_remaining(pace, REQUESTS, workload).is_err());
            assert!(admit_remaining(pace, REQUESTS, workload + Duration::from_millis(1)).is_ok());
        }
        assert!(TimingReference::for_profile(DiscoveryProfile::Legacy8k).is_err());
        Ok(())
    }

    #[test]
    fn zwz2_discovery_requires_room_for_six_requests_in_each_arm_estimate() -> crate::Result<()> {
        let pace = TimingReference::x2_tiled()?.longest;
        assert!(admit_estimate(pace, 330 - CLEANUP_RESERVE_SECONDS).is_err());
        assert!(admit_estimate(pace, 685 - CLEANUP_RESERVE_SECONDS).is_err());
        assert!(admit_estimate(pace, 686 - CLEANUP_RESERVE_SECONDS).is_ok());
        Ok(())
    }

    #[test]
    fn zwz2_discovery_limits_reference_pace_to_the_observed_profile() -> crate::Result<()> {
        let reference = TimingReference::x2()?;
        let receipt = &reference.receipt;
        let host = &receipt["hostIdentity"];
        let power = &receipt["ownerPowerBefore"];
        let server = receipt["serverIdentity"]["sha256"]
            .as_str()
            .ok_or("Missing server digest.")?;
        let projector = receipt["projectorIdentity"]["sha256"]
            .as_str()
            .ok_or("Missing projector digest.")?;
        let settings = &receipt["serverLaunchSettings"];
        let pace = reference
            .matching_pace(host, power, server, projector, settings)
            .ok_or("Missing historical pace for the original inputs.")?;
        assert!(
            reference
                .matching_pace(&Value::Null, power, server, projector, settings)
                .is_none()
        );
        assert!(
            reference
                .matching_pace(host, &Value::Null, server, projector, settings)
                .is_none()
        );
        assert!(
            reference
                .matching_pace(host, power, "changed", projector, settings)
                .is_none()
        );
        assert!(
            reference
                .matching_pace(host, power, server, "changed", settings)
                .is_none()
        );
        assert!(
            reference
                .matching_pace(host, power, server, projector, &Value::Null)
                .is_none()
        );
        assert!(admit_remaining(pace, 6, Duration::from_secs(690)).is_err());
        assert!(admit_remaining(pace, 6, Duration::from_secs(702)).is_ok());
        assert!(admit_remaining(pace, 1, pace).is_err());
        assert!(admit_remaining(pace, 1, pace + Duration::from_millis(1)).is_ok());
        Ok(())
    }

    #[test]
    fn zwz2_discovery_pair_uses_one_budget_and_respects_the_live_x2_projection() -> crate::Result<()>
    {
        for (pace, arm) in [(None, 785_u64), (Some(25_000), 785), (Some(120_000), 850)] {
            let result = plan(json!({
                "schemaVersion": 1, "operation": "plan-discovery",
                "profile": "single-image-tiled", "setupAndControlSeconds": 100,
                "timeBudgetSeconds": 900, "measuredPaceMilliseconds": pace,
            }))?;
            assert_eq!(result["estimateFits"], true);
            let pair = &result["x2DiscoveryPair"];
            assert_eq!(pair["fixedRequests"], 12);
            assert_eq!(pair["estimatedSecondsPerArm"], arm);
            assert_eq!(pair["estimatedTotalSeconds"], 2 * arm);
            assert_eq!(pair["timeBudgetSeconds"], 900);
            assert_eq!(pair["estimateFits"], false);
        }
        Ok(())
    }

    #[test]
    fn zwz2_discovery_plans_single_image_tiled_with_and_without_measured_pace() -> crate::Result<()>
    {
        let unmeasured = plan(json!({
            "schemaVersion": 1,
            "operation": "plan-discovery",
            "setupAndControlSeconds": 55,
            "timeBudgetSeconds": 800,
            "profile": "single-image-tiled",
        }))?;
        assert_eq!(unmeasured["profile"], "single-image-tiled");
        assert_eq!(unmeasured["paceSource"], "x2-reference-single-image-tiled");
        assert_eq!(
            unmeasured["receiptSha256"],
            "bd2c395548610d2499dece964c9d0b111d6d854cb888210e65b231f9acb84de4"
        );
        assert_eq!(unmeasured["observedCompletions"], 6);
        assert_eq!(unmeasured["longestObservedCompletionMilliseconds"], 109_096);
        assert_eq!(unmeasured["measuredPaceMilliseconds"], Value::Null);
        assert_eq!(unmeasured["estimatedCompletionMilliseconds"], 654_576);
        assert_eq!(unmeasured["estimatedTotalSeconds"], 740);
        assert_eq!(
            unmeasured["requiredAvailablePhysicalBytesBeforeIntake"],
            17_661_714_432_u64
        );
        assert_eq!(
            unmeasured["requiredAvailablePhysicalBytesBeforeSpawn"],
            17_393_278_976_u64
        );
        assert_eq!(unmeasured["estimateFits"], true);

        let measured = plan(json!({
            "schemaVersion": 1,
            "operation": "plan-discovery",
            "setupAndControlSeconds": 55,
            "timeBudgetSeconds": 300,
            "profile": "single-image-tiled",
            "measuredPaceMilliseconds": 25_000,
        }))?;
        assert_eq!(measured["profile"], "single-image-tiled");
        assert_eq!(measured["paceSource"], "measured-tiled");
        assert_eq!(measured["measuredPaceMilliseconds"], 25_000);
        assert_eq!(measured["estimatedCompletionMilliseconds"], 150_000);
        assert_eq!(measured["estimatedTotalSeconds"], 235);
        assert_eq!(measured["estimateFits"], true);

        assert!(
            plan(json!({
                "schemaVersion": 1,
                "operation": "plan-discovery",
                "setupAndControlSeconds": 55,
                "profile": "legacy-8k",
            }))
            .is_err()
        );
        assert!(
            plan(json!({
                "schemaVersion": 1,
                "operation": "plan-discovery",
                "setupAndControlSeconds": 55,
                "profile": "single-image-tiled",
                "measuredPaceMilliseconds": 0,
            }))
            .is_err()
        );
        assert!(
            plan(json!({
                "schemaVersion": 1,
                "operation": "plan-discovery",
                "setupAndControlSeconds": 55,
                "profile": "single-image",
                "measuredPaceMilliseconds": 25_000,
            }))
            .is_err()
        );
        Ok(())
    }
}
