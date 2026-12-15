//! Reviewed CI policy parsing and expectation derivation from `.github/ci/impact.json`
//! and `config/rust-packages.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use super::{Inventory, Result, read_committed_blob};

const MAX_POLICY_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_IMPACT_JSON: &str = include_str!("../../../../.github/ci/impact.json");
const DEFAULT_RUST_PACKAGES_JSON: &str = include_str!("../../../../config/rust-packages.json");

#[derive(Clone, Debug, Default, Deserialize)]
struct PolicyGroup {
    #[serde(default)]
    packages: BTreeSet<String>,
    #[serde(default)]
    exclude_packages: BTreeSet<String>,
    #[serde(default)]
    groups: BTreeSet<String>,
}

#[derive(Debug, Deserialize)]
struct ImpactPolicy {
    #[serde(default)]
    groups: BTreeMap<String, PolicyGroup>,
    #[serde(default)]
    matrices: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default)]
    workflows: BTreeMap<String, BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct LegacyRustPackage {
    name: String,
    #[serde(default)]
    native_features: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged, rename_all_fields = "PascalCase", deny_unknown_fields)]
enum RustPackagesPolicy {
    Workspace {
        native_features: BTreeMap<String, Vec<String>>,
    },
    Legacy {
        packages: Vec<LegacyRustPackage>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct ReviewedPolicy {
    groups: BTreeMap<String, PolicyGroup>,
    broker_lanes: BTreeMap<String, String>,
    speech_lanes: BTreeMap<String, String>,
    foundation_workflow: BTreeMap<String, Value>,
    native_features: BTreeMap<String, Vec<String>>,
}

impl ReviewedPolicy {
    pub(super) fn embedded_default() -> Self {
        match Self::from_blobs(
            DEFAULT_IMPACT_JSON.as_bytes(),
            DEFAULT_RUST_PACKAGES_JSON.as_bytes(),
        ) {
            Ok(policy) => policy,
            Err(_) => Self {
                groups: BTreeMap::new(),
                broker_lanes: BTreeMap::new(),
                speech_lanes: BTreeMap::new(),
                foundation_workflow: BTreeMap::new(),
                native_features: BTreeMap::new(),
            },
        }
    }

    pub(super) fn from_committed_or_default(root: &Path, revision: &str) -> Result<Self> {
        let impact = read_committed_blob(root, revision, ".github/ci/impact.json")?;
        let rust_packages = read_committed_blob(root, revision, "config/rust-packages.json")?;
        match (impact, rust_packages) {
            (Some(impact_bytes), Some(rust_bytes)) => Self::from_blobs(&impact_bytes, &rust_bytes),
            (None, None) => Ok(Self::embedded_default()),
            (Some(_), None) => Err("Missing committed config/rust-packages.json.".into()),
            (None, Some(_)) => Err("Missing committed .github/ci/impact.json.".into()),
        }
    }

    pub(super) fn from_blobs(impact_bytes: &[u8], rust_packages_bytes: &[u8]) -> Result<Self> {
        if impact_bytes.is_empty() || impact_bytes.len() > MAX_POLICY_BYTES {
            return Err("Committed .github/ci/impact.json is empty or oversized.".into());
        }
        if rust_packages_bytes.is_empty() || rust_packages_bytes.len() > MAX_POLICY_BYTES {
            return Err("Committed config/rust-packages.json is empty or oversized.".into());
        }
        let impact: ImpactPolicy = serde_json::from_slice(impact_bytes)
            .map_err(|error| format!("Invalid .github/ci/impact.json: {error}"))?;
        let foundation_workflow = impact
            .workflows
            .get("foundation")
            .cloned()
            .ok_or("impact.json missing workflows.foundation.")?;
        let broker_lanes = impact
            .matrices
            .get("broker_lanes")
            .cloned()
            .unwrap_or_default();
        let speech_lanes = impact
            .matrices
            .get("speech_lanes")
            .cloned()
            .unwrap_or_default();

        for group_name in broker_lanes
            .values()
            .map(String::as_str)
            .chain(speech_lanes.values().map(String::as_str))
            .chain(foundation_workflow.values().filter_map(Value::as_str))
        {
            if !impact.groups.contains_key(group_name) {
                return Err(format!(
                    "impact.json references unknown policy group '{group_name}'."
                ));
            }
        }

        let rust_policy: RustPackagesPolicy = serde_json::from_slice(rust_packages_bytes)
            .map_err(|error| format!("Invalid config/rust-packages.json: {error}"))?;
        let native_features = match rust_policy {
            RustPackagesPolicy::Workspace { native_features } => native_features,
            RustPackagesPolicy::Legacy { packages } => packages
                .into_iter()
                .filter_map(|package| {
                    package
                        .native_features
                        .map(|features| (package.name, features))
                })
                .collect(),
        };

        Ok(Self {
            groups: impact.groups,
            broker_lanes,
            speech_lanes,
            foundation_workflow,
            native_features,
        })
    }

    fn group_owns_package_inner<'a>(
        &'a self,
        group_name: &'a str,
        package: &str,
        visited: &mut BTreeSet<&'a str>,
    ) -> bool {
        if !visited.insert(group_name) {
            return false;
        }
        let Some(group) = self.groups.get(group_name) else {
            return false;
        };
        if !group.exclude_packages.contains(package)
            && (group.packages.contains("*") || group.packages.contains(package))
        {
            return true;
        }
        group
            .groups
            .iter()
            .any(|child| self.group_owns_package_inner(child, package, visited))
    }

    pub(super) fn group_owns_package(&self, group_name: &str, package: &str) -> bool {
        let mut visited = BTreeSet::new();
        self.group_owns_package_inner(group_name, package, &mut visited)
    }

    pub(super) fn group_has_native_features(&self, group_name: &str) -> bool {
        self.native_features.iter().any(|(package, features)| {
            !features.is_empty() && self.group_owns_package(group_name, package)
        })
    }

    fn speech_workflow_job(&self, group_name: &str) -> Option<&str> {
        self.foundation_workflow.iter().find_map(|(job_id, value)| {
            (value.as_str() == Some(group_name)).then_some(job_id.as_str())
        })
    }

    fn broker_lane_has_build(&self, group_name: &str) -> bool {
        group_name == "ui" || self.group_owns_package(group_name, "bonsai-chat")
    }

    pub(super) fn timing_lanes(&self) -> Vec<String> {
        let mut lanes: BTreeSet<String> = self
            .broker_lanes
            .keys()
            .chain(self.speech_lanes.keys())
            .cloned()
            .collect();
        if self.foundation_workflow.contains_key("tools-package")
            || self.foundation_workflow.contains_key("checked-tools")
        {
            lanes.insert("tools".into());
        }
        lanes.into_iter().collect()
    }

    pub(super) fn is_optional_foundation_job(&self, name: &str) -> bool {
        matches!(
            name,
            "Bonsai 2.5 model acceptance package"
                | "Bonsai 2.5 owner lifecycle"
                | "DaisyRose qualification tools"
                | "Build timings /  / "
        ) || self
            .timing_lanes()
            .iter()
            .any(|lane| name == &format!("Build timings / {lane} / off"))
    }

    pub(super) fn foundation_inventory(&self, push: bool) -> Inventory {
        let mut expected = Inventory::new();
        expected.insert(
            "changes".into(),
            &[
                "Select affected crates and app groups",
                "Share this run's source-bound CI gate executable",
            ],
        );
        if self
            .foundation_workflow
            .get("orchestration")
            .and_then(Value::as_bool)
            == Some(true)
        {
            expected.insert(
                "Foundation orchestration regressions".into(),
                &[
                    "Check CI orchestration fixtures",
                    "Check CI selection and gate regressions",
                ],
            );
        }
        if self.foundation_workflow.contains_key("broker") {
            for (lane, group) in &self.broker_lanes {
                expected.insert(format!("broker / {lane}"), &[]);
                if self.broker_lane_has_build(group) {
                    expected.insert(format!("broker / {lane} / build"), &[]);
                }
            }
        }
        for (lane, group) in &self.speech_lanes {
            if self.speech_workflow_job(group).is_none() {
                continue;
            }
            if self.group_has_native_features(group) {
                expected.insert(format!("speech / {lane} / Foundation"), &[]);
                if push {
                    let steps: &'static [&'static str] = if lane == "asr" {
                        &[
                            "Stage release ASR executable on main push when affected",
                            "Upload release ASR artifact on main push",
                        ]
                    } else {
                        &[]
                    };
                    expected.insert(format!("speech / {lane} / Native"), steps);
                }
            } else {
                expected.insert(format!("speech / {lane}"), &[]);
            }
        }
        if self.foundation_workflow.contains_key("maintenance") {
            expected.insert(
                "maintenance".into(),
                &["Check the affected maintenance crates"],
            );
        }
        if self.foundation_workflow.contains_key("tools-package") {
            expected.insert(
                "tools-package".into(),
                &[
                    "Build the affected maintenance CLI package",
                    "Stage the source-bound maintenance CLI and revision receipt",
                    "Share the source-bound native Windows ARM64 maintenance CLI",
                ],
            );
        }
        if self.foundation_workflow.contains_key("checked-tools") {
            expected.insert(
                "checked-tools".into(),
                &["Check the affected maintenance CLI package"],
            );
        }
        if self.foundation_workflow.contains_key("tools-references") {
            expected.insert(
                "tools-references".into(),
                &[
                    "Use the current run's source-bound maintenance CLI",
                    "Check independent numerical references and static PE closure without models",
                ],
            );
        }
        if self.foundation_workflow.contains_key("foundation-tests") {
            expected.insert(
                "Native integration".into(),
                &[
                    "Use the source-bound maintenance CLI",
                    "Hexagon packed-layout and bounded inventory controls without devices",
                    "Released GGUF command integration",
                    "Retain independent GGUF fixture evidence",
                    "CPU admission diagnostics without model launch",
                ],
            );
        }
        if self.foundation_workflow.contains_key("release-integration") {
            expected.insert(
                "release-integration".into(),
                &[
                    "Use the source-bound maintenance CLI",
                    "Release PowerShell syntax checks",
                    "Verify Qwen reference ARM64 runtime and planned server switches",
                ],
            );
        }
        expected.insert(
            "foundation".into(),
            &[
                "Download the CI executable built by the planner job",
                "Require every selected Foundation test group",
            ],
        );
        expected
    }

    pub(super) fn foundation_expected_artifacts(
        &self,
        run_id: u64,
        push: bool,
        revision: &str,
    ) -> BTreeMap<String, String> {
        let mut names = BTreeMap::from([(
            format!("bonsai-ci-linux-arm64-{revision}"),
            "changes".into(),
        )]);
        if self.foundation_workflow.contains_key("tools-package") {
            names.insert(
                format!("bonsai-tools-windows-arm64-{revision}"),
                "tools-package".into(),
            );
            names.insert(
                format!("broker-checks-tools-tools-package-{run_id}-build"),
                "tools-package".into(),
            );
            if push {
                names.insert("release-build-maintenance".into(), "tools-package".into());
            }
        }
        if self.foundation_workflow.contains_key("checked-tools") {
            names.insert(
                format!("broker-checks-tools-checked-tools-{run_id}"),
                "checked-tools".into(),
            );
        }
        if self.foundation_workflow.contains_key("maintenance") {
            names.insert(
                format!("broker-checks-maintenance-maintenance-{run_id}"),
                "maintenance".into(),
            );
        }
        if self.foundation_workflow.contains_key("foundation-tests") {
            names.insert(
                format!("gguf-integration-{revision}"),
                "Native integration".into(),
            );
        }
        if self.foundation_workflow.contains_key("broker") {
            for (lane, group) in &self.broker_lanes {
                let has_build = self.broker_lane_has_build(group);
                names.insert(
                    format!("broker-checks-{lane}-broker-{run_id}"),
                    format!("broker / {lane}"),
                );
                if has_build {
                    names.insert(
                        format!("broker-checks-{lane}-broker-{run_id}-build"),
                        format!("broker / {lane} / build"),
                    );
                }
                if push {
                    let release_producer = if has_build {
                        format!("broker / {lane} / build")
                    } else {
                        format!("broker / {lane}")
                    };
                    names.insert(format!("release-build-{lane}"), release_producer);
                }
            }
        }
        for (lane, group) in &self.speech_lanes {
            let Some(wf_job) = self.speech_workflow_job(group) else {
                continue;
            };
            if self.group_has_native_features(group) {
                names.insert(
                    format!("broker-checks-{lane}-{wf_job}-{run_id}"),
                    format!("speech / {lane} / Foundation"),
                );
                if push {
                    names.insert(
                        format!("broker-checks-{lane}-{wf_job}-{run_id}-build"),
                        format!("speech / {lane} / Native"),
                    );
                    names.insert(
                        format!("release-build-{lane}"),
                        format!("speech / {lane} / Native"),
                    );
                }
            } else {
                let job_name = format!("speech / {lane}");
                names.insert(
                    format!("broker-checks-{lane}-{wf_job}-{run_id}"),
                    job_name.clone(),
                );
                if push {
                    names.insert(format!("release-build-{lane}"), job_name);
                }
            }
        }
        names
    }

    pub(super) fn foundation_rust_lanes(&self, push: bool) -> Vec<String> {
        let mut lanes = BTreeSet::new();
        if self.foundation_workflow.contains_key("broker") {
            for (lane, group) in &self.broker_lanes {
                lanes.insert(format!("broker / {lane}"));
                if self.broker_lane_has_build(group) {
                    lanes.insert(format!("broker / {lane} / build"));
                }
            }
        }
        for (lane, group) in &self.speech_lanes {
            if self.speech_workflow_job(group).is_none() {
                continue;
            }
            if self.group_has_native_features(group) {
                lanes.insert(format!("speech / {lane} / Foundation"));
                if push {
                    lanes.insert(format!("speech / {lane} / Native"));
                }
            } else {
                lanes.insert(format!("speech / {lane}"));
            }
        }
        for job in ["maintenance", "tools-package", "checked-tools"] {
            if self.foundation_workflow.contains_key(job) {
                lanes.insert(job.into());
            }
        }
        lanes.into_iter().collect()
    }

    pub(super) fn foundation_reference_lanes(&self) -> Vec<String> {
        let mut lanes = BTreeSet::new();
        if self
            .foundation_workflow
            .get("orchestration")
            .and_then(Value::as_bool)
            == Some(true)
        {
            lanes.insert("Foundation orchestration regressions".into());
        }
        if self.foundation_workflow.contains_key("tools-references") {
            lanes.insert("tools-references".into());
        }
        if self.foundation_workflow.contains_key("foundation-tests") {
            lanes.insert("Native integration".into());
        }
        if self.foundation_workflow.contains_key("release-integration") {
            lanes.insert("release-integration".into());
        }
        lanes.into_iter().collect()
    }

    pub(super) fn expects_c1_archives(&self) -> bool {
        [
            "broker",
            "maintenance",
            "tools-package",
            "checked-tools",
            "speech",
            "speech-tts",
        ]
        .iter()
        .any(|key| self.foundation_workflow.contains_key(*key))
    }

    pub(super) fn expects_gguf_integration(&self) -> bool {
        self.foundation_workflow.contains_key("foundation-tests")
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::REVISION;
    use super::*;
    use serde_json::json;

    #[test]
    fn reviewed_policy_derives_lanes_native_features_and_allowed_skips() -> Result<()> {
        let default_policy = ReviewedPolicy::embedded_default();
        assert_eq!(
            default_policy.timing_lanes(),
            ["asr", "core", "tools", "tts", "ui"]
        );
        assert!(default_policy.is_optional_foundation_job("Build timings / asr / off"));
        assert!(!default_policy.is_optional_foundation_job("Build timings / unknown / off"));
        assert_eq!(
            default_policy
                .foundation_expected_artifacts(13, false, REVISION)
                .len(),
            11
        );
        assert_eq!(
            default_policy
                .foundation_expected_artifacts(13, true, REVISION)
                .len(),
            17
        );
        assert!(
            default_policy
                .foundation_rust_lanes(true)
                .contains(&"speech / asr / Native".to_owned())
        );
        assert!(
            !default_policy
                .foundation_rust_lanes(false)
                .contains(&"speech / asr / Native".to_owned())
        );

        // Policy mutation 1: add a broker lane and enable NativeFeatures on bonsai-speech-tts.
        let mut impact: Value =
            serde_json::from_str(DEFAULT_IMPACT_JSON).map_err(|error| error.to_string())?;
        impact["groups"]["bench"] = json!({"packages": ["bonsai-bench"]});
        impact["matrices"]["broker_lanes"]["bench"] = json!("bench");
        let rust_packages = serde_json::to_vec(&json!({
            "NativeFeatures": {
                "bonsai-speech-asr": ["rust-service"],
                "bonsai-speech-tts": ["native-tts"]
            }
        }))
        .map_err(|error| error.to_string())?;
        let extended = ReviewedPolicy::from_blobs(
            &serde_json::to_vec(&impact).map_err(|error| error.to_string())?,
            &rust_packages,
        )?;
        assert!(extended.is_optional_foundation_job("Build timings / bench / off"));
        let push_jobs = extended.foundation_inventory(true);
        assert!(push_jobs.contains_key("broker / bench"));
        assert!(push_jobs.contains_key("speech / tts / Foundation"));
        assert!(push_jobs.contains_key("speech / tts / Native"));
        let push_artifacts = extended.foundation_expected_artifacts(13, true, REVISION);
        assert_eq!(
            push_artifacts
                .get("broker-checks-bench-broker-13")
                .map(String::as_str),
            Some("broker / bench")
        );
        assert_eq!(
            push_artifacts
                .get("release-build-bench")
                .map(String::as_str),
            Some("broker / bench")
        );
        assert_eq!(
            push_artifacts
                .get("broker-checks-tts-speech-tts-13-build")
                .map(String::as_str),
            Some("speech / tts / Native")
        );

        // Policy mutation 2: empty NativeFeatures and omit release-integration.
        let mut minimal_impact = impact;
        minimal_impact["workflows"]["foundation"]
            .as_object_mut()
            .ok_or("Missing foundation map.")?
            .remove("release-integration");
        let minimal = ReviewedPolicy::from_blobs(
            &serde_json::to_vec(&minimal_impact).map_err(|error| error.to_string())?,
            br#"{"NativeFeatures":{}}"#,
        )?;
        let minimal_push = minimal.foundation_inventory(true);
        assert!(minimal_push.contains_key("speech / asr"));
        assert!(!minimal_push.contains_key("speech / asr / Native"));
        assert!(!minimal_push.contains_key("release-integration"));

        // Unknown group reference is rejected.
        let mut bad_impact = minimal_impact;
        bad_impact["matrices"]["broker_lanes"]["broken"] = json!("nonexistent-group");
        assert!(
            ReviewedPolicy::from_blobs(
                &serde_json::to_vec(&bad_impact).map_err(|error| error.to_string())?,
                br#"{"NativeFeatures":{}}"#,
            )
            .is_err()
        );
        Ok(())
    }
}
