//! Hosted workflow, handoff, concurrency and cache-contract verification.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use crate::Result;

const USAGE: &str = "Usage: bonsai-ci workflow-contracts [--root PATH] [--suite all|device-concurrency|hexagon-handoff|foundation-handoff|ci-bootstrap|source-checks]";

pub(in crate::command) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = crate::command::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let mut root: Option<PathBuf> = None;
    let mut suite = String::from("all");
    while let Some(flag) = cursor.next_flag()? {
        match flag {
            "--root" => root = Some(PathBuf::from(cursor.next_os()?)),
            "--suite" => suite = cursor.next_str()?.to_owned(),
            _ => return Err(USAGE.into()),
        }
    }
    let root = crate::command::resolve_root(root)?;
    match suite.as_str() {
        "all" => {
            verify_device_concurrency(&root)?;
            verify_hexagon_handoff(&root)?;
            verify_foundation_handoff(&root, false)?;
            verify_ci_bootstrap_codegen(&root)?;
            verify_source_checks_workflow(&root)?;
            Ok("Verified all workflow, cache, concurrency and handoff contracts.".into())
        }
        "device-concurrency" => {
            verify_device_concurrency(&root)?;
            Ok("Verified device concurrency workflow contracts.".into())
        }
        "hexagon-handoff" => {
            verify_hexagon_handoff(&root)?;
            Ok("Verified Hexagon qualification handoff contracts.".into())
        }
        "foundation-handoff" => {
            verify_foundation_handoff(&root, false)?;
            Ok("Verified Foundation handoff workflow contracts.".into())
        }
        "ci-bootstrap" => {
            verify_ci_bootstrap_codegen(&root)?;
            Ok("Verified CI bootstrap codegen contracts.".into())
        }
        "source-checks" => {
            verify_source_checks_workflow(&root)?;
            Ok("Verified source-checks workflow contracts.".into())
        }
        _ => Err(USAGE.into()),
    }
}

#[derive(Clone, Debug, PartialEq)]
enum YamlScalar {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Null,
}

impl YamlScalar {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(value) => Some(value.as_str()),
            _ => None,
        }
    }

    fn contains(&self, needle: &str) -> bool {
        self.as_str().is_some_and(|text| text.contains(needle))
    }
}

impl<'de> Deserialize<'de> for YamlScalar {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct YamlScalarVisitor;

        impl<'de> serde::de::Visitor<'de> for YamlScalarVisitor {
            type Value = YamlScalar;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a YAML scalar")
            }

            fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Bool(value))
            }

            fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Int(value))
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                i64::try_from(value)
                    .map(YamlScalar::Int)
                    .map_err(|_| E::custom("integer out of i64 range"))
            }

            fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Float(value))
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Str(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Str(value))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Null)
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(YamlScalar::Null)
            }

            fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }
        }

        deserializer.deserialize_any(YamlScalarVisitor)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum StringOrSeq {
    One(String),
    Many(Vec<String>),
}

impl StringOrSeq {
    fn as_slice(&self) -> &[String] {
        match self {
            Self::One(item) => std::slice::from_ref(item),
            Self::Many(items) => items.as_slice(),
        }
    }

    fn as_single(&self) -> Option<&str> {
        match self {
            Self::One(item) => Some(item.as_str()),
            Self::Many(_) => None,
        }
    }

    fn contains(&self, needle: &str) -> bool {
        self.as_slice().iter().any(|item| item.contains(needle))
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct PushTrigger {
    #[serde(default)]
    branches: Option<Vec<String>>,
    #[serde(default)]
    branches_ignore: Option<Vec<String>>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    tags_ignore: Option<Vec<String>>,
    #[serde(default)]
    paths: Option<Vec<String>>,
    #[serde(default)]
    paths_ignore: Option<Vec<String>>,
}

impl PushTrigger {
    fn has_filter_criteria(&self) -> bool {
        self.branches.as_ref().is_some_and(|v| !v.is_empty())
            || self.branches_ignore.as_ref().is_some_and(|v| !v.is_empty())
            || self.tags.as_ref().is_some_and(|v| !v.is_empty())
            || self.tags_ignore.as_ref().is_some_and(|v| !v.is_empty())
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct DispatchInput {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    required: Option<bool>,
    #[serde(default)]
    options: Option<Vec<String>>,
    #[serde(default)]
    default: Option<YamlScalar>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct WorkflowDispatch {
    #[serde(default)]
    inputs: BTreeMap<String, DispatchInput>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Triggers {
    #[serde(default, deserialize_with = "deserialize_present_default")]
    push: Option<PushTrigger>,
    #[serde(default, deserialize_with = "deserialize_present_default")]
    workflow_dispatch: Option<WorkflowDispatch>,
    // Retain every other trigger's name so a release contract cannot silently
    // ignore a restored workflow_run, pull_request, schedule, etc.
    #[serde(flatten)]
    other: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
enum Concurrency {
    Group(String),
    Config {
        group: String,
        #[serde(default, rename = "cancel-in-progress")]
        cancel_in_progress: Option<YamlScalar>,
    },
}

impl Concurrency {
    fn group(&self) -> &str {
        match self {
            Self::Group(group) | Self::Config { group, .. } => group.as_str(),
        }
    }

    fn cancel_in_progress(&self) -> Option<&YamlScalar> {
        match self {
            Self::Group(_) => None,
            Self::Config {
                cancel_in_progress, ..
            } => cancel_in_progress.as_ref(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Strategy {
    #[serde(default, rename = "fail-fast")]
    fail_fast: Option<bool>,
    #[serde(default)]
    matrix: Option<BTreeMap<String, Value>>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Step {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "if")]
    if_cond: Option<YamlScalar>,
    #[serde(default)]
    uses: Option<String>,
    #[serde(default)]
    shell: Option<String>,
    #[serde(default)]
    run: Option<String>,
    #[serde(default, rename = "continue-on-error")]
    continue_on_error: Option<YamlScalar>,
    #[serde(default)]
    env: BTreeMap<String, YamlScalar>,
    #[serde(default)]
    with: BTreeMap<String, YamlScalar>,
}

impl Step {
    fn uses_prefix(&self, prefix: &str) -> bool {
        self.uses
            .as_deref()
            .is_some_and(|uses| uses.starts_with(prefix))
    }

    fn uses_exact(&self, target: &str) -> bool {
        self.uses.as_deref() == Some(target)
    }

    fn with_str(&self, key: &str) -> Option<&str> {
        self.with.get(key).and_then(YamlScalar::as_str)
    }

    fn contains_in_run(&self, needle: &str) -> bool {
        self.run
            .as_deref()
            .is_some_and(|script| script.contains(needle))
    }

    fn contains_in_text_fields(&self, needle: &str) -> bool {
        self.name.as_deref().is_some_and(|s| s.contains(needle))
            || self.if_cond.as_ref().is_some_and(|v| v.contains(needle))
            || self.uses.as_deref().is_some_and(|s| s.contains(needle))
            || self.contains_in_run(needle)
            || self.env.values().any(|v| v.contains(needle))
            || self.with.values().any(|v| v.contains(needle))
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Job {
    #[serde(default, rename = "if")]
    if_cond: Option<YamlScalar>,
    #[serde(default)]
    needs: Option<StringOrSeq>,
    #[serde(default, rename = "runs-on")]
    runs_on: Option<StringOrSeq>,
    #[serde(default)]
    concurrency: Option<Concurrency>,
    #[serde(default, rename = "timeout-minutes")]
    timeout_minutes: Option<YamlScalar>,
    #[serde(default, rename = "continue-on-error")]
    continue_on_error: Option<YamlScalar>,
    #[serde(default)]
    env: BTreeMap<String, YamlScalar>,
    #[serde(default)]
    outputs: BTreeMap<String, String>,
    #[serde(default)]
    strategy: Option<Strategy>,
    #[serde(default)]
    steps: Vec<Step>,
}

impl Job {
    fn dependencies(&self) -> &[String] {
        self.needs.as_ref().map_or(&[], StringOrSeq::as_slice)
    }

    fn has_cache_hit_gate(&self) -> bool {
        self.if_cond
            .as_ref()
            .is_some_and(|cond| cond.contains("cache-hit"))
            || self.steps.iter().any(|step| {
                step.if_cond
                    .as_ref()
                    .is_some_and(|cond| cond.contains("cache-hit"))
            })
    }

    fn has_continue_on_error(&self) -> bool {
        self.continue_on_error.is_some()
            || self
                .steps
                .iter()
                .any(|step| step.continue_on_error.is_some())
    }

    fn any_step_run_contains(&self, needle: &str) -> bool {
        self.steps.iter().any(|step| step.contains_in_run(needle))
    }

    fn any_step_field_contains(&self, needle: &str) -> bool {
        self.if_cond.as_ref().is_some_and(|v| v.contains(needle))
            || self.env.values().any(|v| v.contains(needle))
            || self
                .steps
                .iter()
                .any(|step| step.contains_in_text_fields(needle))
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Workflow {
    #[serde(default, rename = "run-name")]
    run_name: Option<String>,
    #[serde(default)]
    on: Option<Triggers>,
    #[serde(default)]
    env: BTreeMap<String, YamlScalar>,
    #[serde(default)]
    concurrency: Option<Concurrency>,
    #[serde(default)]
    jobs: BTreeMap<String, Job>,
}

impl Workflow {
    fn dispatch_input(&self, name: &str) -> Option<&DispatchInput> {
        self.on
            .as_ref()
            .and_then(|on| on.workflow_dispatch.as_ref())
            .and_then(|dispatch| dispatch.inputs.get(name))
    }

    fn push_trigger(&self) -> Option<&PushTrigger> {
        self.on.as_ref().and_then(|on| on.push.as_ref())
    }
}

#[derive(Clone, Debug, Deserialize)]
struct CompositeRuns {
    #[serde(default)]
    steps: Vec<Step>,
}

#[derive(Clone, Debug, Deserialize)]
struct CompositeAction {
    #[serde(default)]
    inputs: BTreeMap<String, DispatchInput>,
    #[serde(default)]
    outputs: BTreeMap<String, CompositeOutput>,
    runs: CompositeRuns,
}

#[derive(Clone, Debug, Deserialize)]
struct CompositeOutput {
    value: String,
}

fn deserialize_present_default<'de, D, T>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + Default,
{
    Option::<T>::deserialize(deserializer).map(|opt| Some(opt.unwrap_or_default()))
}

pub(super) fn parse_yaml<T: serde::de::DeserializeOwned>(raw: &str, context: &str) -> Result<T> {
    let mut options = serde_saphyr::Options::default();
    options.strict_booleans = true;
    options.duplicate_keys = serde_saphyr::DuplicateKeyPolicy::Error;
    serde_saphyr::from_str_with_options(raw, options)
        .map_err(|error| format!("Invalid YAML in {context}: {error}"))
}

fn read_normalized(root: &Path, relative: &str) -> Result<String> {
    let path = root.join(relative);
    let raw = fs::read_to_string(&path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    Ok(raw.replace("\r\n", "\n"))
}

fn read_yaml<T: serde::de::DeserializeOwned>(root: &Path, relative: &str) -> Result<T> {
    let normalized = read_normalized(root, relative)?;
    parse_yaml(&normalized, relative)
}

fn require(condition: bool, message: impl Into<String>) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

fn require_contains(haystack: &str, needle: &str, context: &str) -> Result<()> {
    require(
        haystack.contains(needle),
        format!("{context}: missing expected fragment `{needle}`."),
    )
}

fn is_acyclic(jobs: &BTreeMap<String, Job>) -> bool {
    let mut pending: BTreeMap<&str, &[String]> = jobs
        .iter()
        .map(|(name, job)| (name.as_str(), job.dependencies()))
        .collect();
    let mut done = BTreeSet::new();
    while !pending.is_empty() {
        let ready: Vec<&str> = pending
            .iter()
            .filter(|(_, deps)| deps.iter().all(|dep| done.contains(dep.as_str())))
            .map(|(name, _)| *name)
            .collect();
        if ready.is_empty() {
            return false;
        }
        for name in ready {
            pending.remove(name);
            done.insert(name);
        }
    }
    true
}

fn check_sandbox_workflow(sandbox: &Workflow) -> Result<()> {
    let concurrency = sandbox
        .concurrency
        .as_ref()
        .ok_or("sandbox-qualification missing workflow concurrency.")?;
    require(
        concurrency.group()
            == "${{ inputs.target == 'snapdragon' && 'swift-lora-snapdragon' || 'sandbox-qualification-hosted-arm64' }}",
        "Expected conditional sandbox device group and hosted fallback.",
    )?;
    require(
        concurrency.cancel_in_progress() == Some(&YamlScalar::Bool(false)),
        "Device captures must not be cancelled by another dispatch.",
    )?;
    let target = sandbox
        .dispatch_input("target")
        .ok_or("sandbox-qualification missing target input block.")?;
    require(
        target.default.as_ref() == Some(&YamlScalar::Str("hosted-arm64".into())),
        "sandbox-qualification must default to hosted-arm64.",
    )?;
    let prepare = sandbox
        .jobs
        .get("prepare")
        .ok_or("sandbox-qualification missing prepare job.")?;
    require(
        prepare.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
        "Hosted preparation must run on windows-11-arm",
    )?;
    require(
        prepare
            .runs_on
            .as_ref()
            .is_none_or(|runs_on| !runs_on.contains("self-hosted"))
            && !prepare.any_step_field_contains("self-hosted"),
        "Hosted preparation must not reserve self-hosted runners.",
    )?;
    let qualify = sandbox
        .jobs
        .get("qualify")
        .ok_or("sandbox-qualification missing qualify job.")?;
    require(
        qualify.dependencies().iter().any(|dep| dep == "prepare"),
        "qualify job must consume prepare.",
    )?;
    require(
        qualify.runs_on.as_ref().and_then(StringOrSeq::as_single)
            == Some(
                "${{ fromJSON(inputs.target == 'snapdragon' && '[\"self-hosted\",\"Windows\",\"ARM64\",\"swift-bonsai-snapdragon\"]' || '\"windows-11-arm\"') }}",
            ),
        "qualify must only use self-hosted runner when target is snapdragon.",
    )
}

fn check_tts_workflow(tts: &Workflow) -> Result<()> {
    let concurrency = tts
        .concurrency
        .as_ref()
        .ok_or("tts-evaluation missing workflow concurrency.")?;
    require(
        !concurrency.group().contains("swift-lora-snapdragon")
            && !tts
                .env
                .values()
                .any(|value| value.contains("swift-lora-snapdragon")),
        "A rejected TTS option cannot reserve the physical device.",
    )?;
    require(
        concurrency.group() == "tts-evaluation-hosted-arm64",
        "tts header: missing expected concurrency group `tts-evaluation-hosted-arm64`.",
    )?;
    let evaluate = tts
        .jobs
        .get("evaluate")
        .ok_or("tts-evaluation missing evaluate job.")?;
    require(
        evaluate.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
        "tts evaluate: expected runs-on `windows-11-arm`.",
    )?;
    let reject_idx = evaluate
        .steps
        .iter()
        .position(|step| {
            step.name.as_deref() == Some("Reject the unbounded owner-device matrix before setup")
        })
        .ok_or("tts evaluate missing matrix rejection step.")?;
    let checkout_idx = evaluate
        .steps
        .iter()
        .position(|step| step.uses_prefix("actions/checkout@"))
        .ok_or("tts evaluate missing checkout step.")?;
    require(
        reject_idx < checkout_idx,
        "TTS matrix rejection must run before checkout.",
    )?;
    require_contains(
        evaluate.steps[reject_idx]
            .run
            .as_deref()
            .unwrap_or_default(),
        "$env:EVALUATION_TARGET -cne 'hosted-arm64'",
        "tts evaluate target check",
    )
}

/// Verify concurrency groups and target defaults in device qualification workflows.
pub(in crate::command) fn verify_device_concurrency(root: &Path) -> Result<()> {
    let sandbox: Workflow = read_yaml(root, ".github/workflows/sandbox-qualification.yml")?;
    let tts: Workflow = read_yaml(root, ".github/workflows/tts-evaluation.yml")?;
    check_sandbox_workflow(&sandbox)?;
    check_tts_workflow(&tts)
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

fn assert_job_deps(jobs: &BTreeMap<String, Job>, name: &str, expected: &[&str]) -> Result<()> {
    let job = jobs
        .get(name)
        .ok_or_else(|| format!("workflow missing job `{name}`."))?;
    let actual: BTreeSet<&str> = job.dependencies().iter().map(String::as_str).collect();
    let expected: BTreeSet<&str> = expected.iter().copied().collect();
    require(
        actual == expected,
        format!("job `{name}` dependencies mismatch: {actual:?} != {expected:?}"),
    )
}

/// Verify job dependencies, caches, artifacts and owner budget controls in `hexagon-qualification.yml`.
pub(in crate::command) fn verify_hexagon_handoff(root: &Path) -> Result<()> {
    let workflow: Workflow = read_yaml(root, ".github/workflows/hexagon-qualification.yml")?;
    check_hexagon_workflow(&workflow)
}

fn check_hexagon_workflow(workflow: &Workflow) -> Result<()> {
    let jobs = &workflow.jobs;

    // 1. Independent controls and intake prerequisites
    for name in ["checked-policy", "ranking-controls", "public-native-abi"] {
        assert_job_deps(jobs, name, &[])?;
    }
    assert_job_deps(jobs, "layout-controls", &["checked-policy"])?;
    let layout = jobs
        .get("layout-controls")
        .ok_or("missing layout-controls")?;
    require(
        layout
            .steps
            .iter()
            .any(|step| step.uses_exact("$/.github/actions/use-bonsai-tools")),
        "layout-controls missing use-bonsai-tools step.",
    )?;
    assert_job_deps(
        jobs,
        "controls",
        &["checked-policy", "layout-controls", "ranking-controls"],
    )?;
    assert_job_deps(jobs, "artifact-binder", &["checked-policy"])?;
    require(is_acyclic(jobs), "hexagon workflow contains a cycle.")?;
    for name in ["session-probe", "inventory", "dispatch"] {
        assert_job_deps(jobs, name, &["controls"])?;
    }

    // 2. Policy checked before publication
    let producer = jobs.get("checked-policy").ok_or("missing checked-policy")?;
    let bonsai_tools_count: usize = jobs
        .values()
        .flat_map(|job| &job.steps)
        .filter(|step| step.uses_exact("$/.github/actions/bonsai-tools"))
        .count();
    require(
        bonsai_tools_count == 1,
        "Expected exactly one bonsai-tools action invocation in hexagon-qualification.",
    )?;
    let test_fragment = "--config (Join-Path $env:GITHUB_WORKSPACE '.cargo/config.toml') --package bonsai-tools --all-features --target-dir $env:BONSAI_TOOLS_TARGET --lib hexagon_";
    let test_idx = producer
        .steps
        .iter()
        .position(|step| step.contains_in_run(test_fragment))
        .ok_or("checked-policy missing test step")?;
    let stage_idx = producer
        .steps
        .iter()
        .position(|step| {
            step.name.as_deref() == Some("Stage the current source-bound policy executable")
        })
        .ok_or("checked-policy missing stage step")?;
    require(
        !producer.has_cache_hit_gate(),
        "checked-policy must not skip checks on cache-hit.",
    )?;
    require(
        test_idx < stage_idx,
        "checked-policy tests must precede staging.",
    )?;
    let stage_run = producer.steps[stage_idx].run.as_deref().unwrap_or_default();
    for fragment in [
        "tools/ci/maintenance_tools_package.ps1",
        "Write-MaintenanceToolsPackage",
        "SchemaVersion = 3",
        "Revision = $env:GITHUB_SHA",
    ] {
        require_contains(stage_run, fragment, "checked-policy staging")?;
    }
    require(
        producer.steps.iter().any(|step| {
            step.uses_prefix("actions/upload-artifact@")
                && step.with_str("name") == Some("bonsai-tools-windows-arm64-${{ github.sha }}")
        }),
        "checked-policy missing bonsai-tools artifact upload.",
    )?;
    for name in [
        "controls",
        "artifact-binder",
        "session-probe",
        "inventory",
        "dispatch",
    ] {
        let job = jobs.get(name).ok_or("missing consumer job")?;
        require(
            job.steps
                .iter()
                .any(|step| step.uses_exact("$/.github/actions/use-bonsai-tools")),
            format!("{name} missing use-bonsai-tools step."),
        )?;
    }

    // 3. Layout, ranking and SDK reader controls
    for fragment in [
        "'regression'",
        "'pq2-bridge'",
        "'operation-ledgers'",
        "tools/hexagon/verify_packed_fixture.ps1",
        "$PSNativeCommandUseErrorActionPreference = $true",
        "tools/hexagon/sdk-reader/Cargo.toml",
        "$config = Join-Path $env:GITHUB_WORKSPACE '.cargo/config.toml'",
        "Bonsai-Sdk-Reader-Checks",
        "cargo +nightly-2026-12-12-aarch64-pc-windows-msvc fmt --manifest-path $manifest -- --check",
        "cargo +nightly-2026-12-12-aarch64-pc-windows-msvc clippy --locked --release --manifest-path $manifest --config $config --target-dir $target --all-targets -- -D warnings",
        "cargo +nightly-2026-12-12-aarch64-pc-windows-msvc test --locked --release --manifest-path $manifest --config $config --target-dir $target",
    ] {
        require(
            layout.any_step_run_contains(fragment),
            format!("layout-controls: missing expected fragment `{fragment}` in step.run."),
        )?;
    }
    require(
        layout.steps.iter().any(|step| {
            step.if_cond.as_ref().is_some_and(|cond| {
                cond.contains("inputs.reference_initialization && !inputs.run_session_probe")
            })
        }),
        "layout-controls missing single-owner-operation guard condition.",
    )?;
    require(
        layout.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
        "layout-controls must run on windows-11-arm.",
    )?;
    require(
        layout
            .steps
            .iter()
            .any(|step| step.uses_exact("$/.github/actions/rust-toolchain")),
        "layout-controls missing rust-toolchain step.",
    )?;
    require(
        layout
            .runs_on
            .as_ref()
            .is_none_or(|runs_on| !runs_on.contains("self-hosted"))
            && !layout.any_step_field_contains("self-hosted"),
        "layout-controls must not run on self-hosted.",
    )?;
    let push_paths = workflow
        .push_trigger()
        .and_then(|push| push.paths.as_ref())
        .ok_or("hexagon-qualification missing push.paths.")?;
    for path in [
        "docs/evidence/hexagon-swift-operation-ledger.json",
        "docs/evidence/hexagon-k-tiling-and-reduction-audit.json",
    ] {
        require(
            push_paths.iter().any(|entry| entry == path),
            format!("hexagon path triggers missing `{path}`."),
        )?;
    }
    let ranking = jobs
        .get("ranking-controls")
        .ok_or("missing ranking-controls")?;
    for fragment in [
        "$config = Join-Path $env:GITHUB_WORKSPACE '.cargo/config.toml'",
        "--manifest-path $manifest --config $config --target-dir $target --locked --release -p bonsai-cpu-policy hardware::ranking::tests",
        "--manifest-path $manifest --config $config --target-dir $target --locked --release -p bonsai-cpu-policy --all-targets -- -D warnings",
        "-- --check",
    ] {
        require(
            ranking.any_step_run_contains(fragment),
            format!("ranking-controls: missing expected fragment `{fragment}` in step.run."),
        )?;
    }
    require(
        !ranking.has_cache_hit_gate(),
        "ranking-controls must not skip checks on cache-hit.",
    )?;

    // 4. Caches exclude fresh bundles and evidence
    require(
        workflow.env.get("CARGO_UNSTABLE_CHECKSUM_FRESHNESS")
            == Some(&YamlScalar::Str("true".into()))
            && workflow.env.get("CARGO_BUILD_FINGERPRINT")
                == Some(&YamlScalar::Str("content".into())),
        "hexagon env missing cargo checksum freshness settings.",
    )?;
    for name in [
        "checked-policy",
        "ranking-controls",
        "controls",
        "artifact-binder",
        "public-native-abi",
    ] {
        let job = jobs.get(name).ok_or("missing cached job")?;
        let caches: Vec<&Step> = job
            .steps
            .iter()
            .filter(|step| step.uses_prefix("actions/cache@"))
            .collect();
        require(
            caches.len() == 1,
            format!("Expected 1 cache step in `{name}`, found {}.", caches.len()),
        )?;
        let paths = caches[0]
            .with_str("path")
            .ok_or_else(|| format!("Cache step in `{name}` missing `with.path`."))?;
        for forbidden in ["bundle", "prepared", "evidence", "receipt", "checkedtools"] {
            require(
                !contains_ignore_ascii_case(paths, forbidden),
                format!("Cache paths in `{name}` must exclude `{forbidden}`."),
            )?;
        }
        require(
            !paths.contains("GITHUB_WORKSPACE"),
            format!("Cache paths in `{name}` must not live under GITHUB_WORKSPACE."),
        )?;
        if name == "checked-policy" {
            require_contains(
                paths,
                "${{ env.BONSAI_TOOLS_TARGET }}",
                "checked-policy cache path",
            )?;
        }
    }
    for fragment in ["BONSAI_TOOLS_SOURCE_ID", "BONSAI_TOOLS_CACHE_HOST"] {
        require(
            producer.any_step_field_contains(fragment),
            format!("checked-policy missing `{fragment}`."),
        )?;
    }
    let controls = jobs.get("controls").ok_or("missing controls")?;
    let controls_cache = controls
        .steps
        .iter()
        .find(|step| step.uses_prefix("actions/cache@"))
        .ok_or("controls missing cache step")?;
    let controls_restore_keys = controls_cache.with_str("restore-keys").unwrap_or_default();
    for fragment in [
        "needs.checked-policy.outputs.target-cache-key",
        "needs.checked-policy.outputs.image-identity == steps.rust.outputs.image-identity",
        "needs.checked-policy.outputs.compiler-identity == steps.rust.outputs.compiler-identity",
    ] {
        require_contains(controls_restore_keys, fragment, "controls cache binding")?;
    }
    for name in [
        "ranking-controls",
        "controls",
        "artifact-binder",
        "public-native-abi",
    ] {
        let job = jobs.get(name).ok_or("missing identity consumer job")?;
        for fragment in [
            "steps.rust.outputs.image-identity",
            "steps.rust.outputs.compiler-identity",
        ] {
            require(
                job.any_step_field_contains(fragment),
                format!("{name} missing `{fragment}`."),
            )?;
        }
    }

    // 5. Native builds and artifacts stay fresh
    for fragment in [
        "operation = 'build-dispatch'",
        "BONSAI_TOOLS_TARGET=$(Join-Path $env:RUNNER_TEMP 'Bonsai-PackagedTools')",
    ] {
        require(
            controls.any_step_run_contains(fragment),
            format!("controls build: missing `{fragment}`."),
        )?;
    }
    let binder = jobs
        .get("artifact-binder")
        .ok_or("missing artifact-binder")?;
    for fragment in [
        "operation = 'build-packed-artifact'",
        "buildTargetDirectory = (Join-Path $env:RUNNER_TEMP 'Bonsai-Hexagon-Artifact-Target')",
        "outputDirectory = (Join-Path $env:RUNNER_TEMP 'Bonsai-Hexagon-Artifact')",
    ] {
        require(
            binder.any_step_run_contains(fragment),
            format!("artifact-binder: missing `{fragment}`."),
        )?;
    }
    let uploaded_names: BTreeSet<&str> = jobs
        .values()
        .flat_map(|job| &job.steps)
        .filter(|step| step.uses_prefix("actions/upload-artifact@"))
        .filter_map(|step| step.with_str("name"))
        .collect();
    for artifact in [
        "hexagon-dispatch-fixture",
        "hexagon-hosted-controls",
        "hexagon-native-probe",
        "hexagon-projection-probe",
        "hexagon-packed-artifact",
        "hexagon-packed-artifact-controls",
        "hexagon-windows-abi",
    ] {
        let expected = format!("{artifact}-${{{{ github.run_id }}}}-${{{{ github.run_attempt }}}}");
        require(
            uploaded_names.contains(expected.as_str()),
            format!("hexagon artifact name missing `{expected}`."),
        )?;
    }
    for name in ["controls", "artifact-binder"] {
        let job = jobs.get(name).ok_or("missing artifact upload job")?;
        require(
            job.steps
                .iter()
                .any(|step| step.if_cond == Some(YamlScalar::Str("always()".into()))),
            format!("{name} missing unconditional `if: always()` upload step."),
        )?;
        require(
            !job.has_cache_hit_gate(),
            format!("{name} must not gate steps on cache-hit."),
        )?;
    }

    // 6. Owner budget, mutex and same-run admission
    for name in ["session-probe", "inventory", "dispatch"] {
        let job = jobs.get(name).ok_or("missing owner job")?;
        require(
            job.timeout_minutes == Some(YamlScalar::Int(5)),
            format!("{name} must set `timeout-minutes: 5`."),
        )?;
        require(
            job.concurrency.as_ref().is_some_and(|c| {
                c.group() == "swift-lora-snapdragon"
                    && c.cancel_in_progress() == Some(&YamlScalar::Bool(false))
            }),
            format!("{name} must use non-cancelling `swift-lora-snapdragon` concurrency."),
        )?;
        for fragment in [
            "BONSAI_HEXAGON_JOB_STARTED_UTC",
            "wholeJobMaximumSeconds = 300",
            "operation = 'owner-operation'",
        ] {
            require(
                job.any_step_run_contains(fragment),
                format!("{name} missing `{fragment}` in step.run."),
            )?;
        }
        require(
            !job.any_step_run_contains("[Math]"),
            "Owner budget/scoring policy belongs to the native helper.",
        )?;
    }
    for name in ["session-probe", "dispatch"] {
        let job = jobs.get(name).ok_or("missing bundle owner job")?;
        require(
            job.any_step_run_contains("fixtureDirectory = $bundle"),
            "Native same-run intake requires the selected fixture bundle",
        )?;
    }

    Ok(())
}

fn check_ci_bootstrap_action(action: &CompositeAction) -> Result<()> {
    let build = action
        .runs
        .steps
        .iter()
        .find(|step| {
            step.name.as_deref() == Some("Build the CI executable only after its inputs change")
        })
        .ok_or("ci-tool action missing build step.")?;
    require(
        build.env.get("CARGO_PROFILE_RELEASE_OPT_LEVEL") == Some(&YamlScalar::Str("0".into()))
            && build.env.get("CARGO_PROFILE_RELEASE_CODEGEN_UNITS")
                == Some(&YamlScalar::Str("256".into())),
        "ci-tool build step missing coordinator codegen env overrides.",
    )?;
    let build_run = build.run.as_deref().unwrap_or_default();
    for fragment in [
        "--release --manifest-path",
        "--config (Join-Path $env:GITHUB_WORKSPACE '.cargo/config.toml')",
        "--package bonsai-ci --bin bonsai-ci --target-dir",
    ] {
        require_contains(build_run, fragment, "ci-tool build step")?;
    }
    require(
        action
            .runs
            .steps
            .iter()
            .any(|step| step.contains_in_text_fields("'.github/actions/ci-tool/**'")),
        "The exact source identity must bind coordinator build settings",
    )?;
    for step in &action.runs.steps {
        if std::ptr::eq(step, build) {
            continue;
        }
        for key in [
            "CARGO_PROFILE_RELEASE_OPT_LEVEL",
            "CARGO_PROFILE_RELEASE_CODEGEN_UNITS",
        ] {
            require(
                !step.env.contains_key(key) && !step.contains_in_run(key),
                "Coordinator settings cannot escape their build step.",
            )?;
        }
    }
    for forbidden in ["GITHUB_ENV", "setx", "SetEnvironmentVariable"] {
        require(
            !build_run.contains(forbidden),
            "Coordinator settings cannot persist into application checks.",
        )?;
    }
    Ok(())
}

/// Verify `ci-tool` coordinator build codegen overrides remain scoped to bootstrap.
pub(in crate::command) fn verify_ci_bootstrap_codegen(root: &Path) -> Result<()> {
    let action: CompositeAction = read_yaml(root, ".github/actions/ci-tool/action.yml")?;
    check_ci_bootstrap_action(&action)
}

fn check_source_checks_files(source_checks: &Workflow, foundation: &Workflow) -> Result<()> {
    for (name, workflow) in [
        ("source-checks.yml", source_checks),
        ("foundation.yml", foundation),
    ] {
        let push = workflow
            .push_trigger()
            .ok_or_else(|| format!("A push trigger must record {name} for release revisions."))?;
        require(
            push.has_filter_criteria(),
            format!("A push trigger must record {name} for release revisions."),
        )?;
        require(
            push.paths.is_none() && push.paths_ignore.is_none(),
            format!("Path filtering must not leave a release revision without a {name} verdict."),
        )?;
    }

    let jobs = &source_checks.jobs;
    let actual_jobs: BTreeSet<&str> = jobs.keys().map(String::as_str).collect();
    let expected_jobs: BTreeSet<&str> = ["actions-lock", "portable", "markdown", "audit"].into();
    require(
        actual_jobs == expected_jobs,
        format!("source-checks jobs mismatch: {actual_jobs:?} != {expected_jobs:?}"),
    )?;
    let preflight = jobs.get("actions-lock").ok_or("missing actions-lock")?;
    require(
        preflight.any_step_run_contains(
            "\"pwsh -NoProfile -File tools/ci/check_powershell_syntax.ps1\"",
        ),
        "Hosted preflight must reject syntax errors in tracked PowerShell source",
    )?;
    let preflight_conc = preflight
        .concurrency
        .as_ref()
        .ok_or("actions-lock missing concurrency")?;
    require(
        preflight_conc
            .group()
            .contains("github.event_name == 'pull_request' && 'latest' || github.run_id"),
        "Incremental push preflights must keep independent handoffs",
    )?;
    require(
        preflight_conc
            .cancel_in_progress()
            .is_some_and(|v| v.contains("github.event_name == 'pull_request'")),
        "Only cumulative PR preflights may supersede each other",
    )?;
    require(
        preflight.steps.iter().any(|step| {
            step.uses_prefix("actions/checkout@")
                && step.with.get("fetch-depth") == Some(&YamlScalar::Int(0))
        }),
        "actions-lock checkout must set fetch-depth: 0.",
    )?;
    for name in ["portable", "markdown", "audit"] {
        let job = jobs.get(name).ok_or("missing source-checks job")?;
        require(
            job.dependencies() == ["actions-lock"],
            format!("source-checks `{name}` must depend only on actions-lock."),
        )?;
        let conc = job
            .concurrency
            .as_ref()
            .ok_or_else(|| format!("{name} missing concurrency"))?;
        require(
            conc.group()
                .contains("github.event_name == 'pull_request' && 'latest' || github.run_id"),
            format!("{name} missing incremental concurrency group."),
        )?;
        require(
            conc.cancel_in_progress()
                .is_some_and(|v| v.contains("github.event_name == 'pull_request'")),
            format!("{name} missing PR-only cancel-in-progress."),
        )?;
        require(
            job.steps.iter().any(|step| {
                step.if_cond
                    .as_ref()
                    .is_some_and(|cond| cond.contains("needs.actions-lock.result != 'success'"))
                    && step
                        .run
                        .as_deref()
                        .is_some_and(|script| script.lines().any(|line| line.trim() == "exit 1"))
            }),
            format!("{name} missing actions-lock failure exit guard."),
        )?;
    }

    let audit = jobs.get("audit").ok_or("missing audit job")?;
    let locks = [
        "Cargo.lock",
        "tools/hexagon/sdk-reader/Cargo.lock",
        "tools/native-reference/zwz2-tokenizer/Cargo.lock",
    ];
    let candidate = audit
        .steps
        .iter()
        .find(|step| step.with_str("path") == Some("target/audit-candidate"))
        .and_then(|step| step.with_str("sparse-checkout"))
        .ok_or("Missing candidate audit checkout.")?;
    let verify_candidate = audit
        .steps
        .iter()
        .find(|step| step.name.as_deref() == Some("Verify the candidate dependency checkout"))
        .ok_or("Missing candidate audit input check.")?;
    for path in locks
        .into_iter()
        .chain(["config/prism-inference.lock.json"])
    {
        require(
            candidate
                .lines()
                .any(|line| line.strip_prefix('/') == Some(path))
                && verify_candidate.contains_in_run(&format!("'{path}'")),
            format!("Missing candidate audit input: {path}."),
        )?;
    }
    let mut expected: BTreeSet<_> = locks.into_iter().collect();
    let prefix = r#""$RUNNER_TEMP/cargo-audit/bin/cargo-audit" audit --file "$AUDIT_ROOT/"#;
    for step in &audit.steps {
        let Some(script) = step
            .run
            .as_deref()
            .filter(|s| s.contains("audit --file \"$AUDIT_ROOT/"))
        else {
            continue;
        };
        let lock = script
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix("\" --deny yanked"))
            .ok_or("Expected one verified cargo-audit invocation per Runner lockfile.")?;
        require(
            expected.remove(lock),
            format!("Unexpected or repeated audit for {lock}."),
        )?;
        let guarded = if lock == "Cargo.lock" {
            step.id.as_deref() == Some("workspace-audit") && step.if_cond.is_none()
        } else {
            step.if_cond.as_ref().and_then(YamlScalar::as_str)
                == Some(
                    "${{ !cancelled() && (steps.workspace-audit.outcome == 'success' || steps.workspace-audit.outcome == 'failure') }}",
                )
        };
        require(
            guarded,
            format!("Incorrect audit outcome guard for {lock}."),
        )?;
    }
    require(
        expected.is_empty(),
        format!("Missing source-checks audits: {expected:?}"),
    )?;
    require(
        audit.steps.iter().any(|step| {
            step.uses_prefix("actions/checkout@")
                && step.with_str("repository") == Some("symbiogenesis/prism-inference")
                && step.with_str("ref") == Some("${{ steps.prism-source.outputs.revision }}")
                && step.with_str("sparse-checkout") == Some("/Cargo.lock")
                && step.if_cond.as_ref().is_some_and(|cond| {
                    cond.contains("!cancelled() && steps.prism-source.outcome == 'success'")
                })
        }),
        "audit job missing guarded prism-inference Cargo.lock checkout.",
    )?;
    require(
        audit.steps.iter().any(|step| {
            step.if_cond.as_ref().is_some_and(|cond| {
                cond.contains("!cancelled() && steps.prism-checkout.outcome == 'success'")
            })
        }),
        "audit job missing prism-checkout outcome gate.",
    )?;
    for fragment in [
        "config/prism-inference.lock.json",
        "$head -cne $env:PRISM_REVISION",
        "audit --file (Join-Path $source 'Cargo.lock') --deny yanked",
    ] {
        require(
            audit.any_step_run_contains(fragment),
            format!("audit job missing `{fragment}` in step.run."),
        )?;
    }
    require(
        audit.continue_on_error != Some(YamlScalar::Bool(true))
            && audit
                .steps
                .iter()
                .all(|step| step.continue_on_error != Some(YamlScalar::Bool(true))),
        "Audit failures must still fail the job.",
    )
}

/// Verify workflow contracts for `.github/workflows/source-checks.yml` and push triggers.
pub(in crate::command) fn verify_source_checks_workflow(root: &Path) -> Result<()> {
    let source_checks: Workflow = read_yaml(root, ".github/workflows/source-checks.yml")?;
    let foundation: Workflow = read_yaml(root, ".github/workflows/foundation.yml")?;
    check_source_checks_files(&source_checks, &foundation)
}

fn check_foundation_planner_guard(job: &Job) -> Result<()> {
    require(
        job.steps.len() >= 3,
        "Foundation must reject planner failure before checking out or downloading artifacts.",
    )?;
    let guard = &job.steps[0];
    require(
        guard.if_cond == Some(YamlScalar::Str("needs.changes.result != 'success'".into())),
        "The first Foundation step must reject every unsuccessful planner result.",
    )?;
    require(
        guard.shell.as_deref() == Some("pwsh"),
        "The planner rejection must execute in PowerShell.",
    )?;
    require(
        guard.run.as_deref().is_some_and(|script| {
            script
                .lines()
                .any(|line| line.trim_start().starts_with("throw "))
        }),
        "Planner rejection must fail the required Foundation check.",
    )?;
    if let Some(continue_on_error) = &guard.continue_on_error {
        require(
            *continue_on_error == YamlScalar::Bool(false),
            "Planner rejection cannot permit failure.",
        )?;
    }
    Ok(())
}

const PLANNER_CACHE_ACTION: &str = "$/.github/actions/planner-cache";
const PLANNER_CACHE_PATH: &str = ".github/actions/planner-cache/action.yml";
const PLANNER_CACHE_KEY: &str = "foundation-planner-v2-${{ runner.os }}-${{ runner.arch }}-${{ steps.compiler.outputs.image-identity }}-${{ steps.compiler.outputs.compiler-identity }}";

fn check_planner_cache_action(action: &CompositeAction) -> Result<()> {
    let [_, compiler, restore] = action.runs.steps.as_slice() else {
        return Err("Planner cache must only select paths, set up Rust and restore.".into());
    };
    require(
        compiler.uses_exact("$/.github/actions/rust-toolchain")
            && compiler
                .with_str("toolchain")
                .is_some_and(|toolchain| toolchain.ends_with("-aarch64-unknown-linux-gnu"))
            && restore.uses_prefix("actions/cache/restore@")
            && restore.with_str("path") == Some("${{ steps.paths.outputs.cache-path }}")
            && restore
                .with_str("key")
                .is_some_and(|key| key.starts_with(PLANNER_CACHE_KEY))
            && restore.with_str("restore-keys").is_some_and(|keys| {
                keys.lines().count() == 2
                    && keys.lines().all(|key| key.starts_with(PLANNER_CACHE_KEY))
            })
            && action.runs.steps.iter().all(|step| step.if_cond.is_none()),
        "Shared Linux ARM64 planner cache configuration mismatch.",
    )?;
    for (name, value) in [
        ("cache-hit", "${{ steps.restore.outputs.cache-hit }}"),
        (
            "cache-primary-key",
            "${{ steps.restore.outputs.cache-primary-key }}",
        ),
        ("cache-path", "${{ steps.paths.outputs.cache-path }}"),
    ] {
        require(
            action.outputs.get(name).map(|output| output.value.as_str()) == Some(value),
            format!("Planner cache must forward its `{name}` output."),
        )?;
    }
    Ok(())
}

fn check_planner_cache_workflows(
    root: &Path,
    planner: &Job,
    release: &Job,
    candidate_mode: bool,
) -> Result<()> {
    let uses_shared_cache = |step: &Step| step.uses_exact(PLANNER_CACHE_ACTION);
    let release_cache = release.steps.iter().find(|step| uses_shared_cache(step));
    if candidate_mode
        && !root.join(PLANNER_CACHE_PATH).is_file()
        && !planner.steps.iter().any(uses_shared_cache)
        && release_cache.is_none()
    {
        return require(
            planner.steps.iter().any(|step| {
                step.uses_prefix("actions/cache/restore@")
                    && step
                        .with_str("key")
                        .is_some_and(|key| key.contains(PLANNER_CACHE_KEY))
            }),
            "Earlier Foundation planner is missing its Linux ARM64 cache.",
        );
    }

    let action = read_yaml(root, PLANNER_CACHE_PATH)?;
    check_planner_cache_action(&action)?;
    require(
        planner.steps.iter().any(|step| {
            step.id.as_deref() == Some("cargo-cache") && step.uses_exact(PLANNER_CACHE_ACTION)
        }),
        "Foundation must restore via the shared planner cache action.",
    )?;
    if !candidate_mode {
        require(
            planner
                .any_step_run_contains("--profile ci-planner -- impact --workflow foundation.yml")
                && planner.steps.iter().any(|step| {
                    step.uses_prefix("actions/upload-artifact@")
                        && step.with_str("name") == Some("bonsai-ci-linux-arm64-${{ github.sha }}")
                        && step.with_str("path")
                            == Some("${{ env.CARGO_TARGET_DIR }}/ci-planner/bonsai-ci")
                })
                && release.any_step_run_contains("--bin bonsai-ci --profile ci-planner")
                && release.any_step_run_contains(
                    "Join-Path $env:CARGO_TARGET_DIR 'ci-planner/bonsai-ci'",
                ),
            "Foundation and Release must build and consume the same CI planner profile.",
        )?;
    }
    require(
        release_cache.is_some_and(|step| step.if_cond.is_none())
            && !release
                .steps
                .iter()
                .any(|step| step.uses_prefix("actions/cache/save@")),
        "Release validation must use the unconditional shared restore without saving.",
    )
}

const RELEASE_BUILD_CONDITION: &str = "needs.validate.outputs.reuse_foundation_builds != 'true'";
const RELEASE_PACKAGE_CONDITION: &str = "${{ always() && needs.validate.result == 'success' && (needs.build.result == 'success' || (needs.build.result == 'skipped' && needs.validate.outputs.reuse_foundation_builds == 'true')) }}";
const RELEASE_PUBLISH_CONDITION: &str =
    "${{ always() && needs.validate.result == 'success' && needs.package.result == 'success' }}";

fn require_release_download(
    job: &Job,
    condition: &str,
    key: &str,
    value: &str,
    path: &str,
) -> Result<()> {
    let mut downloads = job.steps.iter().filter(|step| {
        step.uses_prefix("actions/download-artifact@")
            && step.if_cond.as_ref().and_then(YamlScalar::as_str) == Some(condition)
    });
    let (Some(step), None) = (downloads.next(), downloads.next()) else {
        return Err(format!(
            "Release needs exactly one artifact download for {condition}."
        ));
    };
    let foundation = key == "artifact-ids";
    require(
        step.with_str(key) == Some(value)
            && step.with_str("path") == Some(path)
            && if foundation {
                step.with.len() == 4
                    && step.with_str("run-id")
                        == Some("${{ needs.validate.outputs.foundation_run_id }}")
                    && step.with_str("github-token") == Some("${{ github.token }}")
            } else {
                step.with.len() == 2
            },
        format!(
            "Release download does not match the validated artifact selection for {condition}."
        ),
    )
}

fn check_release_dispatch_workflow(workflow: &Workflow) -> Result<()> {
    let triggers = workflow.on.as_ref().ok_or("Release missing triggers.")?;
    let dispatch = triggers
        .workflow_dispatch
        .as_ref()
        .ok_or("Release missing explicit dispatch trigger.")?;
    require(
        triggers.push.is_none() && triggers.other.is_empty() && dispatch.inputs.len() == 3,
        "Release must be dispatch-only with exactly three inputs.",
    )?;
    for (name, kind, default) in [
        ("tag", "string", None),
        ("expected_revision", "string", None),
        ("prerelease", "boolean", Some(YamlScalar::Bool(true))),
    ] {
        require(
            dispatch.inputs.get(name).is_some_and(|input| {
                input.required == Some(true)
                    && input.kind.as_deref() == Some(kind)
                    && input.default == default
                    && input.options.is_none()
            }),
            format!(
                "Release dispatch input `{name}` must have the reviewed type, required flag and default."
            ),
        )?;
    }
    require(
        workflow.run_name.as_deref() == Some("Windows ARM64 release ${{ inputs.tag }}"),
        "Release run title must use the explicit version tag.",
    )?;
    require(
        workflow.concurrency.as_ref().is_some_and(|concurrency| {
            concurrency.group() == "windows-release-${{ inputs.tag }}"
                && concurrency.cancel_in_progress() == Some(&YamlScalar::Bool(false))
        }),
        "Release must serialize by explicit tag without cancelling a running publication.",
    )?;

    let jobs = &workflow.jobs;
    require(
        jobs.len() == 4 && jobs.values().all(|job| !job.has_continue_on_error()),
        "Release must retain its four failure-propagating jobs.",
    )?;
    for (name, deps, condition) in [
        ("validate", &[][..], None),
        ("build", &["validate"][..], Some(RELEASE_BUILD_CONDITION)),
        (
            "package",
            &["validate", "build"][..],
            Some(RELEASE_PACKAGE_CONDITION),
        ),
        (
            "publish",
            &["validate", "package"][..],
            Some(RELEASE_PUBLISH_CONDITION),
        ),
    ] {
        assert_job_deps(jobs, name, deps)?;
        let job = &jobs[name];
        require(
            job.if_cond.as_ref()
                == condition
                    .map(|value| YamlScalar::Str(value.into()))
                    .as_ref(),
            format!("Release job `{name}` must use its exact failure/fallback gate."),
        )?;
    }

    let validate = &jobs["validate"];
    require(
        validate.steps.iter().all(|step| step.if_cond.is_none()),
        "Release validation cannot report success by skipping a required step.",
    )?;
    let [target, checkout, cache, identity] = validate.steps.as_slice() else {
        return Err("Release must bind the dispatch, check out the revision, restore the cache and validate its identity.".into());
    };
    require(
        target.id.as_deref() == Some("target")
            && target
                .env
                .get("EXPECTED_REVISION")
                .and_then(YamlScalar::as_str)
                == Some("${{ inputs.expected_revision }}")
            && target.env.get("RELEASE_TAG").and_then(YamlScalar::as_str)
                == Some("${{ inputs.tag }}")
            && checkout.uses_prefix("actions/checkout@")
            && checkout.with_str("ref") == Some("${{ steps.target.outputs.revision }}")
            && cache.uses_exact(PLANNER_CACHE_ACTION)
            && identity.id.as_deref() == Some("release")
            && identity
                .env
                .get("RELEASE_REVISION")
                .and_then(YamlScalar::as_str)
                == Some("${{ steps.target.outputs.revision }}")
            && identity.env.get("RELEASE_TAG").and_then(YamlScalar::as_str)
                == Some("${{ inputs.tag }}"),
        "Release validation must use the required dispatch inputs and exact checked-out revision.",
    )?;
    for (step, guards) in [
        (
            target,
            &[
                "Set-StrictMode -Version Latest\n$ErrorActionPreference = 'Stop'\n$PSNativeCommandUseErrorActionPreference = $true",
                r#"if ($env:GITHUB_REPOSITORY -cne 'symbiogenesis/SnapdragonBonsaiRunner' -or
                   $env:GITHUB_EVENT_NAME -cne 'workflow_dispatch' -or $env:GITHUB_REF -cne 'refs/heads/main') {
                   throw 'Release must be dispatched on the canonical Runner main branch.'
                   }"#,
                r#"if ($env:RELEASE_TAG -cnotmatch '\Av(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\z') {
                   throw 'Release tag must be canonical vMAJOR.MINOR.PATCH.'
                   }"#,
                r#"if ($env:EXPECTED_REVISION -cnotmatch '\A[a-f0-9]{40}\z' -or $env:GITHUB_SHA -cne $env:EXPECTED_REVISION) {
                   throw 'Dispatched source differs from the reviewed release commit.'
                   }"#,
                r#"$mainRevision = @(gh api --method GET "repos/$env:GITHUB_REPOSITORY/git/ref/heads/main" --jq 'select(.ref == "refs/heads/main" and .object.type == "commit") | .object.sha')
                   if ($mainRevision.Count -ne 1 -or $mainRevision[0] -cne $env:EXPECTED_REVISION) {
                   throw 'Current remote main differs from the reviewed release commit.'
                   }"#,
                r#""revision=$($env:EXPECTED_REVISION)" >> $env:GITHUB_OUTPUT"#,
            ][..],
        ),
        (
            identity,
            &[
                "Set-StrictMode -Version Latest\n$ErrorActionPreference = 'Stop'\n$PSNativeCommandUseErrorActionPreference = $true",
                r#"$prereqsRaw = (& $bonsaiCi release-prerequisites --revision $env:RELEASE_REVISION --json 2>&1 | Out-String).Trim()
                   $prereqsExit = $LASTEXITCODE
                   if ($prereqsExit -ne 0) {
                   throw "Release prerequisites failed: $prereqsRaw"
                   }"#,
                r#"$identityRaw = (& $bonsaiCi release-validate --root $env:GITHUB_WORKSPACE --tag $env:RELEASE_TAG --expected-revision $env:RELEASE_REVISION --check-remote 2>&1 | Out-String).Trim()
                   $validateExit = $LASTEXITCODE
                   if ($validateExit -ne 0) {
                   throw "Release validation failed: $identityRaw"
                   }"#,
                r#"$reuse = if ($prereqs.reuse_foundation_builds) { 'true' } else { 'false' }"#,
                r#""revision=$($env:RELEASE_REVISION)" >> $env:GITHUB_OUTPUT
                   "tag=$($identity.tag)" >> $env:GITHUB_OUTPUT
                   "version=$($identity.version)" >> $env:GITHUB_OUTPUT
                   "foundation_run_id=$($prereqs.foundation_run_id)" >> $env:GITHUB_OUTPUT
                   "reuse_foundation_builds=$reuse" >> $env:GITHUB_OUTPUT
                   "prerequisites=$prereqsRaw" >> $env:GITHUB_OUTPUT"#,
            ][..],
        ),
    ] {
        let script = step
            .run
            .as_deref()
            .ok_or("Release validation missing script.")?;
        // The guarded commands must fail rather than exit successfully. Compare
        // executable line sequences, ignoring only indentation, not YAML text.
        let lines: Vec<&str> = script.lines().map(str::trim).collect();
        require(
            !script
                .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                .any(|token| {
                    token.eq_ignore_ascii_case("return") || token.eq_ignore_ascii_case("exit")
                }),
            "Release validation must not contain an early successful exit.",
        )?;
        for guard in guards {
            let expected: Vec<&str> = guard.lines().map(str::trim).collect();
            require(
                lines
                    .windows(expected.len())
                    .any(|actual| actual == expected),
                format!(
                    "Release validation missing fail-closed guard: {}",
                    expected[0]
                ),
            )?;
        }
    }
    for (name, value) in [
        ("revision", "${{ steps.release.outputs.revision }}"),
        ("tag", "${{ steps.release.outputs.tag }}"),
        ("version", "${{ steps.release.outputs.version }}"),
        (
            "foundation_run_id",
            "${{ steps.release.outputs.foundation_run_id }}",
        ),
        (
            "reuse_foundation_builds",
            "${{ steps.release.outputs.reuse_foundation_builds }}",
        ),
        (
            "prerequisites",
            "${{ steps.release.outputs.prerequisites }}",
        ),
    ] {
        require(
            validate.outputs.len() == 6
                && validate.outputs.get(name).map(String::as_str) == Some(value),
            format!("Release validation missing required output `{name}`."),
        )?;
    }
    let strategy = jobs["build"]
        .strategy
        .as_ref()
        .ok_or("Missing Release strategy.")?;
    require(
        strategy.fail_fast == Some(false)
            && strategy.matrix.as_ref().is_some_and(|matrix| {
                matrix.len() == 1
                    && matrix.get("include").and_then(Value::as_str)
                        == Some(
                            "${{ fromJSON(needs.validate.outputs.prerequisites).fallback_builds }}",
                        )
            }),
        "Release may build only the validated subset of missing production lanes.",
    )?;
    let package = &jobs["package"];
    let publish = &jobs["publish"];
    require_release_download(
        package,
        "fromJSON(needs.validate.outputs.prerequisites).foundation_build_ids != ''",
        "artifact-ids",
        "${{ fromJSON(needs.validate.outputs.prerequisites).foundation_build_ids }}",
        "${{ runner.temp }}/${{ fromJSON(needs.validate.outputs.prerequisites).foundation_directory }}",
    )?;
    require_release_download(
        package,
        RELEASE_BUILD_CONDITION,
        "pattern",
        "${{ fromJSON(needs.validate.outputs.prerequisites).fallback_pattern }}",
        "${{ runner.temp }}/${{ fromJSON(needs.validate.outputs.prerequisites).fallback_directory }}",
    )?;
    for (job, count) in [(package, 4), (publish, 3)] {
        require(
            job.steps
                .iter()
                .filter(|step| step.uses_prefix("actions/download-artifact@"))
                .count()
                == count,
            "Unexpected Release download inventory.",
        )?;
        require_release_download(
            job,
            "fromJSON(needs.validate.outputs.prerequisites).foundation_tools_id != ''",
            "artifact-ids",
            "${{ fromJSON(needs.validate.outputs.prerequisites).foundation_tools_id }}",
            "${{ runner.temp }}/Bonsai-CheckedTools",
        )?;
        require_release_download(
            job,
            "fromJSON(needs.validate.outputs.prerequisites).foundation_tools_id == ''",
            "name",
            "bonsai-tools-windows-arm64-${{ needs.validate.outputs.revision }}",
            "${{ runner.temp }}/Bonsai-CheckedTools",
        )?;
    }
    let recheck = publish
        .steps
        .iter()
        .position(|step| {
            step.if_cond.is_none()
                && step.env.get("RELEASE_REVISION").and_then(YamlScalar::as_str)
                    == Some("${{ needs.validate.outputs.revision }}")
                && step.env.get("EXPECTED_PREREQUISITES").and_then(YamlScalar::as_str)
                    == Some("${{ needs.validate.outputs.prerequisites }}")
                && step.run.as_deref().is_some_and(|script| {
                    script.lines().any(|line| {
                        line.trim()
                            == "& $env:BONSAI_CI_PATH release-prerequisites --revision $env:RELEASE_REVISION --expected-json $env:EXPECTED_PREREQUISITES"
                    }) && script.contains("$ErrorActionPreference = 'Stop'")
                        && script.contains("$PSNativeCommandUseErrorActionPreference = $true")
                })
        })
        .ok_or("Release publish must recheck prerequisites at the validated revision.")?;
    let publication = publish
        .steps
        .iter()
        .position(|step| {
            step.if_cond.is_none()
                && step
                    .env
                    .get("RELEASE_PRERELEASE")
                    .and_then(YamlScalar::as_str)
                    == Some("${{ inputs.prerelease }}")
                && step.contains_in_run("prerelease = ($env:RELEASE_PRERELEASE -ceq 'true')")
                && step.contains_in_run("release-tool --request -")
        })
        .ok_or("Release publication must use the explicit prerelease input.")?;
    require(
        recheck < publication
            && publish.steps[recheck..]
                .iter()
                .all(|step| !step.uses_prefix("actions/download-artifact@")),
        "Release prerequisites must be rechecked after downloads and before publication.",
    )
}

fn check_foundation_linux_cache(job: &Job, cargo_step: &str, command: &str) -> Result<()> {
    let restore: Vec<&Step> = job
        .steps
        .iter()
        .filter(|step| step.id.as_deref() == Some("cargo-cache"))
        .collect();
    let operations: Vec<&Step> = job
        .steps
        .iter()
        .filter(|step| step.id.as_deref() == Some(cargo_step))
        .collect();
    let save: Vec<&Step> = job
        .steps
        .iter()
        .filter(|step| step.uses_prefix("actions/cache/save@"))
        .collect();
    require(
        restore.len() == 1 && operations.len() == 1 && save.len() == 1,
        "Foundation Linux cache step counts differ.",
    )?;
    require_contains(
        operations[0].run.as_deref().unwrap_or_default(),
        command,
        "Foundation Linux Cargo operation",
    )?;
    require(
        !operations[0].contains_in_run("pwsh -NoProfile"),
        "Standalone fixture failures must precede and skip the designated Cargo step.",
    )?;
    for step in &job.steps {
        if !std::ptr::eq(step, save[0]) {
            require(
                step.if_cond.is_none(),
                "A cache hit must never skip Foundation Linux checks, selection or publication.",
            )?;
        }
    }
    let expected = format!(
        "${{{{ !cancelled() && steps.cargo-cache.outcome == 'success' && steps.cargo-cache.outputs.cache-primary-key != '' && steps.cargo-cache.outputs.cache-hit != 'true' && (steps.{cargo_step}.outcome == 'success' || steps.{cargo_step}.outcome == 'failure') }}}}"
    );
    require(
        save[0].if_cond.as_ref() == Some(&YamlScalar::Str(expected)),
        "Save only after Cargo ran, with a usable non-exact restore and no cancellation",
    )?;
    require(
        save[0].continue_on_error == Some(YamlScalar::Bool(true)),
        "Optional cache publication cannot change the check verdict.",
    )?;
    require(
        save[0].with_str("key") == Some("${{ steps.cargo-cache.outputs.cache-primary-key }}"),
        "Foundation Linux cache save key mismatch.",
    )?;
    let restore_paths = if restore[0].uses_exact(PLANNER_CACHE_ACTION) && cargo_step == "impact" {
        "${{ steps.cargo-cache.outputs.cache-path }}"
    } else {
        require(
            restore[0].uses_prefix("actions/cache/restore@"),
            "Foundation Linux cache restore must use actions/cache/restore.",
        )?;
        restore[0]
            .with_str("path")
            .ok_or("Foundation Linux cache restore step missing path.")?
    };
    let save_paths = save[0]
        .with_str("path")
        .ok_or("Foundation Linux cache save step missing path.")?;
    require(
        !restore_paths.trim().is_empty() && save_paths == restore_paths,
        "Foundation Linux cache restore and save paths must match.",
    )
}

const DAISYROSE_OPTIONS: &[&str] = &[
    "bonsai25-pq2-no-adapter-row4",
    "bonsai25-pq2-daisyrose-row4",
    "bonsai25-ptq1-no-adapter-row4",
];
const PRIOR_ACCEPTANCE_OPTIONS: &[&str] = &[
    "bonsai25-pq2-no-adapter-row4",
    "bonsai25-ptq1-no-adapter-row4",
];
const DAISYROSE_HELPER_STEP: &str = "Retain the Runner capture and replay helper";

fn check_daisyrose_helper_upload(
    workflow: &Workflow,
    job: &Job,
    candidate_mode: bool,
) -> Result<()> {
    let mut uploads = job
        .steps
        .iter()
        .filter(|step| step.name.as_deref() == Some(DAISYROSE_HELPER_STEP));
    let upload = uploads.next();
    let has_daisyrose_option = workflow
        .dispatch_input("model_acceptance_profile")
        .and_then(|input| input.options.as_deref())
        .is_some_and(|options| options == DAISYROSE_OPTIONS);
    if candidate_mode && !has_daisyrose_option && upload.is_none() {
        return Ok(());
    }
    let upload = upload.ok_or("Missing DaisyRose Runner helper handoff.")?;
    require(
        uploads.next().is_none() && upload.if_cond.is_none() && upload.continue_on_error.is_none(),
        "The DaisyRose Runner helper requires one unconditional upload step.",
    )?;
    require(
        upload.uses_prefix("actions/upload-artifact@"),
        "DaisyRose Runner helper handoff must use upload-artifact.",
    )?;
    require(
        upload.with_str("name")
            == Some("daisyrose-runner-tools-${{ github.run_id }}-${{ github.run_attempt }}")
            && upload.with_str("path") == Some("${{ env.BONSAI_TOOLS_PATH }}")
            && upload.with_str("if-no-files-found") == Some("error"),
        "DaisyRose Runner helper handoff artifact fields mismatch.",
    )
}

fn check_model_acceptance_selection(
    workflow: &Workflow,
    package: &Job,
    candidate_mode: bool,
) -> Result<()> {
    let input = workflow
        .dispatch_input("model_acceptance_profile")
        .ok_or("Missing owner workload choice.")?;
    let options = input.options.as_deref().unwrap_or_default();
    let daisyrose_choice = options == DAISYROSE_OPTIONS;
    let prior_choices = candidate_mode && options == PRIOR_ACCEPTANCE_OPTIONS;
    require(
        input.kind.as_deref() == Some("choice")
            && (daisyrose_choice || prior_choices)
            && input.default.as_ref()
                == Some(&YamlScalar::Str("bonsai25-pq2-no-adapter-row4".into())),
        "Owner acceptance requires the fixed standalone PQ2, DaisyRose and PTQ1 choices with standalone PQ2 as the default.",
    )?;
    require(
        package.outputs.get("owner-profile").map(String::as_str)
            == Some("${{ steps.owner-workload.outputs.profile }}"),
        "Package must export the admitted owner profile",
    )?;
    let admission = package
        .steps
        .first()
        .ok_or("Missing hosted owner workload admission.")?;
    require(
        admission.name.as_deref()
            == Some("Admit and record the fixed owner workload before runner assignment")
            && admission.id.as_deref() == Some("owner-workload")
            && admission.if_cond == Some(YamlScalar::Str("inputs.run_model_acceptance".into()))
            && admission.env.get("PROFILE")
                == Some(&YamlScalar::Str(
                    "${{ inputs.model_acceptance_profile }}".into(),
                )),
        "Hosted owner workload admission step metadata mismatch.",
    )?;
    let admission_run = admission.run.as_deref().unwrap_or_default();
    for fragment in [
        "$workload = switch -CaseSensitive ($env:PROFILE) {",
        "'bonsai25-pq2-no-adapter-row4' { 'Standalone PQ2 CPU lifecycle",
        "'bonsai25-ptq1-no-adapter-row4' { 'Explicit PTQ1 CPU service and PQ2 recovery",
        "default { throw 'Select a supported Bonsai 2.5 owner profile.' }",
        r#"@("Fixed case ($env:PROFILE): $workload","#,
        r#""profile=$env:PROFILE" >> $env:GITHUB_OUTPUT"#,
    ] {
        require_contains(admission_run, fragment, "Hosted owner workload admission")?;
    }
    if daisyrose_choice {
        require_contains(
            admission_run,
            "'bonsai25-pq2-daisyrose-row4' { 'Verified DaisyRose on PQ2 CPU with one contained owner and two four-token requests at the locked scale and explicit zero.' }",
            "Hosted owner workload admission",
        )?;
    } else {
        require(
            !admission_run.contains("'bonsai25-pq2-daisyrose-row4'"),
            "DaisyRose owner admission needs a matching dispatch choice.",
        )?;
    }
    Ok(())
}

fn check_model_acceptance_owner(
    workflow: &Workflow,
    jobs: &BTreeMap<String, Job>,
    candidate_mode: bool,
) -> Result<()> {
    let input = workflow
        .dispatch_input("run_model_acceptance")
        .ok_or("Missing owner opt-in input.")?;
    require(
        input.kind.as_deref() == Some("boolean")
            && input.default.as_ref() == Some(&YamlScalar::Bool(false)),
        "Foundation owner acceptance must be opt-in.",
    )?;
    assert_job_deps(
        jobs,
        "model-acceptance-owner",
        &["model-acceptance-package"],
    )?;
    let package = jobs
        .get("model-acceptance-package")
        .ok_or("Missing model-acceptance-package.")?;
    let expected_profile = if candidate_mode
        && workflow
            .dispatch_input("model_acceptance_profile")
            .is_none()
        && !package
            .outputs
            .values()
            .any(|v| v.contains("steps.owner-workload.outputs.profile"))
    {
        "bonsai25-pq2-no-adapter-row4"
    } else {
        check_model_acceptance_selection(workflow, package, candidate_mode)?;
        "${{ needs.model-acceptance-package.outputs.owner-profile }}"
    };
    let owner = &jobs["model-acceptance-owner"];
    require(
        owner.if_cond
            == Some(YamlScalar::Str(
                "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && inputs.run_model_acceptance".into(),
            )),
        "Owner acceptance requires exact workflow_dispatch/main gate.",
    )?;
    require(
        owner.runs_on.as_ref().map(StringOrSeq::as_slice)
            == Some(&[
                "self-hosted".to_owned(),
                "Windows".to_owned(),
                "ARM64".to_owned(),
                "native-acceptance-${{ github.run_id }}".to_owned(),
            ]),
        "Owner acceptance requires ephemeral run-scoped self-hosted runner labels.",
    )?;
    require(
        owner.concurrency.as_ref().is_some_and(|c| {
            c.group() == "swift-lora-snapdragon"
                && c.cancel_in_progress() == Some(&YamlScalar::Bool(false))
        }),
        "Owner acceptance must share non-cancelling swift-lora-snapdragon concurrency.",
    )?;
    require(
        owner.env.get("BONSAI_NATIVE_PROFILE") == Some(&YamlScalar::Str(expected_profile.into()))
            && owner.env.get("BONSAI_NATIVE_EXTENDED") == Some(&YamlScalar::Str("false".into()))
            && owner.env.get("BONSAI_NATIVE_STALLED_CONSUMER")
                == Some(&YamlScalar::Str("false".into())),
        "Owner acceptance env profile/bounds mismatch.",
    )?;
    require(
        owner.steps.iter().any(|step| {
            step.uses_prefix("actions/download-artifact@")
                && step.with_str("name")
                    == Some("native-acceptance-bin-${{ github.run_id }}-${{ github.run_attempt }}")
        }),
        "Owner acceptance missing prebuilt artifact download.",
    )?;

    let clock_idx = owner
        .steps
        .iter()
        .position(|step| {
            let run = step.run.as_deref().unwrap_or_default();
            let tick = run.find("BONSAI_NATIVE_JOB_STARTED_TICK=");
            let utc = run.find("BONSAI_NATIVE_JOB_STARTED_UTC=");
            let power = run.find("Owner job before setup");
            matches!((tick, utc, power), (Some(a), Some(b), Some(c)) if a < b && b < c)
        })
        .ok_or("Missing owner acceptance initial clock/power step.")?;
    let download_idx = owner.steps[clock_idx..]
        .iter()
        .position(|step| step.uses_prefix("actions/download-artifact@"))
        .map(|offset| clock_idx + offset)
        .ok_or("Missing owner acceptance download-artifact step.")?;
    let exec_idx = owner.steps[download_idx..]
        .iter()
        .position(|step| {
            let run = step.run.as_deref().unwrap_or_default();
            let hash = run.find("Get-FileHash -LiteralPath $tool.FullName");
            let driver = run.find("acceptance-driver --json");
            matches!((hash, driver), (Some(a), Some(b)) if a < b)
        })
        .map(|offset| download_idx + offset)
        .ok_or("Missing owner acceptance verification/execution step.")?;
    let upload_idx = owner.steps[exec_idx..]
        .iter()
        .position(|step| step.uses_prefix("actions/upload-artifact@"))
        .map(|offset| exec_idx + offset)
        .ok_or("Missing owner acceptance upload-artifact step.")?;
    let cleanup_idx = owner.steps[upload_idx..]
        .iter()
        .position(|step| {
            step.name.as_deref() == Some("Remove completed acceptance scratch after upload")
        })
        .map(|offset| upload_idx + offset)
        .ok_or("Missing owner acceptance scratch cleanup step.")?;
    let final_power_idx = owner.steps[cleanup_idx..]
        .iter()
        .position(|step| {
            step.name.as_deref() == Some("Record final job power and scratch disposition")
        })
        .map(|offset| cleanup_idx + offset)
        .ok_or("Missing owner acceptance final power step.")?;
    let _ = final_power_idx;

    require(
        !owner
            .steps
            .iter()
            .any(|step| step.uses_prefix("actions/checkout@") || step.contains_in_run("cargo ")),
        "Original owner clocks must cover prebuilt intake, verification, execution and retention.",
    )
}

fn check_broker_matrix(job: &Job) -> Result<()> {
    let strategy = job.strategy.as_ref().ok_or("Missing broker strategy.")?;
    let matrix = strategy.matrix.as_ref().ok_or("Missing broker matrix.")?;
    require(
        !job.has_continue_on_error()
            && strategy.fail_fast == Some(false)
            && matrix.len() == 3
            && matrix.get("lane").and_then(Value::as_str)
                == Some("${{ fromJSON(needs.changes.outputs.broker_lanes) }}")
            && matrix.get("mode") == Some(&serde_json::json!(["checks", "build"]))
            && matrix.get("exclude") == Some(&serde_json::json!([{"lane":"core","mode":"build"}])),
        "The broker matrix must retain core and both independent UI jobs when selected.",
    )?;
    let [checkout, check, stage, upload] = job.steps.as_slice() else {
        return Err("Expected broker checkout, check, stage and upload steps.".into());
    };
    const EXPORT: &str = "${{ github.event_name == 'push' && github.ref == 'refs/heads/main' && ((matrix.lane == 'core' && contains(fromJSON(needs.changes.outputs.packages), 'bonsai-broker')) || (matrix.lane == 'ui' && matrix.mode == 'build' && contains(fromJSON(needs.changes.outputs.packages), 'bonsai-chat'))) }}";
    require(
        checkout.uses_prefix("actions/checkout@")
            && checkout.if_cond.is_none()
            && check.uses_exact("$/.github/actions/check-rust")
            && check.if_cond.is_none()
            && check.with.len() == 4
            && check.with_str("lane") == Some("${{ matrix.lane }}")
            && check.with_str("affected") == Some("${{ needs.changes.outputs.packages }}")
            && check.with_str("checks-only")
                == Some(
                    "${{ matrix.lane == 'ui' && matrix.mode == 'checks' && 'true' || 'false' }}",
                )
            && check.with_str("build-only")
                == Some("${{ matrix.mode == 'build' && 'true' || 'false' }}")
            && [stage, upload]
                .iter()
                .all(|step| step.if_cond.as_ref().and_then(YamlScalar::as_str) == Some(EXPORT))
            && stage.contains_in_run("stage_release_lane.ps1') -Lane '${{ matrix.lane }}'")
            && stage.contains_in_run("-Revision $env:GITHUB_SHA")
            && upload.uses_prefix("actions/upload-artifact@")
            && upload.with_str("name") == Some("release-build-${{ matrix.lane }}")
            && upload.with_str("if-no-files-found") == Some("error"),
        "Core must check and build. Only the independent UI build may stage the UI executable.",
    )
}

fn check_asr_matrix(job: &Job) -> Result<()> {
    const PROFILES: &str = r#"${{ fromJSON(github.event_name == 'push' && github.ref == 'refs/heads/main' && contains(fromJSON(needs.changes.outputs.packages), 'bonsai-speech-asr') && '["Foundation","Native"]' || '["Foundation"]') }}"#;
    let strategy = job.strategy.as_ref().ok_or("Missing ASR strategy.")?;
    let matrix = strategy.matrix.as_ref().ok_or("Missing ASR matrix.")?;
    require(
        !job.has_continue_on_error()
            && strategy.fail_fast == Some(false)
            && matrix.len() == 1
            && matrix.get("profile").and_then(Value::as_str) == Some(PROFILES),
        "ASR must run all-feature checks and an independent production build on affected pushes.",
    )?;
    let [checkout, check, stage, upload] = job.steps.as_slice() else {
        return Err(
            "ASR must check out, check or build, then export only the production service.".into(),
        );
    };
    require(
        checkout.uses_prefix("actions/checkout@")
            && checkout.if_cond.is_none()
            && check.uses_exact("$/.github/actions/check-rust")
            && check.if_cond.is_none()
            && check.with.len() == 4
            && check.with_str("lane") == Some("asr")
            && check.with_str("affected") == Some("${{ needs.changes.outputs.packages }}")
            && check.with_str("profile") == Some("${{ matrix.profile }}")
            && check.with_str("build-only")
                == Some("${{ matrix.profile == 'Native' && 'true' || 'false' }}")
            && [stage, upload].iter().all(|step| {
                step.if_cond.as_ref().and_then(YamlScalar::as_str)
                    == Some("matrix.profile == 'Native'")
            })
            && stage.contains_in_run(
                "stage_release_lane.ps1') -Lane 'asr' -Executable 'bonsai-speech-asr.exe'",
            )
            && stage.contains_in_run("-Revision $env:GITHUB_SHA")
            && upload.uses_prefix("actions/upload-artifact@")
            && upload.with_str("name") == Some("release-build-asr")
            && upload.with_str("if-no-files-found") == Some("error"),
        "Only the Native ASR build may export the production service. All-feature checks must still run.",
    )
}

/// Verify Foundation orchestration, handoff, release, and lane contracts.
pub(in crate::command) fn verify_foundation_handoff(
    root: &Path,
    candidate_mode: bool,
) -> Result<()> {
    let workflow: Workflow = read_yaml(root, ".github/workflows/foundation.yml")?;
    let release: Workflow = read_yaml(root, ".github/workflows/release.yml")?;
    check_release_dispatch_workflow(&release)?;
    let check_rust: CompositeAction = read_yaml(root, ".github/actions/check-rust/action.yml")?;
    let use_tools: CompositeAction =
        read_yaml(root, ".github/actions/use-bonsai-tools/action.yml")?;
    let checks_mod = read_normalized(root, "tools/ci/src/checks/mod.rs")?;
    let impact_raw = read_normalized(root, ".github/ci/impact.json")?;
    let config: Value = serde_json::from_str(&impact_raw)
        .map_err(|error| format!("Invalid impact.json: {error}"))?;
    let jobs = &workflow.jobs;

    let has_model_acceptance = !candidate_mode
        || root.join("tools/ci/prepare_model_acceptance.ps1").is_file()
        || jobs.contains_key("model-acceptance-package");
    let has_model_acceptance_owner = !candidate_mode
        || workflow.dispatch_input("run_model_acceptance").is_some()
        || jobs.contains_key("model-acceptance-owner");
    let has_native_hosted_prepare = !root.join("tools/ci/prepare_model_acceptance.ps1").is_file();
    let has_daisyrose_checker = !candidate_mode
        || workflow
            .dispatch_input("prepare_daisyrose_checker")
            .is_some();
    let tools_package_script = "tools/ci/maintenance_tools_package.ps1";
    let has_shared_tools_package = !candidate_mode || root.join(tools_package_script).is_file();
    let config_foundation = config["workflows"]["foundation"]
        .as_object()
        .ok_or("impact.json missing workflows.foundation")?;
    let has_independent_tools_references =
        !candidate_mode || config_foundation.contains_key("tools-references");
    let has_independent_orchestration = !candidate_mode
        || jobs.contains_key("orchestration")
        || config_foundation.contains_key("orchestration");
    let reference_job = if has_independent_tools_references {
        "tools-references"
    } else {
        "checked-tools"
    };
    let receipt_revision_check = if has_shared_tools_package {
        "Revision = $env:GITHUB_SHA"
    } else {
        "$receipt.Revision -cne $env:GITHUB_SHA"
    };

    // 1. Planner guard
    let foundation_job = jobs.get("foundation").ok_or("missing foundation job")?;
    check_foundation_planner_guard(foundation_job)?;
    let mut explicit_false_guard = foundation_job.clone();
    explicit_false_guard.steps[0].continue_on_error = Some(YamlScalar::Bool(false));
    check_foundation_planner_guard(&explicit_false_guard)?;

    // 2. Consumers and checks overlap after source-bound CLI
    for name in [reference_job, "foundation-tests", "release-integration"] {
        assert_job_deps(jobs, name, &["changes", "tools-package"])?;
    }
    let mut planner_only = vec!["tools-package", "maintenance", "speech", "speech-tts"];
    if has_independent_tools_references {
        planner_only.push("checked-tools");
    }
    for name in planner_only {
        assert_job_deps(jobs, name, &["changes"])?;
    }
    let mut expected_foundation: Vec<String> = config_foundation.keys().cloned().collect();
    expected_foundation.push("changes".into());
    let expected_foundation_refs: Vec<&str> =
        expected_foundation.iter().map(String::as_str).collect();
    assert_job_deps(jobs, "foundation", &expected_foundation_refs)?;
    let mut all_jobs: BTreeSet<String> = expected_foundation.into_iter().collect();
    all_jobs.insert("foundation".into());
    all_jobs.insert("build-timings".into());
    if has_model_acceptance {
        all_jobs.insert("model-acceptance-package".into());
    }
    if has_model_acceptance_owner {
        all_jobs.insert("model-acceptance-owner".into());
    }
    if has_daisyrose_checker {
        all_jobs.insert("daisyrose-checker-package".into());
    }
    let actual_job_keys: BTreeSet<String> = jobs.keys().cloned().collect();
    require(
        actual_job_keys == all_jobs,
        format!("Foundation job inventory mismatch: {actual_job_keys:?} != {all_jobs:?}"),
    )?;
    require(is_acyclic(jobs), "Foundation workflow contains a cycle.")?;

    // 3. Lanes use policy and preserve affected or complete scope
    require(
        check_rust.runs.steps.iter().any(|step| {
            step.env.get("LANE_SCOPE")
                == Some(&YamlScalar::Str(
                    "${{ inputs.github-release == 'true' && 'release' || (inputs.build-timings != 'off' && 'complete' || 'affected') }}".into(),
                ))
                && step.contains_in_run("--lane-scope $env:LANE_SCOPE")
        }),
        "check-rust missing LANE_SCOPE selection.",
    )?;
    for name in [
        "broker",
        "maintenance",
        "tools-package",
        "checked-tools",
        "speech",
        "speech-tts",
    ] {
        let job = jobs.get(name).ok_or("missing lane job")?;
        require(
            job.steps.iter().any(|step| {
                step.uses_exact("$/.github/actions/check-rust")
                    && step.with_str("affected") == Some("${{ needs.changes.outputs.packages }}")
            }),
            format!("{name} missing check-rust `affected` input."),
        )?;
        require(
            !job.steps
                .iter()
                .any(|step| step.with.contains_key("packages")),
            format!("{name} must not pass legacy packages input."),
        )?;
    }
    let timings = jobs.get("build-timings").ok_or("missing build-timings")?;
    assert_job_deps(jobs, "build-timings", &[])?;
    require(
        !timings
            .steps
            .iter()
            .any(|step| step.with.contains_key("packages") || step.with.contains_key("affected")),
        "build-timings must not select package subsets.",
    )?;
    require(
        timings.steps.iter().any(|step| {
            step.uses_exact("$/.github/actions/check-rust")
                && step.with_str("lane") == Some("${{ inputs.timing_lane }}")
                && step.with_str("profile")
                    == Some("${{ inputs.timing_lane == 'asr' && 'Native' || 'Foundation' }}")
                && step.with_str("build-timings") == Some("${{ inputs.build_timings }}")
                && step.with_str("build-only") == Some("true")
        }),
        "build-timings check-rust inputs mismatch.",
    )?;

    // 4. CLI built before publication and fully checked independently
    let producer = jobs.get("tools-package").ok_or("missing tools-package")?;
    let build_idx = producer
        .steps
        .iter()
        .position(|step| step.uses_exact("$/.github/actions/check-rust"))
        .ok_or("tools-package missing check-rust")?;
    let stage_idx = producer
        .steps
        .iter()
        .position(|step| {
            step.name
                .as_deref()
                .is_some_and(|name| name.starts_with("Stage the source-bound maintenance CLI"))
        })
        .ok_or("tools-package missing stage step")?;
    require(
        build_idx < stage_idx,
        "tools-package must build before staging.",
    )?;
    let producer_check_rust = &producer.steps[build_idx];
    require(
        producer_check_rust.with_str("lane") == Some("tools")
            && producer_check_rust.with_str("build-only") == Some("true"),
        "tools-package check-rust must set lane: tools and build-only: 'true'.",
    )?;
    let producer_stage_run = producer.steps[stage_idx].run.as_deref().unwrap_or_default();
    for fragment in ["SchemaVersion = 3", "Revision = $env:GITHUB_SHA"] {
        require_contains(producer_stage_run, fragment, "tools-package")?;
    }
    require(
        producer.steps.iter().any(|step| {
            step.uses_prefix("actions/upload-artifact@")
                && step.with_str("name") == Some("bonsai-tools-windows-arm64-${{ github.sha }}")
        }),
        "tools-package missing bonsai-tools artifact upload.",
    )?;

    let checks = jobs.get("checked-tools").ok_or("missing checked-tools")?;
    let checks_step = checks
        .steps
        .iter()
        .find(|step| step.uses_exact("$/.github/actions/check-rust"))
        .ok_or("checked-tools missing check-rust")?;
    require(
        !checks
            .steps
            .iter()
            .any(|step| step.with.contains_key("build-only")),
        "checked-tools cannot be build-only.",
    )?;
    require(
        !checks.has_continue_on_error(),
        "checked-tools cannot allow continue-on-error.",
    )?;
    if has_independent_tools_references {
        require(
            checks_step.with_str("checks-only") == Some("true"),
            "checked-tools must set checks-only: 'true'.",
        )?;
        require(
            !checks
                .steps
                .iter()
                .any(|step| step.uses_exact("$/.github/actions/use-bonsai-tools")),
            "checked-tools must not download itself.",
        )?;
        require(
            !producer
                .steps
                .iter()
                .any(|step| step.with.contains_key("checks-only")),
            "tools-package must not use checks-only.",
        )?;
        for name in ["tools-package", "checked-tools", "tools-references"] {
            let job = jobs.get(name).ok_or("missing tools job")?;
            require(
                job.if_cond
                    == Some(YamlScalar::Str(
                        "needs.changes.outputs.tools == 'true'".into(),
                    )),
                format!("{name} missing tools gate."),
            )?;
            require(
                !job.has_continue_on_error(),
                format!("{name} cannot set continue-on-error."),
            )?;
            require(
                config_foundation.get(name).and_then(Value::as_str) == Some("tools"),
                format!("impact.json workflows.foundation.{name} must be tools."),
            )?;
        }
        let rust_check_step = check_rust
            .runs
            .steps
            .iter()
            .find(|step| step.env.contains_key("CHECKS_ONLY"))
            .ok_or("check-rust missing CHECKS_ONLY step.")?;
        require(
            rust_check_step.env.get("CHECKS_ONLY")
                == Some(&YamlScalar::Str("${{ inputs.checks-only }}".into())),
            "check-rust CHECKS_ONLY env mismatch.",
        )?;
        let checks_only_block = rust_check_step
            .run
            .as_deref()
            .unwrap_or_default()
            .split("if ($env:CHECKS_ONLY -ceq 'true') {")
            .nth(1)
            .and_then(|rest| rest.split("\n        } else {").next())
            .and_then(|rest| rest.split("\n} else {").next())
            .ok_or("check-rust missing checks-only branch.")?;
        require(
            checks_only_block
                .trim_end()
                .ends_with("$phaseArguments = @('--full-tests')"),
            "check-rust checks-only branch must select `--full-tests`.",
        )?;
    } else {
        require(
            checks
                .steps
                .iter()
                .any(|step| step.uses_exact("$/.github/actions/use-bonsai-tools")),
            "checked-tools missing use-bonsai-tools.",
        )?;
    }

    let consumer_steps: Vec<&Step> = use_tools
        .runs
        .steps
        .iter()
        .filter(|step| step.name.as_deref() == Some("Download the producer job's source-bound CLI"))
        .collect();
    require(
        consumer_steps.len() == 1,
        "Expected 1 download step in use-bonsai-tools.",
    )?;
    require(
        consumer_steps[0].with_str("name") == Some("bonsai-tools-windows-arm64-${{ github.sha }}"),
        "use-bonsai-tools artifact name mismatch.",
    )?;
    require(
        !consumer_steps[0].with.contains_key("run-id")
            && !consumer_steps[0].with.contains_key("github-token"),
        "use-bonsai-tools must stay bound to the same run.",
    )?;
    require(
        use_tools
            .runs
            .steps
            .iter()
            .any(|step| step.contains_in_run(receipt_revision_check)),
        "use-bonsai-tools missing receipt revision check.",
    )?;
    if has_shared_tools_package {
        require(
            producer.any_step_run_contains(tools_package_script)
                && producer.any_step_run_contains("Write-MaintenanceToolsPackage"),
            "tools-package must use maintenance_tools_package.ps1.",
        )?;
        require(
            use_tools
                .runs
                .steps
                .iter()
                .any(|step| step.contains_in_run(tools_package_script))
                && use_tools
                    .runs
                    .steps
                    .iter()
                    .any(|step| step.contains_in_run("Use-MaintenanceToolsPackage")),
            "use-bonsai-tools must use maintenance_tools_package.ps1.",
        )?;
    }

    // 5. Router, gate, and broker and speech lanes
    let broker = jobs.get("broker").ok_or("missing broker job")?;
    // Older immutable candidates ran checks and build in one job per lane.
    if !candidate_mode || broker.any_step_field_contains("matrix.mode") {
        assert_job_deps(jobs, "broker", &["changes"])?;
        check_broker_matrix(broker)?;
    }
    require(
        config_foundation["tools-package"] == "tools",
        "tools-package group",
    )?;
    require(
        config_foundation["checked-tools"] == "tools",
        "checked-tools group",
    )?;
    require(
        config_foundation["maintenance"] == "maintenance",
        "maintenance group",
    )?;
    require(
        config["groups"]["maintenance"]
            .get("groups")
            .and_then(Value::as_array)
            .is_none_or(|arr| !arr.iter().any(|v| v == "tools")),
        "maintenance must exclude tools group.",
    )?;
    let maint_exclude = config["groups"]["maintenance"]["exclude_packages"]
        .as_array()
        .ok_or("maintenance exclude_packages")?;
    require(
        maint_exclude.iter().any(|v| v == "bonsai-tools"),
        "maintenance must exclude bonsai-tools.",
    )?;
    let rust_lane_groups = config["groups"]["rust_lanes"]["groups"]
        .as_array()
        .ok_or("rust_lanes groups")?;
    require(
        rust_lane_groups.iter().any(|v| v == "tools"),
        "rust_lanes must include tools.",
    )?;
    let tools_groups: BTreeSet<&str> = config["groups"]["tools"]["groups"]
        .as_array()
        .ok_or("tools groups")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    require(
        tools_groups == ["integration", "release"].into(),
        "tools groups must equal {integration, release}.",
    )?;
    let maint = jobs.get("maintenance").ok_or("missing maintenance job")?;
    require(
        maint.steps.iter().any(|step| {
            step.uses_exact("$/.github/actions/check-rust")
                && step.with_str("checks-only") == Some("true")
        }),
        "maintenance missing checks-only: 'true'.",
    )?;
    for (job_name, lane) in [("speech", "asr"), ("speech-tts", "tts")] {
        let job = jobs.get(job_name).ok_or("missing speech job")?;
        let expected_if =
            format!("contains(fromJSON(needs.changes.outputs.speech_lanes), '{lane}')");
        require(
            job.if_cond
                .as_ref()
                .is_some_and(|cond| cond.contains(&expected_if)),
            format!("{job_name} missing `{expected_if}`."),
        )?;
        let primary_check_rust = job
            .steps
            .iter()
            .find(|step| step.uses_exact("$/.github/actions/check-rust"))
            .ok_or_else(|| format!("{job_name} missing primary check-rust step"))?;
        require(
            primary_check_rust.with_str("lane") == Some(lane),
            format!("{job_name} missing `lane: {lane}`."),
        )?;
        require(
            config_foundation[job_name] == format!("speech_{lane}"),
            format!("impact.json {job_name} mapping mismatch."),
        )?;
        require(
            !job.any_step_field_contains("bonsai-tools"),
            format!("{job_name} cannot contain `bonsai-tools`."),
        )?;
        if job_name == "speech-tts" {
            require(
                job.strategy.is_none(),
                format!("{job_name} cannot define `strategy`."),
            )?;
            for forbidden in ["build-only", "profile"] {
                require(
                    !job.steps
                        .iter()
                        .any(|step| step.with.contains_key(forbidden)),
                    format!("{job_name} cannot contain `{forbidden}`."),
                )?;
            }
        } else {
            check_asr_matrix(job)?;
        }
    }
    require(
        check_rust
            .runs
            .steps
            .iter()
            .any(|step| step.contains_in_run("'--full-tests', '--build'")),
        "check-rust missing `'--full-tests', '--build'`.",
    )?;
    for forbidden in ["speech-build", "native-speech", "NATIVE_SPEECH"] {
        require(
            !check_rust
                .runs
                .steps
                .iter()
                .any(|step| step.contains_in_text_fields(forbidden)),
            format!("check-rust cannot contain `{forbidden}`."),
        )?;
    }
    require_contains(&checks_mod, "--all-targets", "tools/ci/src/checks/mod.rs")?;

    // 6. Release ASR and planner caches
    let release_jobs = &release.jobs;
    let release_build = release_jobs
        .get("build")
        .ok_or("release missing build job")?;
    require(
        release_build.steps.iter().any(|step| {
            step.uses_exact("$/.github/actions/check-rust")
                && step.with_str("lane") == Some("${{ matrix.check_lane }}")
                && step.with_str("profile")
                    == Some("${{ matrix.lane == 'asr' && 'Native' || 'Foundation' }}")
                && step.with_str("github-release") == Some("true")
                && step.with_str("build-only") == Some("true")
        }),
        "release build check-rust inputs mismatch.",
    )?;
    require(
        !release_build
            .steps
            .iter()
            .any(|step| step.with.contains_key("packages") || step.with.contains_key("affected")),
        "release build must not select package subsets.",
    )?;
    require(
        !release_build.steps.iter().any(|step| {
            step.uses_exact("$/.github/actions/bonsai-tools")
                || step.uses_exact("$/.github/actions/use-bonsai-tools")
        }),
        "release build must not use bonsai-tools action.",
    )?;
    let validate_job = release_jobs
        .get("validate")
        .ok_or("release missing validate job")?;
    if has_shared_tools_package {
        for fragment in [
            tools_package_script,
            "Write-MaintenanceToolsPackage",
            "SchemaVersion = 3",
            "Revision = $env:RELEASE_REVISION",
        ] {
            require(
                release_build.any_step_run_contains(fragment),
                format!("release build tools package missing `{fragment}`."),
            )?;
        }
    }
    require(
        !use_tools.runs.steps.iter().any(|step| {
            step.continue_on_error.is_some()
                || step.with.contains_key("artifact-ids")
                || step.with.contains_key("run-id")
        }),
        "use-bonsai-tools cannot weaken artifact identity.",
    )?;

    let planner = jobs.get("changes").ok_or("missing changes job")?;
    let orchestration = if has_independent_orchestration {
        let orchestration = jobs
            .get("orchestration")
            .ok_or("missing orchestration job")?;
        assert_job_deps(jobs, "orchestration", &[])?;
        require(
            config_foundation["orchestration"] == true,
            "Foundation must require the orchestration job for every valid plan.",
        )?;
        require(
            orchestration.continue_on_error.is_none(),
            "The orchestration job cannot allow failure.",
        )?;
        require(
            planner.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("ubuntu-24.04-arm")
                && planner.any_step_run_contains("impact --workflow foundation.yml")
                && planner.steps.iter().any(|step| {
                    step.uses_prefix("actions/upload-artifact@")
                        && step.with_str("name") == Some("bonsai-ci-linux-arm64-${{ github.sha }}")
                }),
            "foundation changes job configuration mismatch.",
        )?;
        require(
            !planner.any_step_run_contains("cargo +nightly-2026-12-12 test"),
            "Foundation regressions must not delay the planner.",
        )?;
        check_planner_cache_workflows(root, planner, validate_job, candidate_mode)?;
        check_foundation_linux_cache(planner, "impact", "cargo +nightly-2026-12-12 run --locked")?;
        orchestration
    } else {
        planner
    };
    require(
        orchestration
            .runs_on
            .as_ref()
            .and_then(StringOrSeq::as_single)
            == Some("ubuntu-24.04-arm"),
        "foundation orchestration must run on ubuntu-24.04-arm.",
    )?;
    require(
        orchestration
            .steps
            .iter()
            .any(|step| step.id.as_deref() == Some("compiler")),
        "foundation orchestration missing compiler step.",
    )?;
    let orch_cache = orchestration
        .steps
        .iter()
        .find(|step| step.uses_prefix("actions/cache/restore@"))
        .ok_or("foundation orchestration missing cache restore step.")?;
    let orch_key = orch_cache.with_str("key").unwrap_or_default();
    for fragment in [
        "ci-tool-v4-${{ runner.os }}-${{ runner.arch }}-${{ steps.compiler.outputs.image-identity }}-${{ steps.compiler.outputs.compiler-identity }}",
        "'rust-toolchain.toml', '.cargo/**'",
        "'tools/bonsai/**'",
    ] {
        require_contains(orch_key, fragment, "foundation orchestration cache key")?;
    }
    require(
        orch_cache.with.contains_key("restore-keys")
            && orch_cache
                .with_str("path")
                .is_some_and(|paths| paths.contains("~/.cargo/registry/cache")),
        "foundation orchestration cache path/restore-keys mismatch.",
    )?;
    for fragment in [
        "cargo +nightly-2026-12-12 test --locked",
        "test_native_ci_cache.ps1",
        "test_tools_cache_inputs.ps1",
        "test_rust_toolchain.ps1",
        "cpu_evaluation::bundle::tests::",
    ] {
        require(
            orchestration.any_step_run_contains(fragment),
            format!("foundation orchestration regressions missing `{fragment}`."),
        )?;
    }
    require(
        !planner.any_step_field_contains("env.ImageOS")
            && !planner.any_step_field_contains("env.ImageVersion"),
        "Runner OS environment variables are not in GitHub expression env context unless exported.",
    )?;
    require(
        !planner.any_step_field_contains("run_device"),
        "Planner cannot run devices.",
    )?;
    check_foundation_linux_cache(
        orchestration,
        "ci-regressions",
        "cargo +nightly-2026-12-12 test --locked",
    )?;
    let bonsai_tools_inputs = config["package_inputs"]["bonsai-tools"]
        .as_array()
        .ok_or("package_inputs.bonsai-tools")?;
    require(
        bonsai_tools_inputs
            .iter()
            .any(|v| v == "tools/native-reference/reference_numerics.rs"),
        "package_inputs.bonsai-tools missing reference_numerics.rs.",
    )?;

    // 7. Tools references, Qwen runtime, Release codegen, timing & packages
    let ref_block = jobs.get(reference_job).ok_or("missing reference job")?;
    let step_title = "Check independent numerical references and static PE closure without models";
    let use_pos = ref_block
        .steps
        .iter()
        .position(|step| step.uses_exact("$/.github/actions/use-bonsai-tools"))
        .ok_or("reference job missing use-bonsai-tools")?;
    let step_pos = ref_block
        .steps
        .iter()
        .position(|step| step.name.as_deref() == Some(step_title))
        .ok_or("reference job missing PE step")?;
    require(
        use_pos < step_pos,
        "use-bonsai-tools must precede reference checks.",
    )?;
    require(
        !producer
            .steps
            .iter()
            .any(|step| step.name.as_deref() == Some(step_title)),
        "tools-package cannot run reference step.",
    )?;
    require(
        ref_block.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
        "tools-references must run on windows-11-arm.",
    )?;
    for fragment in [
        "Bonsai-CheckedTools/bonsai-reference-numerics.exe",
        "& $numeric self-check",
        "native-reference --json",
        "pe-closure --json",
        "Bonsai-CheckedTools/bonsai-tools.exe",
    ] {
        require(
            ref_block.any_step_run_contains(fragment),
            format!("tools-references missing `{fragment}`."),
        )?;
    }
    require(
        ref_block.steps[step_pos].if_cond.is_none(),
        "Reference check step cannot be conditional.",
    )?;

    let rel_int = jobs
        .get("release-integration")
        .ok_or("missing release-integration")?;
    let qwen_steps: Vec<&Step> = rel_int
        .steps
        .iter()
        .filter(|step| {
            step.name
                .as_deref()
                .is_some_and(|name| name.starts_with("Verify Qwen reference ARM64 runtime"))
        })
        .collect();
    require(qwen_steps.len() == 1, "Expected 1 Qwen verification step.")?;
    let qwen_run = qwen_steps[0].run.as_deref().unwrap_or_default();
    for fragment in [
        "provision --json (@{ operation = 'engine'; dataDirectory = $data }",
        "server-plan --json (@{ dataDirectory = $data; verification = 'runtime' }",
        "operation = 'runtime-server-plan'",
    ] {
        require_contains(qwen_run, fragment, "Qwen step")?;
    }
    require(
        qwen_steps[0].if_cond.is_none() && qwen_steps[0].continue_on_error.is_none(),
        "Qwen step cannot be conditional or continue-on-error.",
    )?;
    for forbidden in [
        "swift-assessment.lock",
        "swift-pq2-assessment",
        "useAbliterateLora",
        "useRepackedPtq1",
    ] {
        require(
            !rel_int.any_step_field_contains(forbidden),
            format!("release-integration cannot contain `{forbidden}`."),
        )?;
    }
    require(
        config["groups"]["release"]["paths"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|v| v == "config/runtime.lock.json")),
        "release group missing config/runtime.lock.json.",
    )?;

    require(
        !check_rust.inputs.contains_key("incremental"),
        "check-rust must not expose an incremental Release input.",
    )?;
    require(
        check_rust
            .runs
            .steps
            .iter()
            .any(|step| step.contains_in_run("$env:CARGO_INCREMENTAL = '0'")),
        "check-rust missing CARGO_INCREMENTAL = '0'.",
    )?;
    require(
        check_rust
            .runs
            .steps
            .iter()
            .any(|step| step.contains_in_run("$env:CARGO_PROFILE_RELEASE_INCREMENTAL = 'false'")),
        "check-rust missing non-incremental Release setting.",
    )?;
    require(
        !check_rust
            .runs
            .steps
            .iter()
            .any(|step| step.contains_in_run("$env:CARGO_PROFILE_RELEASE_INCREMENTAL = 'true'")),
        "check-rust cannot enable incremental Release.",
    )?;
    require(
        workflow.dispatch_input("incremental").is_none()
            && !jobs.values().any(|job| {
                job.steps
                    .iter()
                    .any(|step| step.with.contains_key("incremental"))
            }),
        "Foundation must use the production Release codegen profile.",
    )?;

    require(
        timings.if_cond.as_ref().is_some_and(|cond| {
            cond.contains("github.event_name == 'workflow_dispatch'")
                && cond.contains("github.ref == 'refs/heads/main'")
        }) && timings.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
        "timing dispatch condition or runner mismatch.",
    )?;
    let gate = if has_model_acceptance_owner {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.run_model_acceptance && !inputs.prepare_daisyrose_checker)"
    } else if has_daisyrose_checker {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.prepare_daisyrose_checker)"
    } else if has_model_acceptance {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance)"
    } else {
        "github.event_name != 'workflow_dispatch' || inputs.build_timings == 'off'"
    };
    require(
        planner.if_cond.as_ref().is_some_and(|c| c.contains(gate)),
        "changes dispatch gate mismatch.",
    )?;
    require(
        orchestration
            .if_cond
            .as_ref()
            .is_some_and(|c| c.contains(gate)),
        "orchestration dispatch gate mismatch.",
    )?;
    require(
        foundation_job
            .if_cond
            .as_ref()
            .is_some_and(|c| c.contains(gate)),
        "foundation dispatch gate mismatch.",
    )?;
    require(
        !foundation_job
            .dependencies()
            .iter()
            .any(|dep| dep == "build-timings"),
        "foundation cannot depend on build-timings.",
    )?;
    for fragment in [
        "inputs.build-timings != 'cold'",
        "Bonsai-Broker-Cold-",
        "steps.cargo-cache.outputs.cache-matched-key",
        "'--build-timings'",
    ] {
        require(
            check_rust
                .runs
                .steps
                .iter()
                .any(|step| step.contains_in_text_fields(fragment)),
            format!("check-rust timing cache missing `{fragment}`."),
        )?;
    }

    if !has_model_acceptance {
        require(
            !jobs.contains_key("model-acceptance-package"),
            "Unexpected model-acceptance-package job.",
        )?;
    } else {
        let package = jobs
            .get("model-acceptance-package")
            .ok_or("missing model-acceptance-package")?;
        let prepare_step = if has_native_hosted_prepare {
            "hosted-prepare"
        } else {
            "tools/ci/prepare_model_acceptance.ps1"
        };
        let dispatch_gate = if has_model_acceptance_owner {
            "inputs.build_timings == 'off' && (inputs.prepare_model_acceptance || inputs.run_model_acceptance)"
        } else {
            "inputs.build_timings == 'off' && inputs.prepare_model_acceptance"
        };
        require(
            package.if_cond.as_ref().is_some_and(|cond| {
                cond.contains("github.event_name == 'workflow_dispatch'")
                    && cond.contains("github.ref == 'refs/heads/main'")
                    && cond.contains(dispatch_gate)
            }),
            "model-acceptance-package dispatch gate mismatch.",
        )?;
        require(
            package.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
            "model-acceptance-package must run on windows-11-arm.",
        )?;
        for fragment in ["owner_shutdown_", "owned_broker_"] {
            require(
                package.any_step_field_contains(fragment),
                format!("model-acceptance-package missing `{fragment}`."),
            )?;
        }
        require(
            package.steps.iter().any(|step| {
                step.uses_prefix("actions/upload-artifact@")
                    && step.with_str("name")
                        == Some(
                            "native-acceptance-bin-${{ github.run_id }}-${{ github.run_attempt }}",
                        )
            }),
            "model-acceptance-package missing artifact upload.",
        )?;
        if has_model_acceptance_owner {
            check_model_acceptance_owner(&workflow, jobs, candidate_mode)?;
        }
        let check_pos = package
            .steps
            .iter()
            .position(|step| step.contains_in_run("--phase clippy --phase build"))
            .ok_or("missing clippy/build")?;
        let prep_pos = package
            .steps
            .iter()
            .position(|step| step.contains_in_run(prepare_step))
            .ok_or("missing prepare step")?;
        let upload_pos = package
            .steps
            .iter()
            .position(|step| step.uses_prefix("actions/upload-artifact@"))
            .ok_or("missing upload-artifact")?;
        require(
            check_pos < prep_pos && prep_pos < upload_pos,
            "model-acceptance-package step order invalid.",
        )?;
        require(
            package
                .runs_on
                .as_ref()
                .is_none_or(|runs_on| !runs_on.contains("self-hosted"))
                && !package.any_step_field_contains("self-hosted")
                && !package.has_continue_on_error(),
            "model-acceptance-package must stay hosted and fail-closed.",
        )?;
        require(
            !foundation_job
                .dependencies()
                .iter()
                .any(|dep| dep == "model-acceptance-package"),
            "foundation cannot depend on model-acceptance-package.",
        )?;
    }

    if has_daisyrose_checker {
        require(
            workflow
                .dispatch_input("prepare_daisyrose_checker")
                .is_some(),
            "prepare_daisyrose_checker input missing.",
        )?;
        let dr = jobs
            .get("daisyrose-checker-package")
            .ok_or("missing daisyrose-checker-package")?;
        let expected_if = if has_model_acceptance_owner {
            "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.run_model_acceptance && inputs.prepare_daisyrose_checker"
        } else {
            "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && inputs.prepare_daisyrose_checker"
        };
        require(
            dr.if_cond == Some(YamlScalar::Str(expected_if.into())),
            "daisyrose-checker-package condition mismatch.",
        )?;
        assert_job_deps(jobs, "daisyrose-checker-package", &[])?;
        require(
            dr.runs_on.as_ref().and_then(StringOrSeq::as_single) == Some("windows-11-arm"),
            "daisyrose-checker-package must run on windows-11-arm.",
        )?;
        require(
            dr.steps
                .iter()
                .any(|step| step.uses_exact("$/.github/actions/bonsai-tools")),
            "daisyrose-checker-package missing bonsai-tools action.",
        )?;
        require(
            dr.steps.iter().any(|step| {
                step.contains_in_run("build-tools --json")
                    && step.contains_in_run("operation = 'ptq1-capture'")
            }),
            "daisyrose-checker-package missing ptq1-capture build step.",
        )?;
        require(
            dr.steps.iter().any(|step| {
                step.uses_prefix("actions/upload-artifact@")
                    && step.with_str("name")
                        == Some("daisyrose-checker-${{ github.run_id }}-${{ github.run_attempt }}")
                    && step.with_str("path").is_some_and(|paths| {
                        paths.contains("/DaisyRose-Checker/swift_model_check.exe")
                            && paths.contains("/DaisyRose-Checker/capture-tools.json")
                    })
            }),
            "daisyrose-checker-package missing checker artifact upload.",
        )?;
        require(
            dr.steps.iter().any(|step| {
                step.uses_prefix("actions/upload-artifact@")
                    && step
                        .with_str("path")
                        .is_some_and(|paths| paths.contains("/build-receipt.json"))
            }),
            "daisyrose-checker-package missing build-receipt.json upload.",
        )?;
        check_daisyrose_helper_upload(&workflow, dr, candidate_mode)?;
        require(
            !foundation_job
                .dependencies()
                .iter()
                .any(|dep| dep == "daisyrose-checker-package"),
            "foundation cannot depend on daisyrose-checker-package.",
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_concurrency_contracts_pass_and_reject_mutations() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_device_concurrency(&root)?;

        let sandbox_raw = read_normalized(&root, ".github/workflows/sandbox-qualification.yml")?;
        let unguarded_group = sandbox_raw.replacen(
            "  group: ${{ inputs.target == 'snapdragon' && 'swift-lora-snapdragon' || 'sandbox-qualification-hosted-arm64' }}",
            "  group: swift-lora-snapdragon",
            1,
        );
        assert_ne!(sandbox_raw, unguarded_group);
        let unguarded_workflow: Workflow = parse_yaml(&unguarded_group, "unguarded sandbox")?;
        assert!(check_sandbox_workflow(&unguarded_workflow).is_err());

        let cancelable = sandbox_raw.replacen(
            "  cancel-in-progress: false",
            "  cancel-in-progress: true",
            1,
        );
        assert_ne!(sandbox_raw, cancelable);
        let cancelable_workflow: Workflow = parse_yaml(&cancelable, "cancelable sandbox")?;
        assert!(check_sandbox_workflow(&cancelable_workflow).is_err());

        let duplicate_keys = format!("{sandbox_raw}\nname: duplicate\n");
        assert!(parse_yaml::<Workflow>(&duplicate_keys, "duplicate keys").is_err());
        Ok(())
    }

    #[test]
    fn hexagon_handoff_contracts_pass_and_reject_cycles_or_missing_policy() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_hexagon_handoff(&root)?;

        let raw = read_normalized(&root, ".github/workflows/hexagon-qualification.yml")?;
        let mut workflow: Workflow = parse_yaml(&raw, "hexagon-qualification.yml")?;
        assert!(is_acyclic(&workflow.jobs));
        workflow.jobs.remove("checked-policy");
        assert!(!is_acyclic(&workflow.jobs));

        let cyclic_raw = raw.replacen(
            "  checked-policy:\n",
            "  checked-policy:\n    needs: controls\n",
            1,
        );
        assert_ne!(raw, cyclic_raw);
        let cyclic: Workflow = parse_yaml(&cyclic_raw, "cyclic hexagon")?;
        assert!(!is_acyclic(&cyclic.jobs));
        Ok(())
    }

    #[test]
    fn release_dispatch_contracts_pass_and_reject_mutations() -> Result<()> {
        let root = crate::command::test_workspace_root();
        let raw = read_normalized(&root, ".github/workflows/release.yml")?;
        let workflow: Workflow = parse_yaml(&raw, "release.yml")?;
        check_release_dispatch_workflow(&workflow)?;

        for (old, new) in [
            (
                "on:\n  workflow_dispatch:",
                "on:\n  push:\n  workflow_dispatch:",
            ),
            (
                "on:\n  workflow_dispatch:",
                "on:\n  workflow_run:\n    workflows: [Foundation]\n    types: [completed]\n  workflow_dispatch:",
            ),
            (
                "on:\n  workflow_dispatch:",
                "on:\n  pull_request:\n  workflow_dispatch:",
            ),
            ("required: true", "required: false"),
            ("        required: true\n", ""),
            ("type: string", "type: boolean"),
            ("type: boolean", "type: string"),
            ("default: true", "default: false"),
            ("default: true", "default: 'true'"),
            (
                "        type: string\n",
                "        type: string\n        default: ''\n",
            ),
            (
                "run-name: Windows ARM64 release ${{ inputs.tag }}",
                "run-name: Windows ARM64 release ${{ github.sha }}",
            ),
            (
                "group: windows-release-${{ inputs.tag }}",
                "group: windows-release-${{ github.sha }}",
            ),
            ("cancel-in-progress: false", "cancel-in-progress: true"),
            ("  validate:\n", "  validate:\n    if: false\n"),
            (
                "        id: target\n",
                "        id: target\n        if: false\n",
            ),
            (
                "        id: release\n",
                "        id: release\n        continue-on-error: true\n",
            ),
            (
                "        uses: $/.github/actions/planner-cache",
                "        if: steps.commit_gate.outputs.eligible == 'true'\n        uses: $/.github/actions/planner-cache",
            ),
            (
                "EXPECTED_REVISION: ${{ inputs.expected_revision }}",
                "EXPECTED_REVISION: ${{ github.sha }}",
            ),
            ("$env:GITHUB_SHA -cne $env:EXPECTED_REVISION", "$false"),
            ("$mainRevision[0] -cne $env:EXPECTED_REVISION", "$false"),
            ("$env:GITHUB_EVENT_NAME -cne 'workflow_dispatch'", "$false"),
            ("throw 'Release tag must", "Write-Host 'Release tag must"),
            (
                "throw \"Release prerequisites failed: $prereqsRaw\"",
                "return",
            ),
            (
                "throw \"Release validation failed: $identityRaw\"",
                "return",
            ),
            (
                "--tag $env:RELEASE_TAG --expected-revision",
                "--expected-revision",
            ),
            (
                "          $prereqsRaw =",
                "          if ($true) { exit 0 }\n          $prereqsRaw =",
            ),
            (
                "      reuse_foundation_builds: ${{ steps.release.outputs.reuse_foundation_builds }}",
                "      reuse_foundation_builds: ${{ steps.release.outputs.reuse_foundation_builds }}\n      should_release: ${{ steps.release.outputs.should_release }}",
            ),
            (RELEASE_BUILD_CONDITION, "false"),
            (
                "        run-id: ${{ needs.validate.outputs.foundation_run_id }}",
                "        run-id: ${{ github.run_id }}",
            ),
            (
                "        if: fromJSON(needs.validate.outputs.prerequisites).foundation_build_ids != ''",
                "        if: true",
            ),
            (".fallback_builds }}", ".foundation_build_ids }}"),
            (".foundation_build_ids }}", ".foundation_tools_id }}"),
            (".foundation_directory }}", ".fallback_directory }}"),
            (".fallback_pattern }}", ".foundation_directory }}"),
            (".foundation_tools_id == ''", ".foundation_tools_id != ''"),
            (" --expected-json $env:EXPECTED_PREREQUISITES", ""),
            (
                "EXPECTED_PREREQUISITES: ${{ needs.validate.outputs.prerequisites }}",
                "EXPECTED_PREREQUISITES: ''",
            ),
            (
                RELEASE_PACKAGE_CONDITION,
                "${{ always() && needs.validate.result == 'success' }}",
            ),
            (
                RELEASE_PUBLISH_CONDITION,
                "${{ always() && needs.validate.result == 'success' }}",
            ),
            (
                "        RELEASE_PRERELEASE: ${{ inputs.prerelease }}",
                "        RELEASE_PRERELEASE: true",
            ),
            (
                "& $env:BONSAI_CI_PATH release-prerequisites --revision $env:RELEASE_REVISION",
                "Write-Host 'Skipped prerequisites'",
            ),
        ] {
            let mutated_raw = raw.replace(old, new);
            assert_ne!(mutated_raw, raw, "mutation had no effect for {old}");
            assert!(
                parse_yaml::<Workflow>(&mutated_raw, "mutated release")
                    .and_then(|mutated| check_release_dispatch_workflow(&mutated))
                    .is_err(),
                "release contract accepted mutation of {old}"
            );
        }
        // Required flags and string inputs must each be checked independently.
        for name in ["tag", "expected_revision", "prerelease"] {
            let mut mutated = workflow.clone();
            let input = mutated
                .on
                .as_mut()
                .and_then(|triggers| triggers.workflow_dispatch.as_mut())
                .and_then(|dispatch| dispatch.inputs.get_mut(name))
                .ok_or("Release test fixture missing required dispatch input.")?;
            input.required = None;
            assert!(check_release_dispatch_workflow(&mutated).is_err());
        }
        Ok(())
    }

    #[test]
    fn foundation_broker_matrix_rejects_lost_checks_or_mixed_exports() -> Result<()> {
        let root = crate::command::test_workspace_root();
        let raw = read_normalized(&root, ".github/workflows/foundation.yml")?;
        for (old, new) in [
            ("mode: [checks, build]", "mode: [build]"),
            ("- lane: core", "- lane: ui"),
            ("fail-fast: false", "fail-fast: true"),
            ("matrix.mode == 'checks'", "false"),
            ("matrix.mode == 'build' && 'true'", "true && 'true'"),
            ("matrix.mode == 'build' && contains(", "contains("),
            (
                "name: release-build-${{ matrix.lane }}",
                "name: release-build-ui",
            ),
        ] {
            let mutated = raw.replace(old, new);
            assert_ne!(mutated, raw, "mutation had no effect for {old}");
            let workflow: Workflow = parse_yaml(&mutated, "mutated broker matrix")?;
            assert!(
                check_broker_matrix(&workflow.jobs["broker"]).is_err(),
                "{old}"
            );
        }
        Ok(())
    }

    #[test]
    fn foundation_asr_matrix_rejects_lost_checks_or_mixed_exports() -> Result<()> {
        let root = crate::command::test_workspace_root();
        let raw = read_normalized(&root, ".github/workflows/foundation.yml")?;
        for (old, new) in [
            (r#"["Foundation","Native"]"#, r#"["Native"]"#),
            ("fail-fast: false", "fail-fast: true"),
            (
                "          profile: ${{ matrix.profile }}",
                "          profile: Native",
            ),
            ("matrix.profile == 'Native' && 'true'", "true && 'true'"),
            ("if: matrix.profile == 'Native'", "if: true"),
            ("name: release-build-asr", "name: release-build-tts"),
        ] {
            let mutated = raw.replace(old, new);
            assert_ne!(mutated, raw, "mutation had no effect for {old}");
            let workflow: Workflow = parse_yaml(&mutated, "mutated ASR matrix")?;
            assert!(check_asr_matrix(&workflow.jobs["speech"]).is_err(), "{old}");
        }
        Ok(())
    }

    #[test]
    fn foundation_handoff_and_cache_guards_pass_and_reject_mutations() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_foundation_handoff(&root, false)?;
        verify_foundation_handoff(&root, true)?;

        let raw = read_normalized(&root, ".github/workflows/foundation.yml")?;
        let workflow: Workflow = parse_yaml(&raw, "foundation.yml")?;
        let release: Workflow = read_yaml(&root, ".github/workflows/release.yml")?;
        for (original, replacement) in [
            ("--profile ci-planner", "--profile dev"),
            ("ci-planner/bonsai-ci", "debug/bonsai-ci"),
        ] {
            let mutated: Workflow = parse_yaml(&raw.replace(original, replacement), "planner")?;
            assert!(
                check_planner_cache_workflows(
                    &root,
                    &mutated.jobs["changes"],
                    &release.jobs["validate"],
                    false
                )
                .is_err()
            );
            let release_raw = read_normalized(&root, ".github/workflows/release.yml")?;
            let mutated: Workflow =
                parse_yaml(&release_raw.replace(original, replacement), "validate")?;
            assert!(
                check_planner_cache_workflows(
                    &root,
                    &workflow.jobs["changes"],
                    &mutated.jobs["validate"],
                    false
                )
                .is_err()
            );
        }
        for (old, new) in [
            ("needs: model-acceptance-package", "needs: changes"),
            (
                "native-acceptance-${{ github.run_id }}",
                "swift-bonsai-snapdragon",
            ),
            (
                "native-acceptance-bin-${{ github.run_id }}-${{ github.run_attempt }}",
                "native-acceptance-bin-${{ github.run_id }}-1",
            ),
            ("BONSAI_NATIVE_JOB_STARTED_TICK=", "OWNER_RESTARTED_TICK="),
            ("&& inputs.run_model_acceptance", "&& true"),
            (
                "needs.model-acceptance-package.outputs.owner-profile",
                "inputs.model_acceptance_profile",
            ),
        ] {
            let mutated_raw = raw.replace(old, new);
            assert_ne!(mutated_raw, raw, "mutation had no effect for {old}");
            let mutated: Workflow = parse_yaml(&mutated_raw, "mutated foundation")?;
            assert!(check_model_acceptance_owner(&mutated, &mutated.jobs, false).is_err());
        }

        let wrong_default_raw = raw.replace(
            "default: bonsai25-pq2-no-adapter-row4",
            "default: bonsai25-ptq1-no-adapter-row4",
        );
        assert_ne!(wrong_default_raw, raw);
        let wrong_default: Workflow = parse_yaml(&wrong_default_raw, "wrong default")?;
        assert!(check_model_acceptance_owner(&wrong_default, &wrong_default.jobs, false).is_err());

        let missing_daisyrose_raw = raw.replace(", bonsai25-pq2-daisyrose-row4", "");
        assert_ne!(missing_daisyrose_raw, raw);
        let missing_daisyrose: Workflow =
            parse_yaml(&missing_daisyrose_raw, "missing daisyrose option")?;
        assert!(
            check_model_acceptance_owner(&missing_daisyrose, &missing_daisyrose.jobs, false)
                .is_err()
        );
        assert!(
            check_model_acceptance_owner(&missing_daisyrose, &missing_daisyrose.jobs, true)
                .is_err()
        );

        let missing_admission_raw = raw.replace("'bonsai25-pq2-daisyrose-row4' {", "'unknown' {");
        assert_ne!(missing_admission_raw, raw);
        let missing_admission: Workflow =
            parse_yaml(&missing_admission_raw, "missing daisyrose admission")?;
        assert!(
            check_model_acceptance_owner(&missing_admission, &missing_admission.jobs, true)
                .is_err()
        );

        let prior_raw = missing_daisyrose_raw
            .lines()
            .filter(|line| !line.contains("'bonsai25-pq2-daisyrose-row4' {"))
            .collect::<Vec<_>>()
            .join("\n");
        let prior_workflow: Workflow = parse_yaml(&prior_raw, "prior foundation")?;
        assert!(check_model_acceptance_owner(&prior_workflow, &prior_workflow.jobs, true).is_ok());

        let helper_title = format!("      - name: {DAISYROSE_HELPER_STEP}");
        let disabled_helper_raw =
            raw.replace(&helper_title, &format!("{helper_title}\n        if: false"));
        assert_ne!(disabled_helper_raw, raw);
        let disabled_helper: Workflow = parse_yaml(&disabled_helper_raw, "disabled helper")?;
        assert!(
            check_daisyrose_helper_upload(
                &disabled_helper,
                &disabled_helper.jobs["daisyrose-checker-package"],
                true,
            )
            .is_err()
        );

        let (before_helper, rest) = raw
            .split_once(&helper_title)
            .ok_or("Missing helper upload.")?;
        let (_, after_helper) = rest
            .split_once("\n      - ")
            .ok_or("Missing checker receipt upload.")?;
        let missing_helper_raw = format!("{before_helper}      - {after_helper}");
        let missing_helper: Workflow = parse_yaml(&missing_helper_raw, "missing helper")?;
        assert!(
            check_daisyrose_helper_upload(
                &missing_helper,
                &missing_helper.jobs["daisyrose-checker-package"],
                true,
            )
            .is_err()
        );
        assert!(
            check_daisyrose_helper_upload(
                &prior_workflow,
                &missing_helper.jobs["daisyrose-checker-package"],
                true,
            )
            .is_ok()
        );

        let unexpected_default_raw = raw.replace(
            "default { throw 'Select a supported Bonsai 2.5 owner profile.' }",
            "default { 'Unexpected workload' }",
        );
        assert_ne!(unexpected_default_raw, raw);
        let unexpected_default: Workflow =
            parse_yaml(&unexpected_default_raw, "unexpected default branch")?;
        assert!(
            check_model_acceptance_owner(&unexpected_default, &unexpected_default.jobs, false)
                .is_err()
        );

        let guard_step_needle = "      - name: Reject an unsuccessful Foundation planner\n";
        let checkout_needle = "      - uses: actions/checkout@";
        let (before_guard, from_guard) = raw
            .split_once(guard_step_needle)
            .ok_or("Missing foundation planner guard.")?;
        let (_, from_checkout) = from_guard
            .split_once(checkout_needle)
            .ok_or("Missing foundation checkout step.")?;
        let missing_guard_raw = format!("{before_guard}{checkout_needle}{from_checkout}");
        assert_ne!(missing_guard_raw, raw);
        let missing_guard: Workflow = parse_yaml(&missing_guard_raw, "missing planner guard")?;
        assert!(check_foundation_planner_guard(&missing_guard.jobs["foundation"]).is_err());

        let wrong_guard_cond_raw = raw.replacen(
            "needs.changes.result != 'success'",
            "needs.changes.result == 'failure'",
            1,
        );
        assert_ne!(wrong_guard_cond_raw, raw);
        let wrong_guard_cond: Workflow =
            parse_yaml(&wrong_guard_cond_raw, "wrong guard condition")?;
        assert!(check_foundation_planner_guard(&wrong_guard_cond.jobs["foundation"]).is_err());

        let non_throwing_guard_raw = raw.replacen(
            "          throw \"Foundation planner",
            "          Write-Output \"Foundation planner",
            1,
        );
        assert_ne!(non_throwing_guard_raw, raw);
        let non_throwing_guard: Workflow =
            parse_yaml(&non_throwing_guard_raw, "non-throwing guard")?;
        assert!(check_foundation_planner_guard(&non_throwing_guard.jobs["foundation"]).is_err());

        let guard_anchor = "        if: needs.changes.result != 'success'\n        shell: pwsh";
        let explicit_false_raw = raw.replacen(
            guard_anchor,
            "        if: needs.changes.result != 'success'\n        continue-on-error: false\n        shell: pwsh",
            1,
        );
        assert_ne!(explicit_false_raw, raw);
        let explicit_false: Workflow = parse_yaml(&explicit_false_raw, "explicit false guard")?;
        check_foundation_planner_guard(&explicit_false.jobs["foundation"])?;

        for value in ["true", "\"${{ false }}\"", "${{ false }}"] {
            let mutated_raw = raw.replacen(
                guard_anchor,
                &format!(
                    "        if: needs.changes.result != 'success'\n        continue-on-error: {value}\n        shell: pwsh"
                ),
                1,
            );
            assert_ne!(mutated_raw, raw);
            let mutated: Workflow = parse_yaml(&mutated_raw, "continue-on-error mutation")?;
            assert!(check_foundation_planner_guard(&mutated.jobs["foundation"]).is_err());
        }

        for (job, step, command) in [
            (
                "changes",
                "impact",
                "cargo +nightly-2026-12-12 run --locked",
            ),
            (
                "orchestration",
                "ci-regressions",
                "cargo +nightly-2026-12-12 test --locked",
            ),
        ] {
            for (old, new) in [
                ("!cancelled()", "always()"),
                ("steps.cargo-cache.outputs.cache-hit != 'true'", "true"),
                ("steps.cargo-cache.outcome == 'success'", "true"),
                (
                    "        continue-on-error: true",
                    "        continue-on-error: false",
                ),
            ] {
                let mutated_raw = raw.replace(old, new);
                assert_ne!(mutated_raw, raw, "mutation had no effect for {old}");
                let mutated: Workflow = parse_yaml(&mutated_raw, "mutated linux cache")?;
                assert!(check_foundation_linux_cache(&mutated.jobs[job], step, command).is_err());
            }
            let mutated_raw = raw.replace(
                &format!("steps.{step}.outcome == 'failure'"),
                &format!("steps.{step}.outcome == 'skipped'"),
            );
            assert_ne!(mutated_raw, raw);
            let mutated: Workflow = parse_yaml(&mutated_raw, "mutated linux cache outcome")?;
            assert!(check_foundation_linux_cache(&mutated.jobs[job], step, command).is_err());
        }

        let mut removed = workflow.clone();
        removed.jobs.remove("tools-package");
        assert!(!is_acyclic(&removed.jobs));
        let cyclic_raw = raw.replacen(
            "    if: needs.changes.outputs.tools == 'true'\n    needs: changes",
            "    if: needs.changes.outputs.tools == 'true'\n    needs: tools-references",
            1,
        );
        assert_ne!(cyclic_raw, raw);
        let cyclic: Workflow = parse_yaml(&cyclic_raw, "cyclic foundation")?;
        assert!(!is_acyclic(&cyclic.jobs));
        Ok(())
    }

    #[test]
    fn ci_bootstrap_and_source_checks_contracts_pass_and_reject_mutations() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_ci_bootstrap_codegen(&root)?;
        verify_source_checks_workflow(&root)?;

        let ci_tool_raw = read_normalized(&root, ".github/actions/ci-tool/action.yml")?;
        let escaped_raw = ci_tool_raw.replacen(
            "CARGO_PROFILE_RELEASE_OPT_LEVEL: '0'",
            "CARGO_PROFILE_RELEASE_OPT_LEVEL: '3'",
            1,
        );
        assert_ne!(ci_tool_raw, escaped_raw);
        let escaped: CompositeAction = parse_yaml(&escaped_raw, "escaped ci-tool")?;
        assert!(check_ci_bootstrap_action(&escaped).is_err());

        let source_checks_raw = read_normalized(&root, ".github/workflows/source-checks.yml")?;
        let foundation_raw = read_normalized(&root, ".github/workflows/foundation.yml")?;
        let source_checks: Workflow = parse_yaml(&source_checks_raw, "source-checks.yml")?;
        let foundation: Workflow = parse_yaml(&foundation_raw, "foundation.yml")?;

        let filtered_raw = foundation_raw.replacen(
            "  push:\n    branches: [main]\n",
            "  push:\n    branches: [main]\n    paths: ['src/**']\n",
            1,
        );
        assert_ne!(filtered_raw, foundation_raw);
        let filtered: Workflow = parse_yaml(&filtered_raw, "filtered foundation")?;
        assert!(check_source_checks_files(&source_checks, &filtered).is_err());

        let exit_zero_raw = source_checks_raw.replace("          exit 1", "          exit 0");
        assert_ne!(exit_zero_raw, source_checks_raw);
        let exit_zero: Workflow = parse_yaml(&exit_zero_raw, "exit zero source-checks")?;
        assert!(check_source_checks_files(&exit_zero, &foundation).is_err());

        for token in [
            "/tools/native-reference/zwz2-tokenizer/Cargo.lock",
            "'tools/native-reference/zwz2-tokenizer/Cargo.lock'",
            "$AUDIT_ROOT/tools/native-reference/zwz2-tokenizer/Cargo.lock",
        ] {
            let changed = source_checks_raw.replacen(token, "omitted", 1);
            assert_ne!(changed, source_checks_raw);
            let omitted: Workflow = parse_yaml(&changed, "missing tokenizer audit input")?;
            assert!(
                check_source_checks_files(&omitted, &foundation).is_err(),
                "{token}"
            );
        }
        Ok(())
    }
}
