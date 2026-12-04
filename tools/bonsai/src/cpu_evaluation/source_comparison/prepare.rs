//! Produce a short-request preparation from independently reviewed, prebuilt arms.

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{Seek as _, SeekFrom},
    path::{Path, PathBuf},
    time::Duration,
};

use crate::{
    Result, bounded_input,
    cpu_evaluation::comparison_messages,
    fs_guard::TempDirGuard,
    identity::{Hasher, hash_reader_checked, is_lower_hex, sha256},
};

use super::{
    Build, CONTROLS, CURRENT_MODEL, FEATURES, INPUTS, PHASES, Preparation, SCHEDULE, STATE_CONTROL,
    TARGET, build_identity, canonical_command, json_bytes, member, named_build, preparation, read,
    require,
};
use serde::Deserialize;
use serde_json::{Value, json};

const FILE_LIMIT: u64 = 67_108_864;
const EVALUATOR_LIMIT: u64 = 268_435_456;
const CHECKED_BUILD_LIMIT: u64 = 4 * 1024 * 1024;
const COLLECTOR_PATHS: [&str; 3] = [
    "examples/cpu_candidate_check.rs",
    "examples/cpu_bundle_check/collector.rs",
    "examples/cpu_bundle_check/candidate_tests.rs",
];
const REVIEWED_COLLECTORS: [(&str, [&str; COLLECTOR_PATHS.len()]); 4] = [
    (
        "e065309cde711e9037a23ec30e3f6fa8cb712357",
        [
            "1da5d162c9c2b11ac10b9d2cefde952622186aee",
            "69437afdfcb7037abc22b7fcecc7a00e63c1f98a",
            "15a98973c81413e3950538f7d7903899e28d0328",
        ],
    ),
    (
        "3121b2dd437bc037cdd8dde10d8d67a00622efab",
        [
            "6da322f4bf5edcab806b82c0f10868de199b30c4",
            "a86dc5b8b94e453b4bc02564f33e1b030e61e874",
            "bab5b4b07327276c88733f0f0be4a5603f5e71e1",
        ],
    ),
    (
        "6bcdc5253e5dfbae6c6fab61c18f1710577d8f7b",
        [
            "22626db51f0fb61eff0ade32f299a6a4a93df539",
            "1a6bbb9e567fa70343508990d1fc3b4a7d916400",
            "9e9ddf7a9c0bc8e0d4847c65a0279efb7ca73bd8",
        ],
    ),
    (
        "77ce1af2c615db49ca4a657ea325c805b83647cf",
        [
            "22626db51f0fb61eff0ade32f299a6a4a93df539",
            "de3941edd4397ee45be1e0abf718673ad171d116",
            "9e9ddf7a9c0bc8e0d4847c65a0279efb7ca73bd8",
        ],
    ),
];

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PrepareRequest {
    operation: String,
    runner_root: PathBuf,
    runner_revision: String,
    device_model: String,
    profile: Value,
    baseline: ArmInput,
    candidate: ArmInput,
    rustc_path: PathBuf,
    cargo_path: PathBuf,
    output_directory: PathBuf,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlanRequest {
    operation: String,
    source_root: PathBuf,
    source_revision: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ArmInput {
    source_root: PathBuf,
    executable_path: PathBuf,
    checked_build_path: PathBuf,
    checked_build_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckedBuild {
    schema_version: u64,
    kind: String,
    model_sha256: String,
    adapter_sha256: Value,
    build: Value,
}

struct SourceInputs {
    toolchain: String,
    inputs: BTreeMap<String, String>,
    helper_source_sha256: BTreeMap<String, String>,
    reviewed_collector_revision: &'static str,
}

fn checked_build(bytes: &[u8]) -> Result<CheckedBuild> {
    let value = json_bytes(bytes)?;
    require(
        value.is_object() && named_build(&value["build"]),
        "Checked build witness, build and check records must be JSON objects.",
    )?;
    let witness: CheckedBuild = serde_json::from_value(value).map_err(|error| error.to_string())?;
    require(
        witness.schema_version == 1
            && witness.kind == "prism-cpu-source-comparison-checked-build"
            && witness.model_sha256 == CURRENT_MODEL
            && witness.adapter_sha256.is_null(),
        "Checked build must bind the Bonsai 2.5 workload without an adapter.",
    )?;
    Ok(witness)
}

fn git(root: &Path, arguments: &[&str]) -> Result<String> {
    let mut args = vec![
        OsString::from("-c"),
        format!(
            "safe.directory={}",
            root.to_string_lossy().replace('\\', "/")
        )
        .into(),
        "-C".into(),
        root.to_string_lossy().into_owned().into(),
    ];
    args.extend(arguments.iter().copied().map(OsString::from));
    let working = std::env::temp_dir();
    let scratch = working.join(format!("cpu-command-{}", crate::startup_process::unique()));
    fs::create_dir(&scratch).map_err(|error| error.to_string())?;
    let scratch = TempDirGuard::new(scratch);
    let executable = OsStr::new(if cfg!(windows) { "git.exe" } else { "git" });
    let output = crate::startup_process::run_strict(
        executable,
        &args,
        &working,
        &BTreeMap::new(),
        Duration::from_secs(3600),
        &scratch.join("command.log"),
    )?;
    if output.code != 0 {
        let tail = |stream: &str| {
            let start = stream
                .char_indices()
                .rev()
                .nth(5999)
                .map_or(0, |(index, _)| index);
            stream[start..].to_owned()
        };
        return Err(format!(
            "Preparation command failed ({}): {} {}",
            output.code,
            tail(&output.stdout),
            tail(&output.stderr),
        )
        .into());
    }
    Ok(output.stdout.trim().into())
}

fn clean_source(root: &Path, revision: &str) -> Result<()> {
    bounded_input::validate_plain_absolute(root)?;
    require(
        root.is_dir() && is_lower_hex(revision, 40),
        "Missing source checkout or exact Git revision.",
    )?;
    require(
        git(root, &["rev-parse", "--show-prefix"])?.is_empty()
            && git(root, &["rev-parse", "HEAD"])? == revision
            && git(
                root,
                &[
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                    "--ignore-submodules=none",
                ],
            )?
            .is_empty()
            && git(root, &["ls-files", "-v", "-z"])?
                .split_terminator('\0')
                .all(|entry| entry.starts_with("H ")),
        "Source requires the exact clean worktree root with all tracked files in scope.",
    )
}

fn file_hash(path: &Path, limit: u64, arm64: bool) -> Result<(u64, String)> {
    let mut file = bounded_input::open_plain_regular_file(path)?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    require(length <= limit, "Build input exceeds its byte bound.")?;
    if arm64 {
        crate::startup_cache::assert_arm64_file(&mut file, length)?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| error.to_string())?;
    }
    hash_reader_checked(&mut file, Some(length), None, &mut || Ok(()))
}

fn helper_hash(root: &Path, revision: &str, directory: &str) -> Result<String> {
    let inventory = git(
        root,
        &[
            "ls-tree",
            "-r",
            "-z",
            "--format=%(objectmode) %(path)",
            revision,
            "--",
            directory,
        ],
    )?;
    require(
        inventory.ends_with('\0'),
        "Missing complete tracked helper inventory.",
    )?;
    let mut hash = Hasher::new()?;
    let prefix = format!("{directory}/");
    for entry in inventory.split_terminator('\0') {
        let (mode, name) = entry.split_once(' ').ok_or("Invalid helper tree entry.")?;
        require(
            matches!(mode, "100644" | "100755") && name.starts_with(&prefix),
            "Helper tree must contain only tracked ordinary files.",
        )?;
        let (_, sha256) = file_hash(&member(root, name)?, FILE_LIMIT, false)?;
        // Track names and executable modes together with fixed-width byte digests.
        for part in [mode, name, &sha256] {
            hash.update(part.as_bytes())?;
            hash.update(b"\0")?;
        }
    }
    hash.finalize_hex()
}

fn source_manifest(root: &Path, name: &str) -> Result<toml::Value> {
    let bytes = bounded_input::read_open_file(
        bounded_input::open_plain_regular_file(&member(root, name)?)?,
        1024 * 1024,
        "Build manifest exceeds its byte bound.",
    )?;
    let text = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
    toml::from_str(text).map_err(|error| error.to_string())
}

fn pinned_channel(root: &Path) -> Result<String> {
    let manifest = source_manifest(root, "rust-toolchain.toml")?;
    let channel = manifest
        .get("toolchain")
        .and_then(|toolchain| toolchain.get("channel"))
        .and_then(toml::Value::as_str)
        .ok_or("Missing source-pinned toolchain channel.")?;
    Ok(format!("{channel}-{TARGET}"))
}

fn reviewed_collector_revision(blobs: &str) -> Result<&'static str> {
    REVIEWED_COLLECTORS
        .iter()
        .find(|(_, expected)| blobs.lines().eq(*expected))
        .map(|(revision, _)| *revision)
        .ok_or_else(|| {
            "Collector sources differ from the reviewed Bonsai 2.5 no-adapter protocol.".into()
        })
}

fn source_inputs(root: &Path, revision: &str) -> Result<SourceInputs> {
    clean_source(root, revision)?;
    let paths = COLLECTOR_PATHS.map(|path| format!("{revision}:{path}"));
    let blobs = git(root, &["rev-parse", &paths[0], &paths[1], &paths[2]])?;
    let reviewed_collector_revision = reviewed_collector_revision(&blobs)?;
    let toolchain = pinned_channel(root)?;
    let manifest = source_manifest(root, "Cargo.toml")?;
    let defaults = manifest
        .get("features")
        .and_then(|features| features.get("default"))
        .and_then(toml::Value::as_array)
        .ok_or("Missing the reviewed runtime default features.")?;
    require(
        defaults
            .iter()
            .map(toml::Value::as_str)
            .eq([Some("cli"), Some("experimental-neon")]),
        "Runtime default features differ from the checked-build phase assumptions.",
    )?;
    let mut inputs = BTreeMap::new();
    for name in INPUTS {
        let (_, actual) = file_hash(&member(root, name)?, FILE_LIMIT, false)?;
        inputs.insert(name.to_owned(), actual);
    }
    let mut helper_source_sha256 = BTreeMap::new();
    for (package, directory) in [
        ("bonsai-native-hash", "tools/native-hash"),
        ("bonsai-neon-dot", "tools/neon-dot"),
    ] {
        helper_source_sha256.insert(package.to_owned(), helper_hash(root, revision, directory)?);
    }
    clean_source(root, revision)?;
    Ok(SourceInputs {
        toolchain,
        inputs,
        helper_source_sha256,
        reviewed_collector_revision,
    })
}

fn plan(value: Value) -> Result<Value> {
    let request: PlanRequest = serde_json::from_value(value).map_err(|error| error.to_string())?;
    require(
        request.operation == "plan-source-comparison-build",
        "Unsupported source comparison build planning operation.",
    )?;
    let source = source_inputs(&request.source_root, &request.source_revision)?;
    let checks = PHASES.map(|phase| {
        let expected_passed: &[&str] = match phase {
            "collector_controls" => &CONTROLS,
            "state_fixture" => &[STATE_CONTROL],
            _ => &[],
        };
        json!({
            "phase": phase,
            "command": canonical_command(phase, &source.toolchain),
            "expected_passed": expected_passed
        })
    });
    Ok(json!({
        "schema_version": 1,
        "kind": "prism-cpu-source-comparison-build-plan",
        "model_sha256": CURRENT_MODEL,
        "adapter_sha256": null,
        "source_revision": request.source_revision,
        "clean": true,
        "toolchain": source.toolchain,
        "inputs": source.inputs,
        "helper_source_sha256": source.helper_source_sha256,
        "target": TARGET,
        "features": FEATURES,
        "checks": checks,
        "cargo_executed": false,
        "reviewed_collector_revision": source.reviewed_collector_revision
    }))
}

fn verify_arm(input: &ArmInput, rustc: &str, cargo: &str) -> Result<Value> {
    let witness = checked_build(&read(
        &input.checked_build_path,
        &input.checked_build_sha256,
        CHECKED_BUILD_LIMIT,
    )?)?;
    let build: Build =
        serde_json::from_value(witness.build.clone()).map_err(|error| error.to_string())?;
    build_identity(&build)?;
    let source = source_inputs(&input.source_root, &build.source_revision)?;
    require(
        build.toolchain == source.toolchain
            && build
                .compiler
                .lines()
                .any(|line| line.strip_prefix("host: ") == Some(TARGET))
            && build.rustc_sha256 == rustc
            && build.cargo_sha256 == cargo,
        "Checked build toolchain differs from the source pin or supplied native binaries.",
    )?;
    require(
        source.inputs == build.inputs && source.helper_source_sha256 == build.helper_source_sha256,
        "Checked build inputs or tracked helper source differ from the reviewed receipt.",
    )?;
    require(
        file_hash(&input.executable_path, FILE_LIMIT, true)?
            == (build.executable_bytes, build.executable_sha256),
        "Native collector bytes differ from the reviewed build.",
    )?;
    Ok(witness.build)
}

fn prepare(value: Value) -> Result<Value> {
    require(
        value["profile"].is_object()
            && value["baseline"].is_object()
            && value["candidate"].is_object(),
        "The profile and both build inputs must be JSON objects.",
    )?;
    let request: PrepareRequest =
        serde_json::from_value(value).map_err(|error| error.to_string())?;
    require(
        request.operation == "prepare-source-comparison",
        "Unsupported source comparison preparation operation.",
    )?;
    bounded_input::validate_plain_absolute(&request.output_directory)?;
    require(
        !request.output_directory.exists(),
        "Preparation output directory already exists.",
    )?;
    let mut parents = BTreeMap::<PathBuf, File>::new();
    bounded_input::hold_directory_chain(&request.output_directory, &mut parents, false, 3)?;
    clean_source(&request.runner_root, &request.runner_revision)?;

    let (_, rustc) = file_hash(&request.rustc_path, FILE_LIMIT, true)?;
    let (_, cargo) = file_hash(&request.cargo_path, FILE_LIMIT, true)?;
    let baseline = verify_arm(&request.baseline, &rustc, &cargo)?;
    let candidate = verify_arm(&request.candidate, &rustc, &cargo)?;
    let evaluator = std::env::current_exe().map_err(|error| error.to_string())?;
    let (_, evaluator_sha256) = file_hash(&evaluator, EVALUATOR_LIMIT, true)?;

    let messages = bounded_input::pretty_json_bytes(&comparison_messages())?;
    let messages_sha256 = sha256(&messages);
    super::digest(&messages_sha256)?;
    let packet = json!({
        "schema_version": 2,
        "kind": "prism-cpu-source-comparison-preparation",
        "runner_revision": request.runner_revision,
        "evaluator_sha256": evaluator_sha256,
        "device_model": request.device_model,
        "profile": request.profile,
        "messages": {"path": "messages.json", "sha256": messages_sha256},
        "output_tokens": 32,
        "model_sha256": CURRENT_MODEL,
        "adapter_sha256": null,
        "schedule": SCHEDULE,
        "arms": {"baseline": baseline, "candidate": candidate}
    });
    let contents: Preparation =
        serde_json::from_value(packet.clone()).map_err(|error| error.to_string())?;
    preparation(&contents)?;
    clean_source(&request.runner_root, &request.runner_revision)?;

    let bytes = bounded_input::pretty_json_bytes(&packet)?;
    let preparation_sha256 = sha256(&bytes);
    super::digest(&preparation_sha256)?;
    fs::create_dir(&request.output_directory).map_err(|error| error.to_string())?;
    let mut output = TempDirGuard::new(request.output_directory);
    bounded_input::write_new_synced(&output.join("messages.json"), &messages)?;
    let preparation_path = output.join("preparation.json");
    bounded_input::write_new_synced(&preparation_path, &bytes)?;
    output.disarm();

    Ok(json!({
        "schema_version": 1,
        "kind": "prism-cpu-source-comparison-prepared",
        "preparation_path": preparation_path,
        "preparation_sha256": preparation_sha256,
        "checked_build_receipts": {
            "baseline": request.baseline.checked_build_sha256,
            "candidate": request.candidate.checked_build_sha256
        },
        "producer_authenticated": false,
        "model_executed": false
    }))
}

pub(in crate::cpu_evaluation) fn run(value: Value) -> Result<Value> {
    match value["operation"].as_str() {
        Some("prepare-source-comparison") => prepare(value),
        Some("plan-source-comparison-build") => plan(value),
        _ => Err("Unsupported source comparison preparation operation.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_comparison_admits_only_complete_reviewed_collector_identities() -> Result<()> {
        for (revision, blobs) in REVIEWED_COLLECTORS {
            assert_eq!(reviewed_collector_revision(&blobs.join("\n"))?, revision);
            assert!(reviewed_collector_revision(&blobs[..2].join("\n")).is_err());
        }
        let [(_, original), _, (_, scratch), (_, current)] = REVIEWED_COLLECTORS;
        for shared_collector in [original[1], scratch[1], current[1]] {
            let mixed = [current[0], shared_collector, original[2]].join("\n");
            assert!(reviewed_collector_revision(&mixed).is_err());
        }
        Ok(())
    }

    #[test]
    fn source_comparison_preparation_requires_an_explicit_current_workload() -> Result<()> {
        let mut witness = json!({
            "schema_version": 1,
            "kind": "prism-cpu-source-comparison-checked-build",
            "model_sha256": CURRENT_MODEL,
            "adapter_sha256": null,
            "build": {"checks": [{}]}
        });
        let bytes = |value: &Value| serde_json::to_vec(value).map_err(|error| error.to_string());
        assert!(checked_build(&bytes(&witness)?).is_ok());
        let mut positional = witness.clone();
        positional["build"]["checks"][0] = json!(["source_analysis", [], 0, [], 0, 0, 0]);
        assert!(checked_build(&bytes(&positional)?).is_err());
        witness["model_sha256"] = json!(super::super::MODEL);
        assert!(checked_build(&bytes(&witness)?).is_err());
        witness["model_sha256"] = json!(CURRENT_MODEL);
        witness["adapter_sha256"] = json!(super::super::ADAPTER);
        assert!(checked_build(&bytes(&witness)?).is_err());
        witness
            .as_object_mut()
            .ok_or("Expected witness object.")?
            .remove("adapter_sha256");
        assert!(checked_build(&bytes(&witness)?).is_err());
        Ok(())
    }

    #[test]
    fn source_comparison_preparer_rejects_positional_profiles_before_intake() {
        let error = prepare(json!({
            "operation": "prepare-source-comparison",
            "profile": ["k4-v4", 8192, 1, 0],
            "baseline": {},
            "candidate": {}
        }))
        .err();
        assert_eq!(
            error.as_deref(),
            Some("The profile and both build inputs must be JSON objects.")
        );
    }
}
