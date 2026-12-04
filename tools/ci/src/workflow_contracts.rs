//! Hosted workflow, handoff, concurrency and cache-contract verification.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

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

fn read_normalized(root: &Path, relative: &str) -> Result<String> {
    let path = root.join(relative);
    let raw = fs::read_to_string(&path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    Ok(raw.replace("\r\n", "\n"))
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

fn has_exact_line(text: &str, expected: &str) -> bool {
    text.lines().any(|line| line == expected)
}

fn has_line_matching(text: &str, predicate: impl Fn(&str) -> bool) -> bool {
    text.lines().any(predicate)
}

fn workflow_header(workflow: &str) -> Result<&str> {
    if let Some(rest) = workflow.strip_prefix("jobs:")
        && rest
            .lines()
            .next()
            .is_some_and(|line| line.trim().is_empty())
    {
        return Ok("");
    }
    for (idx, line) in workflow.match_indices("\njobs:") {
        let after = &workflow[idx + "\njobs:".len()..];
        let until_eol = after.split('\n').next().unwrap_or_default();
        if until_eol.trim().is_empty() {
            return Ok(&workflow[..idx]);
        }
        let _ = line;
    }
    Err("Workflow missing `jobs:` header boundary.".into())
}

fn is_job_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|ch| ch.is_ascii_lowercase())
        && chars.all(|ch| ch.is_ascii_lowercase() || ch == '-')
}

fn job_blocks(workflow: &str) -> Result<BTreeMap<String, String>> {
    let mut jobs_start = None;
    for (idx, _) in workflow.match_indices("\njobs:") {
        let after = &workflow[idx + "\njobs:".len()..];
        let eol = after.find('\n').map_or(after.len(), |pos| pos);
        if after[..eol].trim().is_empty() {
            jobs_start = Some(idx + "\njobs:".len() + eol);
            break;
        }
    }
    let body = &workflow[jobs_start.ok_or("Workflow missing `jobs:` section.")?..];
    let mut headers = Vec::new();
    let mut offset = 0;
    for line in body.split_inclusive('\n') {
        let stripped = line.strip_suffix('\n').unwrap_or(line);
        if let Some(rest) = stripped.strip_prefix("  ")
            && !rest.starts_with(' ')
        {
            let trimmed = rest.trim_end_matches(|ch: char| ch.is_ascii_whitespace());
            if let Some(name) = trimmed.strip_suffix(':')
                && is_job_name(name)
            {
                headers.push((name, offset + line.len()));
            }
        }
        offset += line.len();
    }
    let mut blocks = BTreeMap::new();
    for (idx, &(name, start)) in headers.iter().enumerate() {
        let end = headers
            .get(idx + 1)
            .map_or(body.len(), |(_, next)| *next - line_header_len(body, *next));
        blocks.insert(name.to_owned(), body[start..end].to_owned());
    }
    Ok(blocks)
}

fn line_header_len(body: &str, after_header: usize) -> usize {
    let slice = &body[..after_header];
    let trimmed = slice.strip_suffix('\n').unwrap_or(slice);
    let line_start = trimmed.rfind('\n').map_or(0, |pos| pos + 1);
    after_header - line_start
}

fn job_dependencies(block: &str) -> Vec<String> {
    for line in block.lines() {
        if let Some(raw) = line.strip_prefix("    needs: ") {
            let trimmed = raw
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .replace(' ', "");
            if trimmed.is_empty() {
                return Vec::new();
            }
            return trimmed.split(',').map(str::to_owned).collect();
        }
    }
    Vec::new()
}

fn is_acyclic(jobs: &BTreeMap<String, String>) -> bool {
    let mut pending: BTreeMap<&str, Vec<String>> = jobs
        .iter()
        .map(|(name, block)| (name.as_str(), job_dependencies(block)))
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

fn check_sandbox_workflow(sandbox: &str) -> Result<()> {
    let header = workflow_header(sandbox)?;
    require(
        has_exact_line(
            header,
            "  group: ${{ inputs.target == 'snapdragon' && 'swift-lora-snapdragon' || 'sandbox-qualification-hosted-arm64' }}",
        ),
        "Expected conditional sandbox device group and hosted fallback.",
    )?;
    require(
        has_exact_line(header, "  cancel-in-progress: false"),
        "Device captures must not be cancelled by another dispatch.",
    )?;
    let target_section = sandbox
        .split("      target:\n")
        .nth(1)
        .and_then(|rest| rest.split("\njobs:").next())
        .ok_or("sandbox-qualification missing target input block.")?;
    let next_top = target_section
        .find("\npermissions:")
        .or_else(|| target_section.find("\n      "))
        .unwrap_or(target_section.len());
    require(
        target_section[..next_top]
            .lines()
            .any(|line| line.trim() == "default: hosted-arm64"),
        "sandbox-qualification must default to hosted-arm64.",
    )?;
    let jobs = job_blocks(sandbox)?;
    let prepare = jobs
        .get("prepare")
        .ok_or("sandbox-qualification missing prepare job.")?;
    require_contains(
        prepare,
        "runs-on: windows-11-arm",
        "Hosted preparation must run on windows-11-arm",
    )?;
    require(
        !prepare.contains("self-hosted"),
        "Hosted preparation must not reserve self-hosted runners.",
    )?;
    let qualify = jobs
        .get("qualify")
        .ok_or("sandbox-qualification missing qualify job.")?;
    require(
        job_dependencies(qualify).iter().any(|dep| dep == "prepare"),
        "qualify job must consume prepare.",
    )?;
    require(
        has_exact_line(
            qualify,
            "    runs-on: ${{ fromJSON(inputs.target == 'snapdragon' && '[\"self-hosted\",\"Windows\",\"ARM64\",\"swift-bonsai-snapdragon\"]' || '\"windows-11-arm\"') }}",
        ),
        "qualify must only use self-hosted runner when target is snapdragon.",
    )
}

fn check_tts_workflow(tts: &str) -> Result<()> {
    let header = workflow_header(tts)?;
    require(
        !header.contains("swift-lora-snapdragon"),
        "A rejected TTS option cannot reserve the physical device.",
    )?;
    require_contains(header, "  group: tts-evaluation-hosted-arm64", "tts header")?;
    let jobs = job_blocks(tts)?;
    let evaluate = jobs
        .get("evaluate")
        .ok_or("tts-evaluation missing evaluate job.")?;
    require_contains(evaluate, "runs-on: windows-11-arm", "tts evaluate")?;
    let reject_pos = evaluate
        .find("Reject the unbounded owner-device matrix before setup")
        .ok_or("tts evaluate missing matrix rejection step.")?;
    let checkout_pos = evaluate
        .find("uses: actions/checkout@")
        .ok_or("tts evaluate missing checkout step.")?;
    require(
        reject_pos < checkout_pos,
        "TTS matrix rejection must run before checkout.",
    )?;
    require_contains(
        evaluate,
        "$env:EVALUATION_TARGET -cne 'hosted-arm64'",
        "tts evaluate target check",
    )
}

/// Verify concurrency groups and target defaults in device qualification workflows.
pub(in crate::command) fn verify_device_concurrency(root: &Path) -> Result<()> {
    let sandbox = read_normalized(root, ".github/workflows/sandbox-qualification.yml")?;
    let tts = read_normalized(root, ".github/workflows/tts-evaluation.yml")?;
    check_sandbox_workflow(&sandbox)?;
    check_tts_workflow(&tts)
}

fn hexagon_cache_blocks(job: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = job;
    while let Some(pos) = rest.find("\n      - ") {
        let after = &rest[pos + 1..];
        let next = after[1..].find("\n      - ").map(|idx| idx + 1);
        let segment = next.map_or(after, |end| &after[..end]);
        if segment.contains("uses: actions/cache@") {
            blocks.push(segment);
        }
        rest = next.map_or("", |end| &after[end..]);
    }
    blocks
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

fn assert_job_deps(jobs: &BTreeMap<String, String>, name: &str, expected: &[&str]) -> Result<()> {
    let block = jobs
        .get(name)
        .ok_or_else(|| format!("hexagon-qualification missing job `{name}`."))?;
    let actual: BTreeSet<String> = job_dependencies(block).into_iter().collect();
    let expected: BTreeSet<String> = expected.iter().map(|item| (*item).to_owned()).collect();
    require(
        actual == expected,
        format!("hexagon job `{name}` dependencies mismatch: {actual:?} != {expected:?}"),
    )
}

/// Verify job dependencies, caches, artifacts and owner budget controls in `hexagon-qualification.yml`.
pub(in crate::command) fn verify_hexagon_handoff(root: &Path) -> Result<()> {
    let workflow = read_normalized(root, ".github/workflows/hexagon-qualification.yml")?;
    check_hexagon_workflow(&workflow)
}

fn check_hexagon_workflow(workflow: &str) -> Result<()> {
    let jobs = job_blocks(workflow)?;

    // 1. Independent controls and intake prerequisites
    for name in ["checked-policy", "ranking-controls", "public-native-abi"] {
        assert_job_deps(&jobs, name, &[])?;
    }
    assert_job_deps(&jobs, "layout-controls", &["checked-policy"])?;
    require_contains(
        jobs.get("layout-controls")
            .ok_or("missing layout-controls")?,
        "uses: $/.github/actions/use-bonsai-tools",
        "layout-controls",
    )?;
    assert_job_deps(
        &jobs,
        "controls",
        &["checked-policy", "layout-controls", "ranking-controls"],
    )?;
    assert_job_deps(&jobs, "artifact-binder", &["checked-policy"])?;
    require(is_acyclic(&jobs), "hexagon workflow contains a cycle.")?;
    for name in ["session-probe", "inventory", "dispatch"] {
        assert_job_deps(&jobs, name, &["controls"])?;
    }

    // 2. Policy checked before publication
    let producer = jobs.get("checked-policy").ok_or("missing checked-policy")?;
    require(
        workflow
            .matches("uses: $/.github/actions/bonsai-tools\n")
            .count()
            == 1,
        "Expected exactly one bonsai-tools action invocation in hexagon-qualification.",
    )?;
    let test_fragment = "--package bonsai-tools --all-features --target-dir $env:BONSAI_TOOLS_TARGET --lib hexagon_";
    require_contains(producer, test_fragment, "checked-policy")?;
    require(
        !has_line_matching(producer, |line| {
            line.contains("if:") && line.contains("cache-hit")
        }),
        "checked-policy must not skip checks on cache-hit.",
    )?;
    let test_pos = producer.find(test_fragment).ok_or("missing test step")?;
    let stage_pos = producer
        .find("Stage the current source-bound policy executable")
        .ok_or("missing stage step")?;
    require(
        test_pos < stage_pos,
        "checked-policy tests must precede staging.",
    )?;
    for fragment in [
        "tools/ci/maintenance_tools_package.ps1",
        "Write-MaintenanceToolsPackage",
        "SchemaVersion = 3",
        "Revision = $env:GITHUB_SHA",
        "name: bonsai-tools-windows-arm64-${{ github.sha }}",
    ] {
        require_contains(producer, fragment, "checked-policy staging")?;
    }
    for name in [
        "controls",
        "artifact-binder",
        "session-probe",
        "inventory",
        "dispatch",
    ] {
        let block = jobs.get(name).ok_or("missing consumer job")?;
        require_contains(block, "uses: $/.github/actions/use-bonsai-tools", name)?;
    }

    // 3. Layout, ranking and SDK reader controls
    let layout = jobs
        .get("layout-controls")
        .ok_or("missing layout-controls")?;
    for fragment in [
        "'regression'",
        "'pq2-bridge'",
        "'operation-ledgers'",
        "tools/hexagon/verify_packed_fixture.ps1",
        "inputs.reference_initialization && !inputs.run_session_probe",
        "runs-on: windows-11-arm",
        "uses: $/.github/actions/rust-toolchain",
        "$PSNativeCommandUseErrorActionPreference = $true",
        "tools/hexagon/sdk-reader/Cargo.toml",
        "Bonsai-Sdk-Reader-Checks",
        "cargo +nightly-2026-11-29-aarch64-pc-windows-msvc fmt --manifest-path $manifest -- --check",
        "cargo +nightly-2026-11-29-aarch64-pc-windows-msvc clippy --locked --release --manifest-path $manifest --target-dir $target --all-targets -- -D warnings",
        "cargo +nightly-2026-11-29-aarch64-pc-windows-msvc test --locked --release --manifest-path $manifest --target-dir $target",
    ] {
        require_contains(layout, fragment, "layout-controls")?;
    }
    require(
        !layout.contains("self-hosted"),
        "layout-controls must not run on self-hosted.",
    )?;
    for path in [
        "docs/evidence/hexagon-swift-operation-ledger.json",
        "docs/evidence/hexagon-k-tiling-and-reduction-audit.json",
    ] {
        require_contains(
            workflow,
            &format!("      - {path}"),
            "hexagon path triggers",
        )?;
    }
    let ranking = jobs
        .get("ranking-controls")
        .ok_or("missing ranking-controls")?;
    for fragment in [
        "hardware::ranking::tests",
        "--all-targets -- -D warnings",
        "-- --check",
    ] {
        require_contains(ranking, fragment, "ranking-controls")?;
    }
    require(
        !has_line_matching(ranking, |line| {
            line.contains("if:") && line.contains("cache-hit")
        }),
        "ranking-controls must not skip checks on cache-hit.",
    )?;

    // 4. Caches exclude fresh bundles and evidence
    for fragment in [
        "CARGO_UNSTABLE_CHECKSUM_FRESHNESS: 'true'",
        "CARGO_BUILD_FINGERPRINT: content",
    ] {
        require_contains(workflow, fragment, "hexagon env")?;
    }
    for name in [
        "checked-policy",
        "ranking-controls",
        "controls",
        "artifact-binder",
        "public-native-abi",
    ] {
        let block = jobs.get(name).ok_or("missing cached job")?;
        let caches = hexagon_cache_blocks(block);
        require(
            caches.len() == 1,
            format!("Expected 1 cache step in `{name}`, found {}.", caches.len()),
        )?;
        let paths = caches[0]
            .split("path: |")
            .nth(1)
            .and_then(|rest| rest.split("          key:").next())
            .ok_or("Cache step missing path/key boundary.")?;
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
    }
    let policy_caches = hexagon_cache_blocks(producer);
    require_contains(
        policy_caches[0],
        "${{ env.BONSAI_TOOLS_TARGET }}",
        "checked-policy cache",
    )?;
    for fragment in ["BONSAI_TOOLS_SOURCE_ID", "BONSAI_TOOLS_CACHE_HOST"] {
        require_contains(producer, fragment, "checked-policy")?;
    }
    let controls = jobs.get("controls").ok_or("missing controls")?;
    for fragment in [
        "needs.checked-policy.outputs.target-cache-key",
        "needs.checked-policy.outputs.image-identity == steps.rust.outputs.image-identity",
        "needs.checked-policy.outputs.compiler-identity == steps.rust.outputs.compiler-identity",
    ] {
        require_contains(controls, fragment, "controls cache binding")?;
    }
    for name in [
        "ranking-controls",
        "controls",
        "artifact-binder",
        "public-native-abi",
    ] {
        let block = jobs.get(name).ok_or("missing identity consumer job")?;
        for fragment in [
            "steps.rust.outputs.image-identity",
            "steps.rust.outputs.compiler-identity",
        ] {
            require_contains(block, fragment, name)?;
        }
    }

    // 5. Native builds and artifacts stay fresh
    for fragment in [
        "operation = 'build-dispatch'",
        "BONSAI_TOOLS_TARGET=$(Join-Path $env:RUNNER_TEMP 'Bonsai-PackagedTools')",
    ] {
        require_contains(controls, fragment, "controls build")?;
    }
    let binder = jobs
        .get("artifact-binder")
        .ok_or("missing artifact-binder")?;
    for fragment in [
        "operation = 'build-packed-artifact'",
        "buildTargetDirectory = (Join-Path $env:RUNNER_TEMP 'Bonsai-Hexagon-Artifact-Target')",
        "outputDirectory = (Join-Path $env:RUNNER_TEMP 'Bonsai-Hexagon-Artifact')",
    ] {
        require_contains(binder, fragment, "artifact-binder")?;
    }
    for artifact in [
        "hexagon-dispatch-fixture",
        "hexagon-hosted-controls",
        "hexagon-native-probe",
        "hexagon-projection-probe",
        "hexagon-packed-artifact",
        "hexagon-packed-artifact-controls",
        "hexagon-windows-abi",
    ] {
        require_contains(
            workflow,
            &format!("name: {artifact}-${{{{ github.run_id }}}}-${{{{ github.run_attempt }}}}"),
            "hexagon artifact name",
        )?;
    }
    for name in ["controls", "artifact-binder"] {
        let block = jobs.get(name).ok_or("missing artifact upload job")?;
        require_contains(block, "if: always()", name)?;
        require(
            !has_line_matching(block, |line| {
                line.contains("if:") && line.contains("cache-hit")
            }),
            format!("{name} must not gate steps on cache-hit."),
        )?;
    }

    // 6. Owner budget, mutex and same-run admission
    for name in ["session-probe", "inventory", "dispatch"] {
        let block = jobs.get(name).ok_or("missing owner job")?;
        for fragment in [
            "timeout-minutes: 5",
            "group: swift-lora-snapdragon",
            "cancel-in-progress: false",
            "BONSAI_HEXAGON_JOB_STARTED_UTC",
            "wholeJobMaximumSeconds = 300",
            "operation = 'owner-operation'",
        ] {
            require_contains(block, fragment, name)?;
        }
        require(
            !block.contains("[Math]"),
            "Owner budget/scoring policy belongs to the native helper.",
        )?;
    }
    for name in ["session-probe", "dispatch"] {
        let block = jobs.get(name).ok_or("missing bundle owner job")?;
        require_contains(
            block,
            "fixtureDirectory = $bundle",
            "Native same-run intake requires the selected fixture bundle",
        )?;
    }

    Ok(())
}

fn split_steps<'a>(block: &'a str, marker: &str) -> Vec<&'a str> {
    let mut steps = Vec::new();
    let mut rest = if let Some(first) = block.strip_prefix(&marker[1..]) {
        first
    } else if let Some(pos) = block.find(marker) {
        &block[pos + marker.len()..]
    } else {
        return steps;
    };
    loop {
        if let Some(next) = rest.find(marker) {
            steps.push(&rest[..next]);
            rest = &rest[next + marker.len()..];
        } else {
            steps.push(rest);
            break;
        }
    }
    steps
}

fn action_steps(text: &str) -> Result<BTreeMap<String, String>> {
    let mut starts = Vec::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let stripped = line.strip_suffix('\n').unwrap_or(line);
        if let Some(name) = stripped.strip_prefix("    - name: ") {
            starts.push((name, offset + line.len(), offset));
        }
        offset += line.len();
    }
    let mut map = BTreeMap::new();
    for (idx, &(name, start, _)) in starts.iter().enumerate() {
        let end = starts
            .get(idx + 1)
            .map_or(text.len(), |(_, _, line_start)| *line_start);
        map.insert(name.to_owned(), text[start..end].to_owned());
    }
    Ok(map)
}

fn check_ci_bootstrap_action(action: &str) -> Result<()> {
    let steps = action_steps(action)?;
    let build = steps
        .get("Build the CI executable only after its inputs change")
        .ok_or("ci-tool action missing build step.")?;
    for fragment in [
        "CARGO_PROFILE_RELEASE_OPT_LEVEL: '0'",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS: '256'",
        "--release --manifest-path",
        "--package bonsai-ci --bin bonsai-ci --target-dir",
    ] {
        require_contains(build, fragment, "ci-tool build step")?;
    }
    require_contains(
        action,
        "'.github/actions/ci-tool/**'",
        "The exact source identity must bind coordinator build settings",
    )?;
    let outside = action.replace(build, "");
    require(
        !outside.contains("CARGO_PROFILE_RELEASE_OPT_LEVEL:")
            && !outside.contains("CARGO_PROFILE_RELEASE_CODEGEN_UNITS:"),
        "Coordinator settings cannot escape their build step.",
    )?;
    for forbidden in ["GITHUB_ENV", "setx", "SetEnvironmentVariable"] {
        require(
            !build.contains(forbidden),
            "Coordinator settings cannot persist into application checks.",
        )?;
    }
    Ok(())
}

/// Verify `ci-tool` coordinator build codegen overrides remain scoped to bootstrap.
pub(in crate::command) fn verify_ci_bootstrap_codegen(root: &Path) -> Result<()> {
    let action = read_normalized(root, ".github/actions/ci-tool/action.yml")?;
    check_ci_bootstrap_action(&action)
}

fn check_source_checks_files(source_checks: &str, foundation: &str) -> Result<()> {
    for (name, workflow) in [
        ("source-checks.yml", source_checks),
        ("foundation.yml", foundation),
    ] {
        let (_, rest) = workflow
            .split_once("  push:\n")
            .ok_or_else(|| format!("A push trigger must record {name} for release revisions."))?;
        let mut trigger_lines = Vec::new();
        for line in rest.lines() {
            if let Some(after) = line.strip_prefix("  ")
                && after
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_lowercase() || ch == '_')
            {
                break;
            }
            trigger_lines.push(line);
        }
        let trigger = trigger_lines.join("\n");
        require(
            !trigger.trim().is_empty(),
            format!("A push trigger must record {name} for release revisions."),
        )?;
        require(
            !has_line_matching(&trigger, |line| {
                line.starts_with("    paths:") || line.starts_with("    paths-ignore:")
            }),
            format!("Path filtering must not leave a release revision without a {name} verdict."),
        )?;
    }

    let jobs = job_blocks(source_checks)?;
    let actual_jobs: BTreeSet<&str> = jobs.keys().map(String::as_str).collect();
    let expected_jobs: BTreeSet<&str> = ["actions-lock", "portable", "markdown", "audit"].into();
    require(
        actual_jobs == expected_jobs,
        format!("source-checks jobs mismatch: {actual_jobs:?} != {expected_jobs:?}"),
    )?;
    let preflight = jobs.get("actions-lock").ok_or("missing actions-lock")?;
    require_contains(
        preflight,
        "\"pwsh -NoProfile -File tools/ci/check_powershell_syntax.ps1\"",
        "Hosted preflight must reject syntax errors in tracked PowerShell source",
    )?;
    require_contains(
        preflight,
        "github.event_name == 'pull_request' && 'latest' || github.run_id",
        "Incremental push preflights must keep independent handoffs",
    )?;
    require_contains(
        preflight,
        "cancel-in-progress: ${{ github.event_name == 'pull_request' }}",
        "Only cumulative PR preflights may supersede each other",
    )?;
    require_contains(preflight, "fetch-depth: 0", "actions-lock checkout")?;
    for name in ["portable", "markdown", "audit"] {
        let block = jobs.get(name).ok_or("missing source-checks job")?;
        require(
            job_dependencies(block) == ["actions-lock"],
            format!("source-checks `{name}` must depend only on actions-lock."),
        )?;
        for fragment in [
            "needs.actions-lock.result != 'success'",
            "          exit 1",
            "github.event_name == 'pull_request' && 'latest' || github.run_id",
            "cancel-in-progress: ${{ github.event_name == 'pull_request' }}",
        ] {
            require_contains(block, fragment, name)?;
        }
    }

    let audit = jobs.get("audit").ok_or("missing audit job")?;
    let mut locks = BTreeSet::new();
    let prefix = "audit --file \"$AUDIT_ROOT/";
    let suffix = "\" --deny yanked";
    let mut search = audit.as_str();
    while let Some(pos) = search.find(prefix) {
        let after = &search[pos + prefix.len()..];
        if let Some(end) = after.find(suffix) {
            locks.insert(&after[..end]);
            search = &after[end + suffix.len()..];
        } else {
            break;
        }
    }
    let expected_locks: BTreeSet<&str> =
        ["Cargo.lock", "tools/hexagon/sdk-reader/Cargo.lock"].into();
    require(
        locks == expected_locks,
        format!("source-checks audit locks mismatch: {locks:?} != {expected_locks:?}"),
    )?;
    for fragment in [
        "        id: workspace-audit",
        "        if: ${{ !cancelled() && (steps.workspace-audit.outcome == 'success' || steps.workspace-audit.outcome == 'failure') }}",
        "config/prism-inference.lock.json",
        "repository: symbiogenesis/prism-inference",
        "ref: ${{ steps.prism-source.outputs.revision }}",
        "sparse-checkout: /Cargo.lock",
        "if: ${{ !cancelled() && steps.prism-source.outcome == 'success' }}",
        "if: ${{ !cancelled() && steps.prism-checkout.outcome == 'success' }}",
        "$head -cne $env:PRISM_REVISION",
        "audit --file (Join-Path $source 'Cargo.lock') --deny yanked",
    ] {
        require_contains(audit, fragment, "audit job")?;
    }
    require(
        !audit.contains("continue-on-error: true"),
        "Audit failures must still fail the job.",
    )
}

/// Verify workflow contracts for `.github/workflows/source-checks.yml` and push triggers.
pub(in crate::command) fn verify_source_checks_workflow(root: &Path) -> Result<()> {
    let source_checks = read_normalized(root, ".github/workflows/source-checks.yml")?;
    let foundation = read_normalized(root, ".github/workflows/foundation.yml")?;
    check_source_checks_files(&source_checks, &foundation)
}

fn check_foundation_planner_guard(job: &str) -> Result<()> {
    let steps = split_steps(job, "\n      - ");
    require(
        steps.len() >= 3,
        "Foundation must reject planner failure before checking out or downloading artifacts.",
    )?;
    let guard = steps[0];
    require(
        has_exact_line(guard, "        if: needs.changes.result != 'success'"),
        "The first Foundation step must reject every unsuccessful planner result.",
    )?;
    require(
        has_exact_line(guard, "        shell: pwsh"),
        "The planner rejection must execute in PowerShell.",
    )?;
    require(
        has_line_matching(guard, |line| line.starts_with("          throw ")),
        "Planner rejection must fail the required Foundation check.",
    )?;
    for line in guard.lines() {
        if let Some(raw) = line.strip_prefix("        continue-on-error:") {
            let trimmed = raw.trim();
            let before_comment = trimmed.split([' ', '\t']).next().unwrap_or_default();
            require(
                before_comment == "false",
                "Planner rejection cannot permit failure.",
            )?;
        }
    }
    Ok(())
}

fn check_foundation_linux_cache(job: &str, cargo_step: &str, command: &str) -> Result<()> {
    let steps = split_steps(job, "\n      - ");
    let restore: Vec<_> = steps
        .iter()
        .copied()
        .filter(|step| has_line_matching(step, |line| line.trim_end() == "        id: cargo-cache"))
        .collect();
    let operation_id = format!("        id: {cargo_step}");
    let operations: Vec<_> = steps
        .iter()
        .copied()
        .filter(|step| has_exact_line(step, &operation_id))
        .collect();
    let save: Vec<_> = steps
        .iter()
        .copied()
        .filter(|step| step.contains("uses: actions/cache/save@"))
        .collect();
    require(
        restore.len() == 1 && operations.len() == 1 && save.len() == 1,
        "Foundation Linux cache step counts differ.",
    )?;
    require_contains(
        restore[0],
        "uses: actions/cache/restore@",
        "Foundation Linux cache restore",
    )?;
    require_contains(operations[0], command, "Foundation Linux Cargo operation")?;
    require(
        !operations[0].contains("pwsh -NoProfile"),
        "Standalone fixture failures must precede and skip the designated Cargo step.",
    )?;
    for step in steps {
        if step != save[0] {
            require(
                !has_line_matching(step, |line| line.starts_with("        if:")),
                "A cache hit must never skip Foundation Linux checks, selection or publication.",
            )?;
        }
    }
    let expected = format!(
        "        if: ${{{{ !cancelled() && steps.cargo-cache.outcome == 'success' && steps.cargo-cache.outputs.cache-primary-key != '' && steps.cargo-cache.outputs.cache-hit != 'true' && (steps.{cargo_step}.outcome == 'success' || steps.{cargo_step}.outcome == 'failure') }}}}"
    );
    require_contains(
        save[0],
        &expected,
        "Save only after Cargo ran, with a usable non-exact restore and no cancellation",
    )?;
    require(
        has_line_matching(save[0], |line| {
            line.trim_end() == "        continue-on-error: true"
        }),
        "Optional cache publication cannot change the check verdict.",
    )?;
    require_contains(
        save[0],
        "key: ${{ steps.cargo-cache.outputs.cache-primary-key }}",
        "Foundation Linux cache save key",
    )?;
    let extract_paths = |block: &str| -> Result<String> {
        block
            .split("          path: |\n")
            .nth(1)
            .and_then(|rest| rest.split("          key:").next())
            .map(str::to_owned)
            .ok_or_else(|| "Foundation Linux cache step missing path/key.".into())
    };
    let restore_paths = extract_paths(restore[0])?;
    let save_paths = extract_paths(save[0])?;
    require(
        !restore_paths.trim().is_empty() && save_paths == restore_paths,
        "Foundation Linux cache restore and save paths must match.",
    )
}

const DAISYROSE_ACCEPTANCE_CHOICES: &str = "        options: [bonsai25-pq2-no-adapter-row4, bonsai25-pq2-daisyrose-row4, bonsai25-ptq1-no-adapter-row4]";
const DAISYROSE_HELPER_STEP: &str = "name: Retain the Runner capture and replay helper";

fn check_daisyrose_helper_upload(workflow: &str, job: &str, candidate_mode: bool) -> Result<()> {
    let mut uploads = split_steps(job, "\n      - ")
        .into_iter()
        .filter(|step| step.lines().next() == Some(DAISYROSE_HELPER_STEP));
    let upload = uploads.next();
    if candidate_mode && !has_exact_line(workflow, DAISYROSE_ACCEPTANCE_CHOICES) && upload.is_none()
    {
        return Ok(());
    }
    let upload = upload.ok_or("Missing DaisyRose Runner helper handoff.")?;
    require(
        uploads.next().is_none()
            && !has_line_matching(upload, |line| {
                line.starts_with("        if:") || line.starts_with("        continue-on-error:")
            }),
        "The DaisyRose Runner helper requires one unconditional upload step.",
    )?;
    require_contains(
        upload,
        "        uses: actions/upload-artifact@",
        "DaisyRose Runner helper handoff",
    )?;
    for line in [
        "          name: daisyrose-runner-tools-${{ github.run_id }}-${{ github.run_attempt }}",
        "          path: ${{ env.BONSAI_TOOLS_PATH }}",
        "          if-no-files-found: error",
    ] {
        require(
            has_exact_line(upload, line),
            format!("DaisyRose Runner helper handoff is missing `{line}`."),
        )?;
    }
    Ok(())
}

fn check_model_acceptance_selection(
    header: &str,
    package: &str,
    candidate_mode: bool,
) -> Result<()> {
    let input = header
        .split_once("      model_acceptance_profile:\n")
        .and_then(|(_, rest)| rest.split_once("      prepare_daisyrose_checker:"))
        .map(|(input, _)| input)
        .ok_or("Missing owner workload choice.")?;
    let daisyrose_choice = has_exact_line(input, DAISYROSE_ACCEPTANCE_CHOICES);
    let prior_choices = candidate_mode
        && has_exact_line(
            input,
            "        options: [bonsai25-pq2-no-adapter-row4, bonsai25-ptq1-no-adapter-row4]",
        );
    require(
        has_exact_line(input, "        type: choice")
            && (daisyrose_choice || prior_choices)
            && has_exact_line(input, "        default: bonsai25-pq2-no-adapter-row4"),
        "Owner acceptance requires the fixed standalone PQ2, DaisyRose and PTQ1 choices with standalone PQ2 as the default.",
    )?;
    require_contains(
        package,
        "      owner-profile: ${{ steps.owner-workload.outputs.profile }}",
        "Package must export the admitted owner profile",
    )?;
    let steps = split_steps(package, "\n      - ");
    let admission = steps
        .first()
        .ok_or("Missing hosted owner workload admission.")?;
    for fragment in [
        "name: Admit and record the fixed owner workload before runner assignment",
        "\n        id: owner-workload\n",
        "\n        if: inputs.run_model_acceptance\n",
        "\n          PROFILE: ${{ inputs.model_acceptance_profile }}\n",
        "\n          $workload = switch -CaseSensitive ($env:PROFILE) {",
        "            'bonsai25-pq2-no-adapter-row4' { 'Standalone PQ2 CPU lifecycle",
        "            'bonsai25-ptq1-no-adapter-row4' { 'Explicit PTQ1 CPU service and PQ2 recovery",
        "            default { throw 'Select a supported Bonsai 2.5 owner profile.' }",
        r#"@("Fixed case ($env:PROFILE): $workload","#,
        r#""profile=$env:PROFILE" >> $env:GITHUB_OUTPUT"#,
    ] {
        require_contains(admission, fragment, "Hosted owner workload admission")?;
    }
    if daisyrose_choice {
        require_contains(
            admission,
            "            'bonsai25-pq2-daisyrose-row4' { 'Verified DaisyRose on PQ2 CPU with one contained owner and two four-token requests at the locked scale and explicit zero.' }",
            "Hosted owner workload admission",
        )?;
    } else {
        require(
            !admission.contains("'bonsai25-pq2-daisyrose-row4'"),
            "DaisyRose owner admission needs a matching dispatch choice.",
        )?;
    }
    Ok(())
}

fn check_model_acceptance_owner(
    workflow: &str,
    jobs: &BTreeMap<String, String>,
    candidate_mode: bool,
) -> Result<()> {
    let header = workflow_header(workflow)?;
    let input = header
        .split_once("      run_model_acceptance:\n")
        .and_then(|(_, rest)| rest.split_once("      model_acceptance_budget_minutes:"))
        .map(|(input, _)| input)
        .ok_or("Missing owner opt-in input.")?;
    require(
        has_exact_line(input, "        type: boolean")
            && has_exact_line(input, "        default: false"),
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
    let profile = if candidate_mode
        && !header.contains("      model_acceptance_profile:\n")
        && !package.contains("steps.owner-workload.outputs.profile")
    {
        "      BONSAI_NATIVE_PROFILE: bonsai25-pq2-no-adapter-row4"
    } else {
        check_model_acceptance_selection(header, package, candidate_mode)?;
        "      BONSAI_NATIVE_PROFILE: ${{ needs.model-acceptance-package.outputs.owner-profile }}"
    };
    let owner = &jobs["model-acceptance-owner"];
    for line in [
        "    if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && inputs.run_model_acceptance",
        r#"    runs-on: [self-hosted, Windows, ARM64, "native-acceptance-${{ github.run_id }}"]"#,
        "      group: swift-lora-snapdragon",
        "      cancel-in-progress: false",
        profile,
        "      BONSAI_NATIVE_EXTENDED: 'false'",
        "      BONSAI_NATIVE_STALLED_CONSUMER: 'false'",
        "          name: native-acceptance-bin-${{ github.run_id }}-${{ github.run_attempt }}",
    ] {
        require(
            has_exact_line(owner, line),
            format!("Owner acceptance requires {line}"),
        )?;
    }
    let steps = [
        "BONSAI_NATIVE_JOB_STARTED_TICK=",
        "BONSAI_NATIVE_JOB_STARTED_UTC=",
        "Owner job before setup",
        "uses: actions/download-artifact@",
        "Get-FileHash -LiteralPath $tool.FullName",
        "acceptance-driver --json",
        "uses: actions/upload-artifact@",
        "Remove completed acceptance scratch after upload",
        "Record final job power and scratch disposition",
    ]
    .map(|step| {
        owner
            .find(step)
            .ok_or_else(|| format!("Missing owner acceptance step: {step}"))
    });
    let steps = steps.into_iter().collect::<Result<Vec<_>>>()?;
    require(
        steps.windows(2).all(|pair| pair[0] < pair[1])
            && !owner.contains("uses: actions/checkout@")
            && !owner.contains("cargo "),
        "Original owner clocks must cover prebuilt intake, verification, execution and retention.",
    )
}

/// Verify Foundation orchestration, handoff, release, and lane contracts.
pub(in crate::command) fn verify_foundation_handoff(
    root: &Path,
    candidate_mode: bool,
) -> Result<()> {
    let workflow = read_normalized(root, ".github/workflows/foundation.yml")?;
    let release = read_normalized(root, ".github/workflows/release.yml")?;
    let check_rust = read_normalized(root, ".github/actions/check-rust/action.yml")?;
    let use_tools = read_normalized(root, ".github/actions/use-bonsai-tools/action.yml")?;
    let checks_mod = read_normalized(root, "tools/ci/src/checks/mod.rs")?;
    let impact_raw = read_normalized(root, ".github/ci/impact.json")?;
    let config: Value = serde_json::from_str(&impact_raw)
        .map_err(|error| format!("Invalid impact.json: {error}"))?;
    let jobs = job_blocks(&workflow)?;

    let has_model_acceptance = !candidate_mode
        || root.join("tools/ci/prepare_model_acceptance.ps1").is_file()
        || jobs.contains_key("model-acceptance-package");
    let has_model_acceptance_owner = !candidate_mode
        || workflow.contains("run_model_acceptance:")
        || jobs.contains_key("model-acceptance-owner");
    let has_native_hosted_prepare = !root.join("tools/ci/prepare_model_acceptance.ps1").is_file();
    let has_daisyrose_checker = !candidate_mode || workflow.contains("prepare_daisyrose_checker:");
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
    check_foundation_planner_guard(&foundation_job.replacen(
        "        shell: pwsh",
        "        continue-on-error: false\n        shell: pwsh",
        1,
    ))?;

    // 2. Consumers and checks overlap after source-bound CLI
    for name in [reference_job, "foundation-tests", "release-integration"] {
        assert_job_deps(&jobs, name, &["changes", "tools-package"])?;
    }
    let mut planner_only = vec!["tools-package", "maintenance", "speech", "speech-tts"];
    if has_independent_tools_references {
        planner_only.push("checked-tools");
    }
    for name in planner_only {
        assert_job_deps(&jobs, name, &["changes"])?;
    }
    let mut expected_foundation: Vec<String> = config_foundation.keys().cloned().collect();
    expected_foundation.push("changes".into());
    let expected_foundation_refs: Vec<&str> =
        expected_foundation.iter().map(String::as_str).collect();
    assert_job_deps(&jobs, "foundation", &expected_foundation_refs)?;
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
    require(is_acyclic(&jobs), "Foundation workflow contains a cycle.")?;

    // 3. Lanes use policy and preserve affected or complete scope
    for fragment in [
        "LANE_SCOPE: ${{ inputs.github-release == 'true' && 'release' || (inputs.build-timings != 'off' && 'complete' || 'affected') }}",
        "--lane-scope $env:LANE_SCOPE",
    ] {
        require_contains(&check_rust, fragment, "check-rust")?;
    }
    for name in [
        "broker",
        "maintenance",
        "tools-package",
        "checked-tools",
        "speech",
        "speech-tts",
    ] {
        let block = jobs.get(name).ok_or("missing lane job")?;
        require_contains(
            block,
            "affected: ${{ needs.changes.outputs.packages }}",
            name,
        )?;
        require(
            !has_line_matching(block, |line| {
                let trimmed = line.trim_start_matches(' ');
                line.starts_with(' ') && trimmed.starts_with("packages:")
            }),
            format!("{name} must not pass legacy packages input."),
        )?;
    }
    let timings = jobs.get("build-timings").ok_or("missing build-timings")?;
    assert_job_deps(&jobs, "build-timings", &[])?;
    require(
        !has_line_matching(timings, |line| {
            let trimmed = line.trim_start_matches(' ');
            line.starts_with(' ')
                && (trimmed.starts_with("packages:") || trimmed.starts_with("affected:"))
        }),
        "build-timings must not select package subsets.",
    )?;
    for fragment in [
        "lane: ${{ inputs.timing_lane }}",
        "profile: ${{ inputs.timing_lane == 'asr' && 'Native' || 'Foundation' }}",
        "build-timings: ${{ inputs.build_timings }}",
        "build-only: 'true'",
    ] {
        require_contains(timings, fragment, "build-timings")?;
    }

    // 4. CLI built before publication and fully checked independently
    let producer = jobs.get("tools-package").ok_or("missing tools-package")?;
    let build_pos = producer
        .find("uses: $/.github/actions/check-rust")
        .ok_or("tools-package missing check-rust")?;
    let stage_pos = producer
        .find("Stage the source-bound maintenance CLI")
        .ok_or("tools-package missing stage step")?;
    require(
        build_pos < stage_pos,
        "tools-package must build before staging.",
    )?;
    for fragment in [
        "lane: tools",
        "build-only: 'true'",
        "SchemaVersion = 3",
        "Revision = $env:GITHUB_SHA",
        "name: bonsai-tools-windows-arm64-${{ github.sha }}",
    ] {
        require_contains(producer, fragment, "tools-package")?;
    }
    let checks = jobs.get("checked-tools").ok_or("missing checked-tools")?;
    require_contains(
        checks,
        "uses: $/.github/actions/check-rust",
        "checked-tools",
    )?;
    require(
        !checks.contains("build-only:"),
        "checked-tools cannot be build-only.",
    )?;
    require(
        !has_line_matching(checks, |line| {
            line.starts_with("        continue-on-error:")
        }),
        "checked-tools cannot allow continue-on-error.",
    )?;
    if has_independent_tools_references {
        require_contains(checks, "checks-only: 'true'", "checked-tools")?;
        require(
            !checks.contains("uses: $/.github/actions/use-bonsai-tools"),
            "checked-tools must not download itself.",
        )?;
        require(
            !producer.contains("checks-only:"),
            "tools-package must not use checks-only.",
        )?;
        for name in ["tools-package", "checked-tools", "tools-references"] {
            let block = jobs.get(name).ok_or("missing tools job")?;
            require(
                has_line_matching(block, |line| {
                    line.trim_end() == "    if: needs.changes.outputs.tools == 'true'"
                }),
                format!("{name} missing tools gate."),
            )?;
            require(
                !has_line_matching(block, |line| {
                    line.trim_start().starts_with("continue-on-error:")
                }),
                format!("{name} cannot set continue-on-error."),
            )?;
            require(
                config_foundation.get(name).and_then(Value::as_str) == Some("tools"),
                format!("impact.json workflows.foundation.{name} must be tools."),
            )?;
        }
        require_contains(
            &check_rust,
            "CHECKS_ONLY: ${{ inputs.checks-only }}",
            "check-rust",
        )?;
        let checks_only_block = check_rust
            .split("if ($env:CHECKS_ONLY -ceq 'true') {")
            .nth(1)
            .and_then(|rest| rest.split("\n        } else {").next())
            .ok_or("check-rust missing checks-only branch.")?;
        require(
            checks_only_block
                .trim_end()
                .ends_with("$phaseArguments = @('--full-tests')"),
            "check-rust checks-only branch must select `--full-tests`.",
        )?;
    } else {
        require_contains(
            checks,
            "uses: $/.github/actions/use-bonsai-tools",
            "checked-tools",
        )?;
    }

    let consumer_steps: Vec<_> = split_steps(&use_tools, "\n    - ")
        .into_iter()
        .filter(|step| step.starts_with("name: Download the producer job's source-bound CLI"))
        .collect();
    require(
        consumer_steps.len() == 1,
        "Expected 1 download step in use-bonsai-tools.",
    )?;
    require_contains(
        consumer_steps[0],
        "name: bonsai-tools-windows-arm64-${{ github.sha }}",
        "use-bonsai-tools",
    )?;
    require(
        !has_line_matching(consumer_steps[0], |line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("run-id:") || trimmed.starts_with("github-token:")
        }),
        "use-bonsai-tools must stay bound to the same run.",
    )?;
    require_contains(&use_tools, receipt_revision_check, "use-bonsai-tools")?;
    if has_shared_tools_package {
        require(
            producer.contains(tools_package_script)
                && producer.contains("Write-MaintenanceToolsPackage"),
            "tools-package must use maintenance_tools_package.ps1.",
        )?;
        require(
            use_tools.contains(tools_package_script)
                && use_tools.contains("Use-MaintenanceToolsPackage"),
            "use-bonsai-tools must use maintenance_tools_package.ps1.",
        )?;
    }

    // 5. Router, gate, and speech lanes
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
    require_contains(maint, "checks-only: 'true'", "maintenance")?;
    for (job_name, lane) in [("speech", "asr"), ("speech-tts", "tts")] {
        let block = jobs.get(job_name).ok_or("missing speech job")?;
        for fragment in [
            format!("contains(fromJSON(needs.changes.outputs.speech_lanes), '{lane}')"),
            format!("lane: {lane}"),
            "uses: $/.github/actions/check-rust".into(),
        ] {
            require_contains(block, &fragment, job_name)?;
        }
        require(
            config_foundation[job_name] == format!("speech_{lane}"),
            format!("impact.json {job_name} mapping mismatch."),
        )?;
        for forbidden in ["bonsai-tools", "strategy:"] {
            require(
                !block.contains(forbidden),
                format!("{job_name} cannot contain `{forbidden}`."),
            )?;
        }
        if job_name == "speech-tts" {
            for forbidden in ["build-only:", "profile:"] {
                require(
                    !block.contains(forbidden),
                    format!("{job_name} cannot contain `{forbidden}`."),
                )?;
            }
        } else {
            let first_check_rust = block
                .split("uses: $/.github/actions/check-rust")
                .nth(1)
                .and_then(|rest| rest.split("\n      - ").next())
                .ok_or("speech missing primary check-rust block")?;
            for forbidden in ["build-only:", "profile:"] {
                require(
                    !first_check_rust.contains(forbidden),
                    format!("primary speech check-rust cannot contain `{forbidden}`."),
                )?;
            }
            if block.contains("build-only:") {
                for required in [
                    "github.event_name == 'push' && github.ref == 'refs/heads/main'",
                    "profile: Native",
                    "build-only: 'true'",
                    "release-build-asr",
                ] {
                    require_contains(block, required, "speech release export")?;
                }
                require(
                    !block.contains("github-release: 'true'"),
                    "speech release export in Foundation cannot set `github-release: 'true'`.",
                )?;
            }
        }
    }
    require_contains(&check_rust, "'--full-tests', '--build'", "check-rust")?;
    for forbidden in ["speech-build", "native-speech", "NATIVE_SPEECH"] {
        require(
            !check_rust.contains(forbidden),
            format!("check-rust cannot contain `{forbidden}`."),
        )?;
    }
    require_contains(&checks_mod, "--all-targets", "tools/ci/src/checks/mod.rs")?;

    // 6. Release ASR and planner caches
    let release_jobs = job_blocks(&release)?;
    let release_build = release_jobs
        .get("build")
        .ok_or("release missing build job")?;
    for fragment in [
        "lane: maintenance\n            check_lane: tools",
        "lane: asr",
        "executable: bonsai-speech-asr.exe",
        "lane: ${{ matrix.check_lane }}",
        "profile: ${{ matrix.lane == 'asr' && 'Native' || 'Foundation' }}",
        "github-release: 'true'",
        "build-only: 'true'",
    ] {
        require_contains(release_build, fragment, "release build")?;
    }
    require(
        !has_line_matching(release_build, |line| {
            let trimmed = line.trim_start_matches(' ');
            line.starts_with(' ')
                && (trimmed.starts_with("packages:") || trimmed.starts_with("affected:"))
        }),
        "release build must not select package subsets.",
    )?;
    require(
        !release_build.contains("uses: $/.github/actions/bonsai-tools")
            && !release_build.contains("uses: $/.github/actions/use-bonsai-tools"),
        "release build must not use bonsai-tools action.",
    )?;
    let validate_job = release_jobs
        .get("validate")
        .ok_or("release missing validate job")?;
    require_contains(
        validate_job,
        "release-prerequisites --revision $env:RELEASE_REVISION --json",
        "release validate missing release-prerequisites check.",
    )?;
    let publish_job = release_jobs
        .get("publish")
        .ok_or("release missing publish job")?;
    require(
        has_exact_line(
            publish_job,
            "          & $env:BONSAI_CI_PATH release-prerequisites --revision $env:RELEASE_REVISION",
        ),
        "release publish missing release-prerequisites check.",
    )?;
    require_contains(
        publish_job,
        "always() && needs.validate.result == 'success' && needs.package.result == 'success' && needs.validate.outputs.should_release == 'true'",
        "release publish missing guarded condition for skipped fallback build",
    )?;
    let package_job = release_jobs
        .get("package")
        .ok_or("release missing package job")?;
    require_contains(
        package_job,
        "needs.validate.outputs.reuse_foundation_builds == 'true'",
        "release package missing guarded foundation reuse condition",
    )?;
    assert_job_deps(&release_jobs, "build", &["validate"])?;
    if has_shared_tools_package {
        for fragment in [
            tools_package_script,
            "Write-MaintenanceToolsPackage",
            "SchemaVersion = 3",
            "Revision = $env:RELEASE_REVISION",
        ] {
            require_contains(release_build, fragment, "release build tools package")?;
        }
    }
    require(
        !has_line_matching(&use_tools, |line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("continue-on-error:")
                || trimmed.starts_with("artifact-ids:")
                || trimmed.starts_with("run-id:")
        }),
        "use-bonsai-tools cannot weaken artifact identity.",
    )?;

    let planner = jobs.get("changes").ok_or("missing changes job")?;
    let orchestration = if has_independent_orchestration {
        let orchestration = jobs
            .get("orchestration")
            .ok_or("missing orchestration job")?;
        assert_job_deps(&jobs, "orchestration", &[])?;
        require(
            config_foundation["orchestration"] == true,
            "Foundation must require the orchestration job for every valid plan.",
        )?;
        require(
            !has_line_matching(orchestration, |line| {
                line.starts_with("    continue-on-error:")
            }),
            "The orchestration job cannot allow failure.",
        )?;
        for fragment in [
            "runs-on: ubuntu-24.04-arm",
            "foundation-planner-v2-${{ runner.os }}-${{ runner.arch }}-${{ steps.compiler.outputs.image-identity }}-${{ steps.compiler.outputs.compiler-identity }}",
            "impact --workflow foundation.yml",
            "name: bonsai-ci-linux-arm64-${{ github.sha }}",
        ] {
            require_contains(planner, fragment, "foundation changes job")?;
        }
        require(
            !planner.contains("cargo +nightly-2026-11-29 test"),
            "Foundation regressions must not delay the planner.",
        )?;
        check_foundation_linux_cache(planner, "impact", "cargo +nightly-2026-11-29 run --locked")?;
        orchestration
    } else {
        // Older candidate worktrees ran the same regressions inside the planner.
        planner
    };
    for fragment in [
        "id: compiler",
        "restore-keys:",
        "ci-tool-v4-${{ runner.os }}-${{ runner.arch }}-${{ steps.compiler.outputs.image-identity }}-${{ steps.compiler.outputs.compiler-identity }}",
        "~/.cargo/registry/cache",
        "'rust-toolchain.toml', '.cargo/**'",
        "'tools/bonsai/**'",
        "cargo +nightly-2026-11-29 test --locked",
        "test_native_ci_cache.ps1",
        "test_tools_cache_inputs.ps1",
        "test_rust_toolchain.ps1",
        "runs-on: ubuntu-24.04-arm",
        "cpu_evaluation::bundle::tests::",
    ] {
        require_contains(
            orchestration,
            fragment,
            "foundation orchestration regressions",
        )?;
    }
    require(
        !planner.contains("env.ImageOS") && !planner.contains("env.ImageVersion"),
        "Runner OS environment variables are not in GitHub expression env context unless exported.",
    )?;
    require(
        !planner.contains("run_device"),
        "Planner cannot run devices.",
    )?;
    check_foundation_linux_cache(
        orchestration,
        "ci-regressions",
        "cargo +nightly-2026-11-29 test --locked",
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
        .find("uses: $/.github/actions/use-bonsai-tools")
        .ok_or("reference job missing use-bonsai-tools")?;
    let step_pos = ref_block
        .find(step_title)
        .ok_or("reference job missing PE step")?;
    require(
        use_pos < step_pos,
        "use-bonsai-tools must precede reference checks.",
    )?;
    require(
        !producer.contains(step_title),
        "tools-package cannot run reference step.",
    )?;
    for fragment in [
        "runs-on: windows-11-arm",
        "Bonsai-CheckedTools/bonsai-reference-numerics.exe",
        "& $numeric self-check",
        "native-reference --json",
        "pe-closure --json",
        "Bonsai-CheckedTools/bonsai-tools.exe",
    ] {
        require_contains(ref_block, fragment, "tools-references")?;
    }
    let after_step = ref_block.split(step_title).nth(1).unwrap_or_default();
    let step_body = after_step
        .split("\n      - name:")
        .next()
        .unwrap_or_default();
    require(
        !has_line_matching(step_body, |line| line.trim_start().starts_with("if:")),
        "Reference check step cannot be conditional.",
    )?;

    let rel_int = jobs
        .get("release-integration")
        .ok_or("missing release-integration")?;
    let qwen_steps: Vec<_> = split_steps(rel_int, "\n      - ")
        .into_iter()
        .filter(|step| step.starts_with("name: Verify Qwen reference ARM64 runtime"))
        .collect();
    require(qwen_steps.len() == 1, "Expected 1 Qwen verification step.")?;
    for fragment in [
        "provision --json (@{ operation = 'engine'; dataDirectory = $data }",
        "server-plan --json (@{ dataDirectory = $data; verification = 'runtime' }",
        "operation = 'runtime-server-plan'",
    ] {
        require_contains(qwen_steps[0], fragment, "Qwen step")?;
    }
    require(
        !has_line_matching(qwen_steps[0], |line| {
            line.starts_with("        if:") || line.starts_with("        continue-on-error:")
        }),
        "Qwen step cannot be conditional or continue-on-error.",
    )?;
    for forbidden in [
        "swift-assessment.lock",
        "swift-pq2-assessment",
        "useAbliterateLora",
        "useRepackedPtq1",
    ] {
        require(
            !rel_int.contains(forbidden),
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
        !has_line_matching(&check_rust, |line| line.trim() == "incremental:"),
        "check-rust must not expose an incremental Release input.",
    )?;
    require_contains(
        &check_rust,
        "$env:CARGO_INCREMENTAL = '0'",
        "check-rust CARGO_INCREMENTAL",
    )?;
    require_contains(
        &check_rust,
        "$env:CARGO_PROFILE_RELEASE_INCREMENTAL = 'false'",
        "check-rust non-incremental Release",
    )?;
    require(
        !check_rust.contains("$env:CARGO_PROFILE_RELEASE_INCREMENTAL = 'true'"),
        "check-rust cannot enable incremental Release.",
    )?;
    require(
        !has_line_matching(&workflow, |line| {
            line.trim_start().starts_with("incremental:")
        }),
        "Foundation must use the production Release codegen profile.",
    )?;

    for fragment in [
        "github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main'",
        "runs-on: windows-11-arm",
        "build-only: 'true'",
        "build-timings: ${{ inputs.build_timings }}",
    ] {
        require_contains(timings, fragment, "timing dispatch")?;
    }
    let gate = if has_model_acceptance_owner {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.run_model_acceptance && !inputs.prepare_daisyrose_checker)"
    } else if has_daisyrose_checker {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.prepare_daisyrose_checker)"
    } else if has_model_acceptance {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance)"
    } else {
        "github.event_name != 'workflow_dispatch' || inputs.build_timings == 'off'"
    };
    require_contains(planner, gate, "changes dispatch gate")?;
    require_contains(orchestration, gate, "orchestration dispatch gate")?;
    require_contains(foundation_job, gate, "foundation dispatch gate")?;
    require(
        !job_dependencies(foundation_job)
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
        require_contains(&check_rust, fragment, "check-rust timing cache")?;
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
        for fragment in [
            "github.event_name == 'workflow_dispatch'",
            "github.ref == 'refs/heads/main'",
            "runs-on: windows-11-arm",
            dispatch_gate,
            "--phase clippy --phase build",
            "owner_shutdown_",
            "owned_broker_",
            prepare_step,
            "native-acceptance-bin-${{ github.run_id }}-${{ github.run_attempt }}",
        ] {
            require_contains(package, fragment, "model-acceptance-package")?;
        }
        if has_model_acceptance_owner {
            check_model_acceptance_owner(&workflow, &jobs, candidate_mode)?;
        }
        let check_pos = package
            .find("--phase clippy --phase build")
            .ok_or("missing clippy/build")?;
        let prep_pos = package.find(prepare_step).ok_or("missing prepare step")?;
        let upload_pos = package
            .find("uses: actions/upload-artifact@")
            .ok_or("missing upload-artifact")?;
        require(
            check_pos < prep_pos && prep_pos < upload_pos,
            "model-acceptance-package step order invalid.",
        )?;
        require(
            !package.contains("self-hosted") && !package.contains("continue-on-error"),
            "model-acceptance-package must stay hosted and fail-closed.",
        )?;
        require(
            !job_dependencies(foundation_job)
                .iter()
                .any(|dep| dep == "model-acceptance-package"),
            "foundation cannot depend on model-acceptance-package.",
        )?;
    }

    if has_daisyrose_checker {
        require_contains(
            &workflow,
            "      prepare_daisyrose_checker:\n",
            "prepare_daisyrose_checker input",
        )?;
        let dr = jobs
            .get("daisyrose-checker-package")
            .ok_or("missing daisyrose-checker-package")?;
        let expected_if = if has_model_acceptance_owner {
            "    if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.run_model_acceptance && inputs.prepare_daisyrose_checker"
        } else {
            "    if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && inputs.prepare_daisyrose_checker"
        };
        require(
            has_exact_line(dr, expected_if),
            "daisyrose-checker-package condition mismatch.",
        )?;
        assert_job_deps(&jobs, "daisyrose-checker-package", &[])?;
        for fragment in [
            "runs-on: windows-11-arm",
            "uses: $/.github/actions/bonsai-tools",
            "build-tools --json",
            "operation = 'ptq1-capture'",
            "name: daisyrose-checker-${{ github.run_id }}-${{ github.run_attempt }}",
            "/DaisyRose-Checker/swift_model_check.exe",
            "/DaisyRose-Checker/capture-tools.json",
            "/build-receipt.json",
        ] {
            require_contains(dr, fragment, "daisyrose-checker-package")?;
        }
        check_daisyrose_helper_upload(&workflow, dr, candidate_mode)?;
        require(
            !job_dependencies(foundation_job)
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

        let sandbox = read_normalized(&root, ".github/workflows/sandbox-qualification.yml")?;
        let unguarded_group = sandbox.replacen(
            "  group: ${{ inputs.target == 'snapdragon' && 'swift-lora-snapdragon' || 'sandbox-qualification-hosted-arm64' }}",
            "  group: swift-lora-snapdragon",
            1,
        );
        assert_ne!(sandbox, unguarded_group);
        assert!(check_sandbox_workflow(&unguarded_group).is_err());

        let cancelable = sandbox.replacen(
            "  cancel-in-progress: false",
            "  cancel-in-progress: true",
            1,
        );
        assert_ne!(sandbox, cancelable);
        assert!(check_sandbox_workflow(&cancelable).is_err());
        Ok(())
    }

    #[test]
    fn hexagon_handoff_contracts_pass_and_reject_cycles_or_missing_policy() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_hexagon_handoff(&root)?;

        let workflow = read_normalized(&root, ".github/workflows/hexagon-qualification.yml")?;
        let mut jobs = job_blocks(&workflow)?;
        assert!(is_acyclic(&jobs));
        jobs.remove("checked-policy");
        assert!(!is_acyclic(&jobs));

        let mut cyclic = job_blocks(&workflow)?;
        cyclic.insert("checked-policy".into(), "\n    needs: controls\n".into());
        assert!(!is_acyclic(&cyclic));
        Ok(())
    }

    #[test]
    fn foundation_handoff_and_cache_guards_pass_and_reject_mutations() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_foundation_handoff(&root, false)?;
        verify_foundation_handoff(&root, true)?;

        let workflow = read_normalized(&root, ".github/workflows/foundation.yml")?;
        let mut jobs = job_blocks(&workflow)?;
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
            let original = &jobs["model-acceptance-owner"];
            let mutated = original.replace(old, new);
            assert_ne!(&mutated, original, "mutation had no effect for {old}");
            let mut changed = jobs.clone();
            changed.insert("model-acceptance-owner".into(), mutated);
            assert!(check_model_acceptance_owner(&workflow, &changed, false).is_err());
        }
        let wrong_default = workflow.replace(
            "default: bonsai25-pq2-no-adapter-row4",
            "default: bonsai25-ptq1-no-adapter-row4",
        );
        assert_ne!(wrong_default, workflow);
        assert!(check_model_acceptance_owner(&wrong_default, &jobs, false).is_err());
        let missing_daisyrose = workflow.replace(", bonsai25-pq2-daisyrose-row4", "");
        assert_ne!(missing_daisyrose, workflow);
        assert!(check_model_acceptance_owner(&missing_daisyrose, &jobs, false).is_err());
        assert!(check_model_acceptance_owner(&missing_daisyrose, &jobs, true).is_err());
        let mut missing_admission = jobs.clone();
        let package = &jobs["model-acceptance-package"];
        let without_daisyrose = package.replace("'bonsai25-pq2-daisyrose-row4' {", "'unknown' {");
        assert_ne!(&without_daisyrose, package);
        missing_admission.insert("model-acceptance-package".into(), without_daisyrose);
        assert!(check_model_acceptance_owner(&workflow, &missing_admission, true).is_err());
        let prior_workflow = missing_daisyrose
            .lines()
            .filter(|line| !line.contains("'bonsai25-pq2-daisyrose-row4' {"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            check_model_acceptance_owner(&prior_workflow, &job_blocks(&prior_workflow)?, true)
                .is_ok()
        );
        let checker = &jobs["daisyrose-checker-package"];
        let helper_title = format!("      - {DAISYROSE_HELPER_STEP}");
        let disabled_helper =
            checker.replace(&helper_title, &format!("{helper_title}\n        if: false"));
        assert_ne!(&disabled_helper, checker);
        assert!(check_daisyrose_helper_upload(&workflow, &disabled_helper, true).is_err());
        let (before_helper, rest) = checker
            .split_once(&helper_title)
            .ok_or("Missing helper upload.")?;
        let (_, after_helper) = rest
            .split_once("\n      - ")
            .ok_or("Missing checker receipt upload.")?;
        let missing_helper = format!("{before_helper}      - {after_helper}");
        assert!(check_daisyrose_helper_upload(&workflow, &missing_helper, true).is_err());
        assert!(check_daisyrose_helper_upload(&prior_workflow, &missing_helper, true).is_ok());
        let mut changed = jobs.clone();
        let original = &jobs["model-acceptance-package"];
        let mutated = original.replace(
            "default { throw 'Select a supported Bonsai 2.5 owner profile.' }",
            "default { 'Unexpected workload' }",
        );
        assert_ne!(&mutated, original);
        changed.insert("model-acceptance-package".into(), mutated);
        assert!(check_model_acceptance_owner(&workflow, &changed, false).is_err());
        let foundation = &jobs["foundation"];
        let mut parts = split_steps(foundation, "\n      - ");
        let guard = parts.remove(0);
        let prefix = foundation.split("\n      - ").next().unwrap_or_default();
        assert!(
            check_foundation_planner_guard(&format!(
                "{prefix}\n      - {}",
                parts.join("\n      - ")
            ))
            .is_err()
        );
        assert!(
            check_foundation_planner_guard(&foundation.replace(
                "needs.changes.result != 'success'",
                "needs.changes.result == 'failure'"
            ))
            .is_err()
        );
        assert!(
            check_foundation_planner_guard(
                &foundation.replace("          throw ", "          Write-Output ")
            )
            .is_err()
        );
        for value in ["true", "${{ false }}"] {
            assert!(
                check_foundation_planner_guard(&foundation.replace(
                    "        shell: pwsh",
                    &format!("        continue-on-error: {value}\n        shell: pwsh")
                ))
                .is_err()
            );
        }
        let _ = guard;

        for (job, step, command) in [
            (
                "changes",
                "impact",
                "cargo +nightly-2026-11-29 run --locked",
            ),
            (
                "orchestration",
                "ci-regressions",
                "cargo +nightly-2026-11-29 test --locked",
            ),
        ] {
            let block = &jobs[job];
            for (old, new) in [
                ("!cancelled()", "always()"),
                ("steps.cargo-cache.outputs.cache-hit != 'true'", "true"),
                ("steps.cargo-cache.outcome == 'success'", "true"),
                (
                    "        continue-on-error: true",
                    "        continue-on-error: false",
                ),
            ] {
                let mutated = block.replace(old, new);
                assert_ne!(&mutated, block, "mutation had no effect for {old}");
                assert!(check_foundation_linux_cache(&mutated, step, command).is_err());
            }
            let mutated = block.replace(
                &format!("steps.{step}.outcome == 'failure'"),
                &format!("steps.{step}.outcome == 'skipped'"),
            );
            assert_ne!(&mutated, block);
            assert!(check_foundation_linux_cache(&mutated, step, command).is_err());
        }

        jobs.remove("tools-package");
        assert!(!is_acyclic(&jobs));
        let mut cyclic = job_blocks(&workflow)?;
        cyclic.insert(
            "tools-package".into(),
            "\n    needs: tools-references\n".into(),
        );
        assert!(!is_acyclic(&cyclic));
        Ok(())
    }

    #[test]
    fn ci_bootstrap_and_source_checks_contracts_pass_and_reject_mutations() -> Result<()> {
        let root = crate::command::test_workspace_root();
        verify_ci_bootstrap_codegen(&root)?;
        verify_source_checks_workflow(&root)?;

        let ci_tool = read_normalized(&root, ".github/actions/ci-tool/action.yml")?;
        let escaped = ci_tool.replacen(
            "CARGO_PROFILE_RELEASE_OPT_LEVEL: '0'",
            "CARGO_PROFILE_RELEASE_OPT_LEVEL: '3'",
            1,
        );
        assert!(check_ci_bootstrap_action(&escaped).is_err());

        let source_checks = read_normalized(&root, ".github/workflows/source-checks.yml")?;
        let foundation = read_normalized(&root, ".github/workflows/foundation.yml")?;
        let filtered = foundation.replacen(
            "  push:\n    branches: [main]\n",
            "  push:\n    branches: [main]\n    paths: ['src/**']\n",
            1,
        );
        if filtered != foundation {
            assert!(check_source_checks_files(&source_checks, &filtered).is_err());
        }
        assert!(
            check_source_checks_files(
                &source_checks.replace("          exit 1", "          exit 0"),
                &foundation
            )
            .is_err()
        );
        Ok(())
    }
}
