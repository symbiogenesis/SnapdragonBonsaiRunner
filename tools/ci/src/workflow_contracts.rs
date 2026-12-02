//! Hosted workflow, handoff, concurrency and cache-contract verification.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use crate::Result;

const USAGE: &str = "Usage: bonsai-ci workflow-contracts [--root PATH] [--suite all|device-concurrency|hexagon-handoff]";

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
            Ok("Verified device concurrency and Hexagon handoff contracts.".into())
        }
        "device-concurrency" => {
            verify_device_concurrency(&root)?;
            Ok("Verified device concurrency workflow contracts.".into())
        }
        "hexagon-handoff" => {
            verify_hexagon_handoff(&root)?;
            Ok("Verified Hexagon qualification handoff contracts.".into())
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
                headers.push((name.to_owned(), offset + line.len()));
            }
        }
        offset += line.len();
    }
    let mut blocks = BTreeMap::new();
    for (idx, (name, start)) in headers.iter().enumerate() {
        let end = headers
            .get(idx + 1)
            .map_or(body.len(), |(_, next)| *next - line_header_len(body, *next));
        blocks.insert(name.clone(), body[*start..end].to_owned());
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
        "BONSAI_TOOLS_TARGET=$(Join-Path $env:RUNNER_TEMP 'SwiftBonsai-PackagedTools')",
    ] {
        require_contains(controls, fragment, "controls build")?;
    }
    let binder = jobs
        .get("artifact-binder")
        .ok_or("missing artifact-binder")?;
    for fragment in [
        "operation = 'build-packed-artifact'",
        "buildTargetDirectory = (Join-Path $env:RUNNER_TEMP 'SwiftBonsai-Hexagon-Artifact-Target')",
        "outputDirectory = (Join-Path $env:RUNNER_TEMP 'SwiftBonsai-Hexagon-Artifact')",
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
}
