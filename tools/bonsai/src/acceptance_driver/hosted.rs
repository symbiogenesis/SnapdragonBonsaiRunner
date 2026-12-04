//! Hosted native-model artifact selection and fixed fixture inventory.

use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{Read as _, Write as _},
    path::PathBuf,
    process::Command,
};

const MODEL_FREE_CASES: &[&str] = &[
    "native_bonsai25_lifecycle_uses_explicit_adapter_free_cpu_profile",
    "native_daisyrose_service_selects_base_matched_auto_attach",
    "native_owned_resource_receipt_preserves_scopes_and_missing_queries",
    "native_acceptance_requires_framed_terminal_generation",
    "native_acceptance_distinguishes_output_usage_from_delta_count",
    "native_lifecycle_observations_separate_generation_usage_and_owned_cleanup",
    "native_stalled_consumer_retains_fragmented_prefix_connection_until_dropped",
    "native_stalled_consumer_rejects_error_or_unframed_stream_headers",
    "native_case_budget_rejects_missing_unbounded_and_malformed_allowances",
    "native_case_budget_extension_requires_a_valid_predeclared_total",
    "native_case_budget_cancels_owned_tasks_before_followup",
    "ptq1::context_probe_reaches_exact_count_within_canonical_cap",
];
const IGNORED_CASES: &[&str] = &[
    super::BONSAI25_CASE,
    super::DAISYROSE_CASE,
    super::PTQ1_CASE,
];
const PACKAGES: [&str; 3] = ["bonsai-broker", "bonsai-chat", "bonsai-tools"];
const PHASES: [&str; 2] = ["clippy", "build"];

fn text<'a>(request: &'a Value, key: &str) -> crate::Result<&'a str> {
    request[key]
        .as_str()
        .ok_or_else(|| format!("Missing hosted acceptance string: {key}"))
}

fn artifact(raw: &[u8]) -> crate::Result<Value> {
    if raw.len() > 16 * 1024 * 1024 {
        return Err("Cargo artifact messages exceed their byte bound.".into());
    }
    let raw = std::str::from_utf8(raw).map_err(|error| error.to_string())?;
    let mut selected = None;
    for line in raw.lines().filter(|line| !line.trim().is_empty()) {
        let message: Value = serde_json::from_str(line).map_err(|error| error.to_string())?;
        if message["reason"] == "compiler-artifact"
            && message["target"]["name"] == "native_model"
            && !message["executable"].is_null()
        {
            let executable = PathBuf::from(text(&message, "executable")?);
            if !executable.is_absolute()
                || !message["target"]["kind"]
                    .as_array()
                    .is_some_and(|kinds| kinds.iter().any(|kind| kind == "test"))
                || selected.replace(executable).is_some()
            {
                return Err("Exactly one native_model test binary is required.".into());
            }
        }
    }
    Ok(json!({"Executable":selected.ok_or("Exactly one native_model test binary is required.")?}))
}

fn test_names(lines: &[String]) -> crate::Result<BTreeSet<&str>> {
    if lines.len() > 16_384 || lines.iter().any(|line| line.len() > 4096) {
        return Err("Hosted acceptance case inventory exceeds its bound.".into());
    }
    let mut seen = BTreeSet::new();
    for line in lines {
        if let Some(name) = line.strip_suffix(": test")
            && !seen.insert(name)
        {
            return Err("Hosted acceptance inventory duplicates a case.".into());
        }
    }
    Ok(seen)
}

fn inventory(lines: &[String], ignored: &[String]) -> crate::Result<Value> {
    let expected = MODEL_FREE_CASES
        .iter()
        .chain(IGNORED_CASES)
        .copied()
        .collect();
    if test_names(lines)? != expected
        || test_names(ignored)? != IGNORED_CASES.iter().copied().collect()
    {
        return Err("Hosted acceptance case or ignored-case inventory differs.".into());
    }
    Ok(
        json!({"ModelFreeCases":MODEL_FREE_CASES,"IgnoredCases":IGNORED_CASES,"ModelFreeCount":MODEL_FREE_CASES.len(),"IgnoredCount":IGNORED_CASES.len()}),
    )
}

fn digest(path: &std::path::Path) -> crate::Result<(u64, String)> {
    let mut file = bonsai_artifacts::open_locked_file(path).map_err(|error| error.to_string())?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    if length == 0 || length > 134_217_728 {
        return Err("Hosted acceptance file extent is invalid.".into());
    }
    let mut hash = crate::identity::Hasher::new()?;
    let mut buffer = vec![0; 65_536];
    let mut total = 0_u64;
    loop {
        let count = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        total += u64::try_from(count).map_err(|error| error.to_string())?;
        if total > length {
            return Err("Hosted acceptance file grew during publication.".into());
        }
        hash.update(&buffer[..count])?;
    }
    if total != length {
        return Err("Hosted acceptance file changed during publication.".into());
    }
    Ok((length, hash.finalize_hex()?))
}

fn read_receipt(root: &std::path::Path, name: &str) -> crate::Result<Value> {
    let file =
        bonsai_artifacts::open_locked_file(&root.join(name)).map_err(|error| error.to_string())?;
    let bytes = crate::bounded_input::read(file, 256 * 1024)
        .map_err(|error| error.into_message("Hosted preparation receipt exceeds its bound."))?;
    serde_json::from_slice(&bytes).map_err(|error| error.to_string())
}

fn verify_analyzers(analyzers: &Value, receipt: &Value) -> crate::Result<()> {
    if analyzers["SchemaVersion"] != 2
        || analyzers["Revision"] != receipt["Revision"]
        || analyzers["Toolchain"] != receipt["Toolchain"]
        || analyzers["CompilerIdentity"] != receipt["CompilerIdentity"]
        || analyzers["Success"] != true
        || analyzers["SkippedChecks"] != json!([])
    {
        return Err("Hosted strict Release check admission failed.".into());
    }
    let mut remaining: BTreeSet<_> = PHASES
        .into_iter()
        .flat_map(|phase| PACKAGES.map(|package| (phase, package)))
        .collect();
    for check in analyzers["Checks"]
        .as_array()
        .ok_or("Missing Release check results.")?
    {
        let phase = text(check, "Phase")?;
        let arguments = check["Arguments"]
            .as_array()
            .ok_or("Missing Release check arguments.")?;
        if check["Passed"] != true
            || check["ExitCode"] != 0
            || !arguments.contains(&json!("--release"))
            || !arguments
                .windows(2)
                .any(|pair| pair == [json!("--target"), json!("aarch64-pc-windows-msvc")])
            || (phase == "clippy"
                && (!arguments.contains(&json!("--all-targets"))
                    || !arguments.ends_with(&[json!("--"), json!("-D"), json!("warnings")])))
        {
            return Err("Hosted Release analyzer or link result differs.".into());
        }
        for package in check["Packages"]
            .as_array()
            .filter(|list| !list.is_empty())
            .ok_or("Missing checked packages.")?
        {
            if !remaining.remove(&(phase, package.as_str().unwrap_or_default())) {
                return Err("Hosted Release check package or phase differs.".into());
            }
        }
    }
    if !remaining.is_empty() {
        return Err("Hosted strict Release check selection is incomplete.".into());
    }
    Ok(())
}

fn verify_controls(controls: &Value, receipt: &Value) -> crate::Result<()> {
    if controls["SchemaVersion"] != 2
        || controls["Kind"] != "bonsai25-acceptance-hosted-controls"
        || controls["Revision"] != receipt["Revision"]
        || controls["RunId"] != receipt["RunId"]
        || controls["RunAttempt"] != receipt["RunAttempt"]
        || controls["IgnoredCases"] != json!(IGNORED_CASES)
    {
        return Err("Hosted case receipt identity differs.".into());
    }
    let results = controls["ModelFreeCases"]
        .as_array()
        .ok_or("Missing hosted case results.")?;
    if results.len() != MODEL_FREE_CASES.len()
        || !results
            .iter()
            .zip(MODEL_FREE_CASES)
            .all(|(result, name)| result["Name"] == *name && result["Passed"] == 1)
    {
        return Err("Hosted model-free case results differ.".into());
    }
    Ok(())
}

pub(super) fn verify_receipts(root: &std::path::Path, receipt: &Value) -> crate::Result<()> {
    verify_analyzers(
        &read_receipt(root, "strict-release-analyzers.json")?,
        receipt,
    )?;
    verify_controls(&read_receipt(root, "workflow-contract.json")?, receipt)
}

fn package(request: &Value) -> crate::Result<Value> {
    if !cfg!(windows)
        || std::env::consts::ARCH != "aarch64"
        || std::env::var("RUNNER_ENVIRONMENT").as_deref() != Ok("github-hosted")
    {
        return Err("Acceptance package publication requires hosted Windows ARM64.".into());
    }
    let root = PathBuf::from(text(request, "packageDirectory")?);
    bonsai_artifacts::validate_external_path(&root).map_err(|error| error.to_string())?;
    let names = super::PACKAGE_FILES;
    let actual = fs::read_dir(&root)
        .map_err(|error| error.to_string())?
        .map(|entry| {
            entry.map_err(|error| error.to_string()).and_then(|entry| {
                let metadata =
                    fs::symlink_metadata(entry.path()).map_err(|error| error.to_string())?;
                if !metadata.is_file() || bonsai_artifacts::is_redirect(&metadata) {
                    return Err("Redirected or nested acceptance package entry.".into());
                }
                entry
                    .file_name()
                    .into_string()
                    .map_err(|_| "Invalid acceptance package member name.".into())
            })
        })
        .collect::<crate::Result<BTreeSet<_>>>()?;
    if actual.iter().map(String::as_str).collect::<BTreeSet<_>>() != names.iter().copied().collect()
    {
        return Err("Hosted acceptance package requires exactly its five selected files before receipt publication.".into());
    }
    let mut files = Vec::new();
    for name in names {
        let path = root.join(name);
        if name.ends_with(".exe") {
            crate::startup_cache::assert_arm64(&path)?;
        }
        let (bytes, hash) = digest(&path)?;
        files.push(json!({"Name":name,"Bytes":bytes,"Sha256":hash}));
    }
    let mut receipt = json!({"SchemaVersion":2,"Revision":std::env::var("GITHUB_SHA").unwrap_or_default(),"RunId":std::env::var("GITHUB_RUN_ID").unwrap_or_default(),"RunAttempt":std::env::var("GITHUB_RUN_ATTEMPT").unwrap_or_default(),"Toolchain":super::TOOLCHAIN,"CompilerIdentity":text(request,"compilerIdentity")?,"ToolsSourceId":text(request,"toolsSourceId")?,"Files":files,"ModelExecuted":false});
    super::package_identity(
        &receipt,
        text(&receipt, "Revision")?,
        text(&receipt, "RunId")?,
        text(&receipt, "RunAttempt")?,
    )?;
    if !crate::identity::is_lower_hex(text(&receipt, "Revision")?, 40)
        || text(&receipt, "RunId")?.is_empty()
        || text(&receipt, "RunAttempt")?.is_empty()
    {
        return Err("Hosted acceptance source/run identity is missing.".into());
    }
    verify_receipts(&root, &receipt)?;
    let destination = root.join("receipt.json");
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)
        .map_err(|error| error.to_string())?;
    serde_json::to_writer_pretty(&mut output, &receipt).map_err(|error| error.to_string())?;
    output
        .write_all(b"\n")
        .and_then(|()| output.sync_all())
        .map_err(|error| error.to_string())?;
    receipt["ReceiptPath"] = json!(destination);
    Ok(receipt)
}

fn check_hosted_prepare_env(get: impl Fn(&str) -> Option<String>) -> crate::Result<()> {
    let exact = [
        ("GITHUB_ACTIONS", "true"),
        ("RUNNER_ENVIRONMENT", "github-hosted"),
        ("RUNNER_OS", "Windows"),
        ("RUNNER_ARCH", "ARM64"),
        ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
        ("GITHUB_REF", "refs/heads/main"),
    ];
    if exact
        .into_iter()
        .any(|(key, expected)| get(key).as_deref() != Some(expected))
    {
        return Err(
            "Model acceptance preparation requires the main-only hosted Windows ARM64 job.".into(),
        );
    }
    Ok(())
}

fn build_workflow_contract(
    revision: &str,
    run_id: &str,
    run_attempt: &str,
    results: &[Value],
) -> Value {
    json!({
        "SchemaVersion": 2,
        "Kind": "bonsai25-acceptance-hosted-controls",
        "Revision": revision,
        "RunId": run_id,
        "RunAttempt": run_attempt,
        "ModelFreeCases": results,
        "IgnoredCases": IGNORED_CASES,
    })
}

fn setting(request: &Value, key: &str, env_name: &str) -> crate::Result<String> {
    if let Some(value) = request[key].as_str().filter(|value| !value.is_empty()) {
        return Ok(value.to_owned());
    }
    std::env::var(env_name)
        .ok()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("Missing hosted acceptance setting: {key} ({env_name})"))
}

fn split_lines(bytes: &[u8]) -> crate::Result<Vec<String>> {
    let text = std::str::from_utf8(bytes).map_err(|error| error.to_string())?;
    Ok(text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_owned())
        .filter(|line| !line.is_empty())
        .collect())
}

fn prepare(request: &Value) -> crate::Result<Value> {
    check_hosted_prepare_env(|key| std::env::var(key).ok())?;
    let target = setting(request, "target", "ACCEPTANCE_TARGET")?;
    let analyzers_dir = PathBuf::from(setting(
        request,
        "analyzersDirectory",
        "ACCEPTANCE_ANALYZERS",
    )?);
    let package_dir = PathBuf::from(setting(request, "packageDirectory", "ACCEPTANCE_PACKAGE")?);
    let tools_path = PathBuf::from(setting(request, "toolsPath", "BONSAI_TOOLS_PATH")?);
    let ci_path = PathBuf::from(setting(request, "ciPath", "BONSAI_CI_PATH")?);
    let tools_source_id = setting(request, "toolsSourceId", "BONSAI_TOOLS_SOURCE_ID")?;
    let revision = setting(request, "revision", "GITHUB_SHA")?;
    let run_id = setting(request, "runId", "GITHUB_RUN_ID")?;
    let run_attempt = setting(request, "runAttempt", "GITHUB_RUN_ATTEMPT")?;

    let analyzers = read_receipt(&analyzers_dir, "rust-checks.json")?;
    let toolchain = text(&analyzers, "Toolchain")?;
    let compiler_identity = text(&analyzers, "CompilerIdentity")?;
    if !crate::identity::is_lower_hex(&tools_source_id, 64) {
        return Err("Hosted acceptance requires a 64-hex BONSAI_TOOLS_SOURCE_ID.".into());
    }

    let cargo_output = Command::new("cargo")
        .env("CARGO_TARGET_DIR", &target)
        .env("CARGO_BUILD_BUILD_DIR", &target)
        .args([
            &format!("+{toolchain}"),
            "test",
            "--locked",
            "--release",
            "--target",
            "aarch64-pc-windows-msvc",
            "--no-run",
            "--message-format=json-render-diagnostics",
            "--package",
            "bonsai-broker",
            "--test",
            "native_model",
        ])
        .output()
        .map_err(|error| format!("Cannot run cargo for hosted native_model build: {error}"))?;
    if !cargo_output.status.success() {
        let stderr = String::from_utf8_lossy(&cargo_output.stderr);
        return Err(format!("Hosted native_model compilation failed: {stderr}"));
    }
    let selected = artifact(&cargo_output.stdout)?;
    let executable = PathBuf::from(text(&selected, "Executable")?);

    let list_output = Command::new(&executable)
        .arg("--list")
        .output()
        .map_err(|error| error.to_string())?;
    if !list_output.status.success() {
        return Err("Hosted native_model --list failed.".into());
    }
    let ignored_output = Command::new(&executable)
        .args(["--list", "--ignored"])
        .output()
        .map_err(|error| error.to_string())?;
    if !ignored_output.status.success() {
        return Err("Hosted native_model --list --ignored failed.".into());
    }
    let listed_lines = split_lines(&list_output.stdout)?;
    let ignored_lines = split_lines(&ignored_output.stdout)?;
    let inv = inventory(&listed_lines, &ignored_lines)?;
    let cases = inv["ModelFreeCases"]
        .as_array()
        .ok_or("Missing ModelFreeCases from inventory.")?;

    let mut results = Vec::with_capacity(cases.len());
    for case_value in cases {
        let case = case_value
            .as_str()
            .ok_or("Model-free case name must be a string.")?;
        let test_output = Command::new(&executable)
            .args([case, "--exact"])
            .output()
            .map_err(|error| error.to_string())?;
        let code = test_output
            .status
            .code()
            .ok_or("Hosted acceptance test terminated by signal.")?;
        let lines = split_lines(&test_output.stdout)?;
        let guard_request = serde_json::to_string(&json!({
            "operation": "test-output",
            "output": lines,
            "exitCode": code,
            "expectedPassed": 1,
            "expectedCase": case,
        }))
        .map_err(|error| error.to_string())?;
        let proof_output = Command::new(&ci_path)
            .args(["native-acceptance-guard", "--json", &guard_request])
            .output()
            .map_err(|error| format!("Cannot run native-acceptance-guard: {error}"))?;
        if !proof_output.status.success() {
            let stderr = String::from_utf8_lossy(&proof_output.stderr);
            return Err(format!(
                "Hosted acceptance case `{case}` failed guard verification: {stderr}"
            ));
        }
        let proof: Value = serde_json::from_slice(&proof_output.stdout)
            .map_err(|error| format!("Malformed native-acceptance-guard output: {error}"))?;
        let passed = proof["Passed"]
            .as_u64()
            .ok_or("native-acceptance-guard missing Passed count.")?;
        results.push(json!({"Name": case, "Passed": passed}));
    }

    bonsai_artifacts::validate_external_path(&package_dir).map_err(|error| error.to_string())?;
    fs::create_dir_all(&package_dir).map_err(|error| error.to_string())?;
    for (src, name) in [
        (executable.as_path(), "native-model-acceptance.exe"),
        (tools_path.as_path(), "bonsai-tools.exe"),
        (ci_path.as_path(), "bonsai-ci.exe"),
    ] {
        fs::copy(src, package_dir.join(name)).map_err(|error| error.to_string())?;
    }
    fs::copy(
        analyzers_dir.join("rust-checks.json"),
        package_dir.join("strict-release-analyzers.json"),
    )
    .map_err(|error| error.to_string())?;
    let contract = build_workflow_contract(&revision, &run_id, &run_attempt, &results);
    let mut contract_bytes =
        serde_json::to_vec_pretty(&contract).map_err(|error| error.to_string())?;
    contract_bytes.push(b'\n');
    crate::fs_guard::write_atomic_bytes(
        &package_dir.join("workflow-contract.json"),
        &contract_bytes,
    )
    .map_err(|error| error.to_string())?;

    package(&json!({
        "operation": "hosted-package",
        "packageDirectory": package_dir,
        "compilerIdentity": compiler_identity,
        "toolsSourceId": tools_source_id,
    }))
}

pub(super) fn run(operation: &str, request: &Value) -> crate::Result<Value> {
    match operation {
        "hosted-artifact" => {
            let path = PathBuf::from(text(request, "messagesPath")?);
            let file = File::open(path).map_err(|error| error.to_string())?;
            artifact(
                &crate::bounded_input::read(file, 16 * 1024 * 1024).map_err(|error| {
                    error.into_message("Cargo artifact messages exceed their byte bound.")
                })?,
            )
        }
        "hosted-inventory" => inventory(
            &serde_json::from_value::<Vec<String>>(request["outputLines"].clone())
                .map_err(|error| error.to_string())?,
            &serde_json::from_value::<Vec<String>>(request["ignoredLines"].clone())
                .map_err(|error| error.to_string())?,
        ),
        "hosted-package" => package(request),
        "hosted-prepare" => prepare(request),
        _ => Err("Unknown acceptance-driver operation.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn artifact_selection_requires_one_exact_native_model_test() -> crate::Result<()> {
        let executable = std::env::temp_dir().join("native-model.exe");
        let valid=json!({"reason":"compiler-artifact","target":{"name":"native_model","kind":["test"]},"executable":executable}).to_string();
        assert_eq!(artifact(valid.as_bytes())?["Executable"], json!(executable));
        for changed in [
            String::new(),
            format!("{valid}\n{valid}"),
            valid.replace("\"test\"", "\"bin\""),
            valid.replace("native_model", "different"),
            "{bad-json}".into(),
        ] {
            assert!(artifact(changed.as_bytes()).is_err());
        }
        Ok(())
    }
    #[test]
    fn full_hosted_inventory_is_admitted_before_any_selected_test() -> crate::Result<()> {
        assert_eq!(MODEL_FREE_CASES.len(), 12);
        assert_eq!(
            IGNORED_CASES,
            &[
                super::super::BONSAI25_CASE,
                super::super::DAISYROSE_CASE,
                super::super::PTQ1_CASE,
            ]
        );
        let mut valid = MODEL_FREE_CASES
            .iter()
            .chain(IGNORED_CASES)
            .map(|name| format!("{name}: test"))
            .collect::<Vec<_>>();
        let ignored = IGNORED_CASES
            .iter()
            .map(|name| format!("{name}: test"))
            .collect::<Vec<_>>();
        inventory(&valid, &ignored)?;
        assert!(inventory(&valid, &ignored[..1]).is_err());
        let removed = valid
            .pop()
            .ok_or("Hosted test inventory fixture is empty.")?;
        assert!(inventory(&valid, &ignored).is_err());
        valid.push(removed);
        valid.push("unexpected_case: test".into());
        assert!(inventory(&valid, &ignored).is_err());
        valid.pop();
        valid.push(valid[0].clone());
        assert!(inventory(&valid, &ignored).is_err());
        Ok(())
    }

    #[test]
    fn hosted_receipts_require_exact_source_and_all_positive_results() -> crate::Result<()> {
        let receipt = json!({
            "Revision": "revision", "RunId": "42", "RunAttempt": "1",
            "Toolchain": super::super::TOOLCHAIN, "CompilerIdentity": "compiler",
        });
        let mut checks = json!({
            "SchemaVersion": 2, "Revision": receipt["Revision"],
            "Toolchain": receipt["Toolchain"], "CompilerIdentity": receipt["CompilerIdentity"],
            "Success": true, "SkippedChecks": [],
            "Checks": [
                {"Phase": "clippy", "Packages": PACKAGES, "Passed": true, "ExitCode": 0,
                 "Arguments": ["--target", "aarch64-pc-windows-msvc", "--release",
                               "--all-targets", "--", "-D", "warnings"]},
                {"Phase": "build", "Packages": PACKAGES, "Passed": true, "ExitCode": 0,
                 "Arguments": ["--target", "aarch64-pc-windows-msvc", "--release"]},
            ]
        });
        verify_analyzers(&checks, &receipt)?;
        checks["Checks"][0]["Packages"] = json!(["bonsai-chat", "bonsai-broker"]);
        assert!(verify_analyzers(&checks, &receipt).is_err());

        let results: Vec<_> = MODEL_FREE_CASES
            .iter()
            .map(|name| json!({"Name": name, "Passed": 1}))
            .collect();
        let mut cases = json!({
            "SchemaVersion": 2, "Kind": "bonsai25-acceptance-hosted-controls",
            "Revision": "revision", "RunId": "42", "RunAttempt": "1",
            "IgnoredCases": IGNORED_CASES, "ModelFreeCases": results,
        });
        verify_controls(&cases, &receipt)?;
        cases["ModelFreeCases"][0]["Passed"] = json!(0);
        assert!(verify_controls(&cases, &receipt).is_err());
        Ok(())
    }

    #[test]
    fn hosted_prepare_env_guard_and_contract_builder_enforce_main_arm64() -> crate::Result<()> {
        let valid = [
            ("GITHUB_ACTIONS", "true"),
            ("RUNNER_ENVIRONMENT", "github-hosted"),
            ("RUNNER_OS", "Windows"),
            ("RUNNER_ARCH", "ARM64"),
            ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
            ("GITHUB_REF", "refs/heads/main"),
        ];
        fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        check_hosted_prepare_env(lookup(&valid))?;
        for idx in 0..valid.len() {
            let mut mutated = valid;
            mutated[idx].1 = "other";
            assert!(check_hosted_prepare_env(lookup(&mutated)).is_err());
        }

        let results: Vec<_> = MODEL_FREE_CASES
            .iter()
            .map(|name| json!({"Name": name, "Passed": 1}))
            .collect();
        let contract = build_workflow_contract(&"a".repeat(40), "42", "1", &results);
        let receipt = json!({
            "Revision": "a".repeat(40),
            "RunId": "42",
            "RunAttempt": "1",
        });
        verify_controls(&contract, &receipt)?;
        assert_eq!(
            split_lines(b"first\r\n\nsecond\n")?,
            vec!["first".to_owned(), "second".to_owned()]
        );
        Ok(())
    }
}
