//! Hosted native-model artifact selection and fixed fixture inventory.

use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{Read as _, Write as _},
    path::PathBuf,
};

const MODEL_FREE_CASES: &[&str] = &[
    "native_bonsai25_lifecycle_uses_explicit_adapter_free_cpu_profile",
    "native_owned_resource_receipt_preserves_scopes_and_missing_queries",
    "native_acceptance_requires_framed_terminal_generation",
    "native_acceptance_distinguishes_output_usage_from_delta_count",
    "native_lifecycle_observations_separate_generation_usage_and_owned_cleanup",
    "native_stalled_consumer_retains_fragmented_prefix_connection_until_dropped",
    "native_stalled_consumer_rejects_error_or_unframed_stream_headers",
    "native_case_budget_rejects_missing_unbounded_and_malformed_allowances",
    "native_case_budget_extension_requires_a_valid_predeclared_total",
    "native_case_budget_cancels_owned_tasks_before_followup",
];
const IGNORED_CASES: &[&str] = &[super::BONSAI25_CASE];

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

fn inventory(lines: &[String]) -> crate::Result<Value> {
    if lines.len() > 16_384 || lines.iter().any(|line| line.len() > 4096) {
        return Err("Hosted acceptance case inventory exceeds its bound.".into());
    }
    let mut seen = BTreeSet::new();
    for line in lines {
        if line.ends_with(": test") && !seen.insert(line.as_str()) {
            return Err("Hosted acceptance inventory duplicates a case.".into());
        }
    }
    for case in MODEL_FREE_CASES.iter().chain(IGNORED_CASES) {
        if !seen.contains(format!("{case}: test").as_str()) {
            return Err(format!(
                "Required hosted acceptance case was not found: {case}"
            ));
        }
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

fn package(request: &Value) -> crate::Result<Value> {
    if !cfg!(windows)
        || std::env::consts::ARCH != "aarch64"
        || std::env::var("RUNNER_ENVIRONMENT").as_deref() != Ok("github-hosted")
    {
        return Err("Acceptance package publication requires hosted Windows ARM64.".into());
    }
    let root = PathBuf::from(text(request, "packageDirectory")?);
    bonsai_artifacts::validate_external_path(&root).map_err(|error| error.to_string())?;
    let names = [
        "native-model-acceptance.exe",
        "bonsai-tools.exe",
        "bonsai-ci.exe",
        "strict-release-analyzers.json",
        "workflow-contract.json",
    ];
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
        let (bytes, hash) = digest(&root.join(name))?;
        files.push(json!({"Name":name,"Bytes":bytes,"Sha256":hash}));
    }
    let mut receipt = json!({"SchemaVersion":2,"Revision":std::env::var("GITHUB_SHA").unwrap_or_default(),"RunId":std::env::var("GITHUB_RUN_ID").unwrap_or_default(),"RunAttempt":std::env::var("GITHUB_RUN_ATTEMPT").unwrap_or_default(),"Toolchain":"nightly-2026-11-29-aarch64-pc-windows-msvc","CompilerIdentity":text(request,"compilerIdentity")?,"ToolsSourceId":text(request,"toolsSourceId")?,"Files":files,"ModelExecuted":false});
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

pub(super) fn run(request: &Value) -> crate::Result<Value> {
    match text(request, "operation")? {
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
        ),
        "hosted-package" => package(request),
        _ => Err("Unknown hosted acceptance operation.".into()),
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
        assert_eq!(MODEL_FREE_CASES.len(), 10);
        assert_eq!(IGNORED_CASES, &[super::super::BONSAI25_CASE]);
        let mut valid = MODEL_FREE_CASES
            .iter()
            .chain(IGNORED_CASES)
            .map(|name| format!("{name}: test"))
            .collect::<Vec<_>>();
        inventory(&valid)?;
        valid.pop();
        assert!(inventory(&valid).is_err());
        valid.push(format!("{}: test", IGNORED_CASES[0]));
        valid.push(valid[0].clone());
        assert!(inventory(&valid).is_err());
        Ok(())
    }
}
