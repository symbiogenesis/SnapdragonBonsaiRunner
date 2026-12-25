//! Bounded read-only inspection of Foundation archive JSON receipts and local review receipts.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::path::Path;

use bonsai_native_hash::Hasher;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use zip::{CompressionMethod, ZipArchive};

use super::artifacts::ArchiveVerification;
use super::{PrismRuntimePin, Result, Run};
use crate::impact::workspace::{is_link, is_lower_hex, validate_repo_relative_path};

pub(super) const MAX_ARCHIVE_ENTRIES: usize = 256;
pub(super) const MAX_RECEIPT_BYTES: u64 = 4 * 1024 * 1024;
const MAX_INNER_BUNDLE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_REVIEW_ENTRIES: usize = 256;
const MAX_REVIEW_DEPTH: usize = 4;

struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ValueVisitor;

        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = UniqueValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value without duplicate object keys")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Bool(value)))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Number(value.into())))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Number(value.into())))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<Self::Value, E> {
                serde_json::Number::from_f64(value)
                    .map(|number| UniqueValue(Value::Number(number)))
                    .ok_or_else(|| de::Error::custom("non-finite JSON number"))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::String(value.to_owned())))
            }

            fn visit_string<E: de::Error>(
                self,
                value: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::String(value)))
            }

            fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Null))
            }

            fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueValue(Value::Null))
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<UniqueValue>()? {
                    items.push(item.0);
                }
                Ok(UniqueValue(Value::Array(items)))
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut object = Map::new();
                while let Some((key, value)) = map.next_entry::<String, UniqueValue>()? {
                    if object.insert(key.clone(), value.0).is_some() {
                        return Err(de::Error::custom(format!("Duplicate JSON key: {key}")));
                    }
                }
                Ok(UniqueValue(Value::Object(object)))
            }
        }

        deserializer.deserialize_any(ValueVisitor)
    }
}

fn parse_unique_json_value(bytes: &[u8]) -> Result<Value> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| format!("JSON receipt is not valid UTF-8: {error}"))?;
    let parsed: UniqueValue =
        serde_json::from_str(text).map_err(|error| format!("Malformed JSON receipt: {error}"))?;
    Ok(parsed.0)
}

pub(super) fn parse_unique_json(bytes: &[u8]) -> Result<Map<String, Value>> {
    match parse_unique_json_value(bytes)? {
        Value::Object(object) => Ok(object),
        _ => Err("JSON receipt root must be a JSON object.".into()),
    }
}

fn open_plain_file(path: &Path, max_bytes: u64) -> io::Result<File> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || is_link(&metadata) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Expected a plain regular file.",
        ));
    }
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(1).custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = options.open(path)?;
    let reopened = file.metadata()?;
    if !reopened.is_file() || is_link(&reopened) || reopened.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "File is redirected or exceeds its byte bound.",
        ));
    }
    Ok(file)
}

fn read_bounded_plain_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let file = open_plain_file(path, max_bytes).map_err(|error| error.to_string())?;
    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if metadata.len() == 0 {
        return Err("Receipt file is empty.".into());
    }
    crate::impact::workspace::read_bounded_stream(
        file,
        max_bytes,
        "JSON receipt exceeds 4 MiB byte bound.",
    )
}

fn read_bounded_zip_entry<R: io::Read>(
    entry: &mut R,
    declared_size: u64,
    entry_name: &str,
) -> Result<Vec<u8>> {
    if declared_size > MAX_RECEIPT_BYTES {
        return Err(format!(
            "JSON receipt '{entry_name}' exceeds 4 MiB uncompressed bound."
        ));
    }
    let capacity = usize::try_from(declared_size).map_err(|error| error.to_string())?;
    let mut output = Vec::with_capacity(capacity);
    let mut buffer = [0_u8; 16 * 1024];
    let mut total = 0_u64;
    loop {
        let count = match entry.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.to_string()),
        };
        let chunk = u64::try_from(count).map_err(|error| error.to_string())?;
        total = total
            .checked_add(chunk)
            .filter(|bytes| *bytes <= MAX_RECEIPT_BYTES && *bytes <= declared_size)
            .ok_or_else(|| {
                format!("JSON receipt '{entry_name}' uncompressed stream exceeded its bound.")
            })?;
        output.extend_from_slice(&buffer[..count]);
    }
    if total != declared_size {
        return Err(format!(
            "JSON receipt '{entry_name}' uncompressed length differs from ZIP header."
        ));
    }
    Ok(output)
}

fn unique_field<'a>(
    object: &'a Map<String, Value>,
    aliases: &[&'a str],
    label: &str,
) -> Result<Option<(&'a str, &'a Value)>> {
    let mut found: Option<(&'a str, &'a Value)> = None;
    for alias in aliases {
        if let Some(value) = object.get(*alias) {
            if let Some((previous, _)) = found {
                return Err(format!(
                    "Conflicting {label} field aliases '{previous}' and '{alias}'."
                ));
            }
            found = Some((alias, value));
        }
    }
    Ok(found)
}

fn parse_positive_u64(value: &Value, label: &str) -> Result<u64> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .filter(|parsed| *parsed > 0)
            .ok_or_else(|| format!("Invalid {label}: expected positive integer.")),
        Value::String(text) => text
            .parse::<u64>()
            .ok()
            .filter(|parsed| *parsed > 0 && parsed.to_string() == *text)
            .ok_or_else(|| format!("Invalid {label}: expected canonical positive integer.")),
        _ => Err(format!("Invalid {label}: unexpected JSON type.")),
    }
}

fn parse_non_empty_ascii(value: &Value, label: &str) -> Result<String> {
    let text = value
        .as_str()
        .map(str::trim)
        .filter(|text| {
            !text.is_empty()
                && text.len() <= 512
                && !text.bytes().any(|byte| byte.is_ascii_control())
        })
        .ok_or_else(|| format!("Invalid or empty {label}."))?;
    Ok(text.to_owned())
}

fn extract_revision(object: &Map<String, Value>) -> Result<Option<String>> {
    let Some((key, value)) = unique_field(
        object,
        &[
            "revision",
            "Revision",
            "head_sha",
            "headSha",
            "headSHA",
            "sourceRevision",
            "source_revision",
            "repositoryRevision",
        ],
        "revision",
    )?
    else {
        return Ok(None);
    };
    let sha = value
        .as_str()
        .filter(|sha| is_lower_hex(sha, 40))
        .ok_or_else(|| format!("Malformed {key} SHA-1 revision."))?;
    Ok(Some(sha.to_owned()))
}

fn extract_run_id(object: &Map<String, Value>) -> Result<Option<u64>> {
    let Some((_, value)) = unique_field(object, &["run_id", "runId", "RunId"], "runId")? else {
        return Ok(None);
    };
    parse_positive_u64(value, "runId").map(Some)
}

fn extract_run_attempt(object: &Map<String, Value>) -> Result<Option<u64>> {
    let Some((_, value)) = unique_field(
        object,
        &["run_attempt", "runAttempt", "RunAttempt"],
        "runAttempt",
    )?
    else {
        return Ok(None);
    };
    parse_positive_u64(value, "runAttempt").map(Some)
}

fn parse_bool_flag(value: &Value, allow_one: bool) -> Option<bool> {
    match value {
        Value::Bool(flag) => Some(*flag),
        Value::Number(number) if allow_one => match number.as_u64() {
            Some(1) => Some(true),
            Some(0) => Some(false),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct RunConsistency {
    toolchain: Option<(String, String)>,
    compiler_identity: Option<(String, String)>,
    workspace_sha256: Option<(String, String)>,
    lock_sha256: Option<(String, String)>,
    registry_sha256: Option<(String, String)>,
}

impl RunConsistency {
    fn observe(
        slot: &mut Option<(String, String)>,
        value: String,
        source: &str,
        label: &str,
        conflicts: &mut Vec<String>,
    ) {
        match slot {
            Some((existing, first_source)) if *existing != value => {
                conflicts.push(format!(
                    "Conflicting {label}: '{first_source}' reported '{existing}' while '{source}' reported '{value}'."
                ));
            }
            Some(_) => {}
            None => *slot = Some((value, source.to_owned())),
        }
    }

    fn record_object(
        &mut self,
        object: &Map<String, Value>,
        source: &str,
        conflicts: &mut Vec<String>,
    ) -> Result<()> {
        if let Some((_, value)) = unique_field(object, &["Toolchain", "toolchain"], "toolchain")? {
            let text = parse_non_empty_ascii(value, "Toolchain")?;
            Self::observe(&mut self.toolchain, text, source, "Toolchain", conflicts);
        }
        if let Some((_, value)) = unique_field(
            object,
            &["CompilerIdentity", "compilerIdentity"],
            "compilerIdentity",
        )? {
            let text = parse_non_empty_ascii(value, "CompilerIdentity")?;
            Self::observe(
                &mut self.compiler_identity,
                text,
                source,
                "CompilerIdentity",
                conflicts,
            );
        }
        for (aliases, label, slot) in [
            (
                &["WorkspaceSha256", "workspaceSha256"][..],
                "WorkspaceSha256",
                &mut self.workspace_sha256,
            ),
            (
                &["LockSha256", "lockSha256"][..],
                "LockSha256",
                &mut self.lock_sha256,
            ),
            (
                &["RegistrySha256", "registrySha256"][..],
                "RegistrySha256",
                &mut self.registry_sha256,
            ),
        ] {
            if let Some((_, value)) = unique_field(object, aliases, label)? {
                let hash = value
                    .as_str()
                    .filter(|sha| is_lower_hex(sha, 64))
                    .ok_or_else(|| format!("Invalid {label} SHA-256 in '{source}'."))?;
                Self::observe(slot, hash.to_owned(), source, label, conflicts);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum ReceiptRole {
    PackageReceipt,
    WorkflowContract,
    StrictAnalyzers,
    LaneChecks,
    GgufChecks,
    BuildManifest,
    Other,
}

fn classify_receipt_role(entry_path: &str, object: &Map<String, Value>) -> ReceiptRole {
    let lower = entry_path.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);
    match basename {
        "receipt.json" => ReceiptRole::PackageReceipt,
        "workflow-contract.json" => ReceiptRole::WorkflowContract,
        "strict-release-analyzers.json" => ReceiptRole::StrictAnalyzers,
        "rust-checks.json" => ReceiptRole::LaneChecks,
        "build-manifest.json" => ReceiptRole::BuildManifest,
        "checks.json"
            if object.get("kind").and_then(Value::as_str) == Some("native-gguf-integration") =>
        {
            ReceiptRole::GgufChecks
        }
        _ if basename.contains("checks") && basename.ends_with(".json") => ReceiptRole::LaneChecks,
        _ => ReceiptRole::Other,
    }
}

fn verify_identity_fields(
    object: &Map<String, Value>,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
    require_revision: bool,
    require_run_and_attempt: bool,
) -> Result<()> {
    match extract_revision(object)? {
        Some(actual) if actual != revision => {
            return Err(format!(
                "Stale or mismatched revision '{actual}' (expected '{revision}')."
            ));
        }
        None if require_revision => {
            return Err("Missing revision field in receipt.".into());
        }
        _ => {}
    }
    match extract_run_id(object)? {
        Some(actual) if actual != run_id => {
            return Err(format!(
                "Stale or mismatched runId {actual} (expected {run_id})."
            ));
        }
        None if require_run_and_attempt => {
            return Err("Missing runId/run_id field in receipt.".into());
        }
        _ => {}
    }
    match extract_run_attempt(object)? {
        Some(actual) if actual != run_attempt => {
            return Err(format!(
                "Stale or mismatched runAttempt {actual} (expected {run_attempt})."
            ));
        }
        None if require_run_and_attempt => {
            return Err("Missing runAttempt/run_attempt field in receipt.".into());
        }
        _ => {}
    }
    Ok(())
}

fn is_tools_package_v3(object: &Map<String, Value>) -> bool {
    object.get("SchemaVersion").and_then(Value::as_u64) == Some(3)
        && object.contains_key("Sha256")
        && object.contains_key("NumericSha256")
        && object.contains_key("ProbeSha256")
}

fn verify_lane_checks_object(object: &Map<String, Value>) -> Result<()> {
    if let Some((_, error_value)) = unique_field(object, &["Error", "error"], "error")?
        && !error_value.is_null()
    {
        return Err("Lane check receipt recorded an error.".into());
    }
    let success = unique_field(
        object,
        &["Success", "success", "passed", "Passed"],
        "Success",
    )?
    .and_then(|(_, value)| parse_bool_flag(value, true))
    .ok_or("Lane check receipt missing boolean Success/passed verdict.")?;
    if !success {
        return Err("Lane check receipt reported failure.".into());
    }
    if let Some((_, skipped)) = unique_field(
        object,
        &["SkippedChecks", "skippedChecks", "skipped_checks"],
        "SkippedChecks",
    )? {
        let items = skipped
            .as_array()
            .ok_or("Lane check SkippedChecks must be an array.")?;
        if !items.is_empty() {
            return Err("Lane check receipt contains skipped checks.".into());
        }
    }
    let checks = unique_field(object, &["Checks", "checks"], "Checks")?
        .and_then(|(_, value)| value.as_array())
        .ok_or("Lane check receipt missing Checks array.")?;
    if checks.is_empty() {
        return Err("Lane check receipt has an empty Checks array.".into());
    }
    if let Some((_, planned)) = unique_field(
        object,
        &["PlannedCargoInvocations", "plannedCargoInvocations"],
        "PlannedCargoInvocations",
    )? {
        let planned_count = planned
            .as_u64()
            .ok_or("Invalid PlannedCargoInvocations count.")?;
        let actual_count = u64::try_from(checks.len()).map_err(|error| error.to_string())?;
        if planned_count == 0 || planned_count != actual_count {
            return Err(format!(
                "Lane check receipt executed {actual_count} checks but planned {planned_count}."
            ));
        }
    }
    let mut seen_names = BTreeSet::new();
    for check in checks {
        let check_object = check
            .as_object()
            .ok_or("Lane check entry must be a JSON object.")?;
        let name = unique_field(check_object, &["Name", "name"], "check Name")?
            .and_then(|(_, value)| value.as_str())
            .filter(|name| !name.trim().is_empty())
            .ok_or("Lane check entry missing Name.")?;
        if !seen_names.insert(name.to_owned()) {
            return Err(format!("Duplicate lane check case '{name}'."));
        }
        if let Some((_, status)) = unique_field(check_object, &["Status", "status"], "Status")?
            && status.as_str() == Some("pending")
        {
            return Err(format!("Lane check '{name}' remained pending."));
        }
        let passed = unique_field(check_object, &["Passed", "passed"], "Passed")?
            .and_then(|(_, value)| parse_bool_flag(value, true))
            .ok_or_else(|| format!("Lane check '{name}' missing Passed flag."))?;
        if !passed {
            return Err(format!("Lane check '{name}' failed."));
        }
        if let Some((_, code)) = unique_field(
            check_object,
            &["ExitCode", "exitCode", "exit_code"],
            "ExitCode",
        )? && code.as_u64() != Some(0)
        {
            return Err(format!("Lane check '{name}' exited nonzero."));
        }
    }
    Ok(())
}

fn verify_workflow_contract_object(object: &Map<String, Value>) -> Result<()> {
    if let Some((_, value)) = unique_field(object, &["SchemaVersion", "schemaVersion"], "schema")?
        && value.as_u64().is_none_or(|version| version == 0)
    {
        return Err("Invalid workflow-contract schemaVersion.".into());
    }
    if let Some((_, value)) = unique_field(
        object,
        &["Success", "success", "passed", "Passed"],
        "passed",
    )? && parse_bool_flag(value, true) != Some(true)
    {
        return Err("Workflow contract receipt reported failure.".into());
    }
    if let Some((_, cases_value)) = unique_field(
        object,
        &["ModelFreeCases", "modelFreeCases"],
        "ModelFreeCases",
    )? {
        let cases = cases_value
            .as_array()
            .ok_or("ModelFreeCases must be an array.")?;
        if cases.is_empty() {
            return Err("ModelFreeCases must not be empty.".into());
        }
        let mut seen = BTreeSet::new();
        for case in cases {
            let case_object = case
                .as_object()
                .ok_or("Workflow contract case must be a JSON object.")?;
            let name = unique_field(case_object, &["Name", "name"], "case Name")?
                .and_then(|(_, value)| value.as_str())
                .filter(|name| !name.trim().is_empty())
                .ok_or("Workflow contract case missing Name.")?;
            if !seen.insert(name.to_owned()) {
                return Err(format!("Duplicate workflow contract case '{name}'."));
            }
            let passed = unique_field(case_object, &["Passed", "passed"], "Passed")?
                .and_then(|(_, value)| parse_bool_flag(value, true))
                .ok_or_else(|| format!("Workflow contract case '{name}' missing Passed result."))?;
            if !passed {
                return Err(format!("Workflow contract case '{name}' failed."));
            }
        }
    }
    Ok(())
}

fn verify_package_receipt_object(object: &Map<String, Value>) -> Result<()> {
    if let Some((_, value)) = unique_field(object, &["SchemaVersion", "schemaVersion"], "schema")?
        && value.as_u64().is_none_or(|version| version == 0)
    {
        return Err("Invalid package receipt schemaVersion.".into());
    }
    if let Some((_, value)) = unique_field(
        object,
        &["Success", "success", "passed", "Passed"],
        "passed",
    )? && parse_bool_flag(value, true) != Some(true)
    {
        return Err("Package receipt reported failure.".into());
    }
    if let Some((_, files_value)) = unique_field(object, &["Files", "files"], "Files")? {
        let files = files_value
            .as_array()
            .ok_or("Package receipt Files must be an array.")?;
        let mut seen = BTreeSet::new();
        for file in files {
            let file_object = file
                .as_object()
                .ok_or("Package receipt file entry must be an object.")?;
            let name = unique_field(file_object, &["Name", "name"], "file Name")?
                .and_then(|(_, value)| value.as_str())
                .filter(|name| !name.trim().is_empty())
                .ok_or("Package receipt file entry missing Name.")?;
            if !seen.insert(name.to_owned()) {
                return Err(format!("Duplicate package receipt file '{name}'."));
            }
            let digest = unique_field(file_object, &["Sha256", "sha256"], "Sha256")?
                .and_then(|(_, value)| value.as_str())
                .filter(|sha| is_lower_hex(sha, 64))
                .ok_or_else(|| format!("Invalid Sha256 digest for '{name}'."))?;
            let _ = digest;
        }
    }
    Ok(())
}

fn verify_gguf_checks_object(object: &Map<String, Value>) -> Result<()> {
    if object.get("schemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid GGUF integration receipt schemaVersion.".into());
    }
    if object.get("passed").and_then(Value::as_bool) != Some(true) {
        return Err("GGUF integration receipt did not pass.".into());
    }
    let cases = object
        .get("cases")
        .and_then(Value::as_array)
        .filter(|cases| !cases.is_empty())
        .ok_or("GGUF integration receipt missing passed cases.")?;
    let mut seen = BTreeSet::new();
    for case in cases {
        let name = case
            .as_str()
            .filter(|name| !name.trim().is_empty())
            .ok_or("GGUF integration case must be a non-empty string.")?;
        if !seen.insert(name.to_owned()) {
            return Err(format!("Duplicate GGUF integration case '{name}'."));
        }
    }
    Ok(())
}

fn verify_build_manifest_object(object: &Map<String, Value>) -> Result<()> {
    if object.get("schemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid build manifest schemaVersion.".into());
    }
    if object.get("target").and_then(Value::as_str) != Some("aarch64-pc-windows-msvc") {
        return Err("Build manifest target must be aarch64-pc-windows-msvc.".into());
    }
    if object
        .get("bytes")
        .and_then(Value::as_u64)
        .is_none_or(|b| b == 0)
    {
        return Err("Build manifest requires positive executable bytes.".into());
    }
    if !object
        .get("sha256")
        .and_then(Value::as_str)
        .is_some_and(|sha| is_lower_hex(sha, 64))
    {
        return Err("Build manifest missing valid sha256.".into());
    }
    Ok(())
}

fn verify_archive_receipt_entry(
    archive_name: &str,
    entry_path: &str,
    role: ReceiptRole,
    object: &Map<String, Value>,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
    consistency: &mut RunConsistency,
    conflicts: &mut Vec<String>,
) -> Result<()> {
    let source = format!("{archive_name}:{entry_path}");
    match role {
        ReceiptRole::PackageReceipt => {
            let require_run = !is_tools_package_v3(object);
            verify_identity_fields(object, run_id, run_attempt, revision, true, require_run)?;
            verify_package_receipt_object(object)?;
        }
        ReceiptRole::WorkflowContract => {
            verify_identity_fields(object, run_id, run_attempt, revision, true, true)?;
            verify_workflow_contract_object(object)?;
        }
        ReceiptRole::StrictAnalyzers | ReceiptRole::LaneChecks => {
            verify_identity_fields(object, run_id, run_attempt, revision, true, false)?;
            verify_lane_checks_object(object)?;
        }
        ReceiptRole::GgufChecks => {
            verify_identity_fields(object, run_id, run_attempt, revision, false, false)?;
            verify_gguf_checks_object(object)?;
        }
        ReceiptRole::BuildManifest => {
            verify_identity_fields(object, run_id, run_attempt, revision, true, false)?;
            verify_build_manifest_object(object)?;
        }
        ReceiptRole::Other => {
            verify_identity_fields(object, run_id, run_attempt, revision, false, false)?;
            if let Some((_, value)) = unique_field(
                object,
                &["Success", "success", "passed", "Passed"],
                "passed",
            )? && parse_bool_flag(value, true) == Some(false)
            {
                return Err("Archive JSON receipt reported failure.".into());
            }
        }
    }
    consistency.record_object(object, &source, conflicts)?;
    Ok(())
}

fn expected_archive_roles(archive_name: &str) -> &'static [(&'static str, ReceiptRole)] {
    if archive_name.starts_with("broker-checks-") {
        &[("rust-checks.json", ReceiptRole::LaneChecks)]
    } else if archive_name.starts_with("bonsai-tools-windows-arm64-") {
        &[("receipt.json", ReceiptRole::PackageReceipt)]
    } else if archive_name.starts_with("gguf-integration-") {
        &[("checks.json", ReceiptRole::GgufChecks)]
    } else if archive_name.starts_with("release-build-") {
        &[("build-manifest.json", ReceiptRole::BuildManifest)]
    } else if archive_name.starts_with("native-acceptance-bin-") {
        &[
            ("receipt.json", ReceiptRole::PackageReceipt),
            ("workflow-contract.json", ReceiptRole::WorkflowContract),
            (
                "strict-release-analyzers.json",
                ReceiptRole::StrictAnalyzers,
            ),
        ]
    } else {
        &[]
    }
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ReceiptFinding {
    archive: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry: Option<String>,
    status: String,
    message: String,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ArchiveReceiptVerification {
    pub(super) complete: bool,
    pub(super) verified: BTreeMap<String, Vec<String>>,
    pub(super) missing: BTreeMap<String, Vec<String>>,
    pub(super) failures: BTreeMap<String, Vec<String>>,
    pub(super) run_conflicts: Vec<String>,
    findings: Vec<ReceiptFinding>,
}

fn push_archive_failure(
    report: &mut ArchiveReceiptVerification,
    archive_name: &str,
    entry: Option<String>,
    message: String,
) {
    report
        .failures
        .entry(archive_name.to_owned())
        .or_default()
        .push(message.clone());
    report.findings.push(ReceiptFinding {
        archive: archive_name.to_owned(),
        entry,
        status: "failed".into(),
        message,
    });
}

struct SafeZipContents {
    json_objects: Vec<(String, Map<String, Value>)>,
    json_arrays: Vec<(String, Vec<Value>)>,
    hashed_files: BTreeMap<String, (u64, String)>,
    present_files: BTreeSet<String>,
}

fn hash_bounded_zip_entry<R: io::Read>(
    entry: &mut R,
    declared_size: u64,
    entry_name: &str,
    max_bytes: u64,
) -> Result<(u64, String)> {
    if declared_size == 0 || declared_size > max_bytes {
        return Err(format!(
            "Archive member '{entry_name}' size {declared_size} exceeds 1..={max_bytes} byte bound."
        ));
    }
    let mut hasher = Hasher::new().map_err(|error| error.to_string())?;
    let mut buffer = [0_u8; 16 * 1024];
    let mut total = 0_u64;
    loop {
        let count = match entry.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.to_string()),
        };
        let chunk = u64::try_from(count).map_err(|error| error.to_string())?;
        total = total
            .checked_add(chunk)
            .filter(|bytes| *bytes <= max_bytes && *bytes <= declared_size)
            .ok_or_else(|| {
                format!("Archive member '{entry_name}' uncompressed stream exceeded its bound.")
            })?;
        hasher
            .update(&buffer[..count])
            .map_err(|error| error.to_string())?;
    }
    if total != declared_size {
        return Err(format!(
            "Archive member '{entry_name}' uncompressed length differs from ZIP header."
        ));
    }
    let digest = hasher.finish().map_err(|error| error.to_string())?;
    Ok((total, const_hex::encode(digest)))
}

fn read_safe_zip_contents<R: Read + Seek>(
    reader: R,
    archive_name: &str,
    allow_array_basenames: &[&str],
    hash_extensions: &[&str],
    report: &mut ArchiveReceiptVerification,
) -> Option<SafeZipContents> {
    let mut archive = match ZipArchive::new(reader) {
        Ok(archive) => archive,
        Err(error) => {
            push_archive_failure(
                report,
                archive_name,
                None,
                format!("Malformed ZIP archive: {error}"),
            );
            return None;
        }
    };
    if archive.is_empty() || archive.len() > MAX_ARCHIVE_ENTRIES || archive.offset() != 0 {
        push_archive_failure(
            report,
            archive_name,
            None,
            format!(
                "ZIP archive must have 1..={MAX_ARCHIVE_ENTRIES} entries and zero offset (found {}, offset {}).",
                archive.len(),
                archive.offset()
            ),
        );
        return None;
    }
    if archive.has_duplicate_names() {
        push_archive_failure(
            report,
            archive_name,
            None,
            "ZIP archive contains duplicate central directory entry names.".into(),
        );
        return None;
    }

    let mut paths: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let mut contents = SafeZipContents {
        json_objects: Vec::new(),
        json_arrays: Vec::new(),
        hashed_files: BTreeMap::new(),
        present_files: BTreeSet::new(),
    };
    for index in 0..archive.len() {
        let mut entry = match archive.by_index(index) {
            Ok(entry) => entry,
            Err(error) => {
                push_archive_failure(
                    report,
                    archive_name,
                    None,
                    format!("Failed to read ZIP entry #{index}: {error}"),
                );
                return None;
            }
        };
        let raw = match entry.name() {
            Ok(name) => name.into_owned(),
            Err(error) => {
                push_archive_failure(
                    report,
                    archive_name,
                    None,
                    format!("ZIP entry #{index} name is not valid UTF-8: {error}"),
                );
                return None;
            }
        };
        let name = raw.strip_suffix('/').unwrap_or(&raw);
        let directory = entry.is_dir();
        let entry_size = entry.size();
        if !validate_repo_relative_path(name)
            || entry.is_symlink()
            || entry.encrypted()
            || !matches!(
                entry.compression(),
                CompressionMethod::Stored | CompressionMethod::Deflated
            )
            || entry.unix_mode().is_some_and(|mode| {
                let kind = mode & 0o170_000;
                kind != 0 && kind != if directory { 0o040_000 } else { 0o100_000 }
            })
        {
            push_archive_failure(
                report,
                archive_name,
                Some(name.to_owned()),
                format!("Unsafe, redirected, encrypted or unsupported ZIP entry '{name}'."),
            );
            return None;
        }
        let terminated = format!("{name}/");
        if paths
            .insert(terminated.to_ascii_lowercase(), (terminated, directory))
            .is_some()
        {
            push_archive_failure(
                report,
                archive_name,
                Some(name.to_owned()),
                format!("Duplicate or case-aliased ZIP entry '{name}'."),
            );
            return None;
        }
        if directory {
            if entry_size != 0 {
                push_archive_failure(
                    report,
                    archive_name,
                    Some(name.to_owned()),
                    format!("Directory ZIP entry '{name}' has nonzero size."),
                );
                return None;
            }
            continue;
        }
        contents.present_files.insert(name.to_owned());
        let lower = name.to_ascii_lowercase();
        let basename = lower.rsplit('/').next().unwrap_or(&lower);
        if lower.ends_with(".json") {
            let bytes = match read_bounded_zip_entry(&mut entry, entry_size, name) {
                Ok(bytes) => bytes,
                Err(error) => {
                    push_archive_failure(report, archive_name, Some(name.to_owned()), error);
                    return None;
                }
            };
            match parse_unique_json_value(&bytes) {
                Ok(Value::Object(object)) => contents.json_objects.push((name.to_owned(), object)),
                Ok(Value::Array(items)) if allow_array_basenames.contains(&basename) => {
                    contents.json_arrays.push((name.to_owned(), items));
                }
                Ok(_) => {
                    push_archive_failure(
                        report,
                        archive_name,
                        Some(name.to_owned()),
                        "JSON receipt root must be a JSON object.".into(),
                    );
                    return None;
                }
                Err(error) => {
                    push_archive_failure(report, archive_name, Some(name.to_owned()), error);
                    return None;
                }
            }
        } else if hash_extensions.iter().any(|ext| lower.ends_with(ext)) {
            match hash_bounded_zip_entry(&mut entry, entry_size, name, MAX_INNER_BUNDLE_BYTES) {
                Ok(digest) => {
                    contents.hashed_files.insert(name.to_owned(), digest);
                }
                Err(error) => {
                    push_archive_failure(report, archive_name, Some(name.to_owned()), error);
                    return None;
                }
            }
        }
    }

    for ((left_key, (left, left_dir)), (right_key, (right, _))) in
        paths.iter().zip(paths.iter().skip(1))
    {
        if !*left_dir && right_key.starts_with(left_key) {
            push_archive_failure(
                report,
                archive_name,
                None,
                format!("ZIP archive has file/directory collision between '{left}' and '{right}'."),
            );
            return None;
        }
        let parent_len = left_key
            .bytes()
            .zip(right_key.bytes())
            .take_while(|(left_byte, right_byte)| left_byte == right_byte)
            .enumerate()
            .filter_map(|(index, (byte, _))| (byte == b'/').then_some(index + 1))
            .last()
            .unwrap_or(0);
        if left[..parent_len] != right[..parent_len] {
            push_archive_failure(
                report,
                archive_name,
                None,
                "ZIP archive contains aliased directory casing.".into(),
            );
            return None;
        }
    }

    Some(contents)
}

pub(super) fn inspect_archive_receipts<R: Read + Seek>(
    reader: R,
    archive_name: &str,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
    consistency: &mut RunConsistency,
    report: &mut ArchiveReceiptVerification,
) {
    let Some(contents) = read_safe_zip_contents(reader, archive_name, &[], &[], report) else {
        return;
    };
    let json_entries = contents.json_objects;

    let mut roles_seen: BTreeMap<ReceiptRole, String> = BTreeMap::new();
    for (entry_path, object) in &json_entries {
        let role = classify_receipt_role(entry_path, object);
        if role != ReceiptRole::Other
            && let Some(previous) = roles_seen.insert(role, entry_path.clone())
        {
            push_archive_failure(
                report,
                archive_name,
                Some(entry_path.clone()),
                format!("Duplicate receipt role in archive: '{previous}' and '{entry_path}'."),
            );
            continue;
        }
        let mut conflicts = Vec::new();
        match verify_archive_receipt_entry(
            archive_name,
            entry_path,
            role,
            object,
            run_id,
            run_attempt,
            revision,
            consistency,
            &mut conflicts,
        ) {
            Ok(()) if conflicts.is_empty() => {
                report
                    .verified
                    .entry(archive_name.to_owned())
                    .or_default()
                    .push(entry_path.clone());
                report.findings.push(ReceiptFinding {
                    archive: archive_name.to_owned(),
                    entry: Some(entry_path.clone()),
                    status: "verified".into(),
                    message: "Authenticated receipt identity and result.".into(),
                });
            }
            Ok(()) => {
                for conflict in conflicts {
                    report.run_conflicts.push(conflict.clone());
                    report.findings.push(ReceiptFinding {
                        archive: archive_name.to_owned(),
                        entry: Some(entry_path.clone()),
                        status: "conflict".into(),
                        message: conflict,
                    });
                }
            }
            Err(error) => {
                push_archive_failure(report, archive_name, Some(entry_path.clone()), error);
                for conflict in conflicts {
                    report.run_conflicts.push(conflict);
                }
            }
        }
    }

    for &(expected_name, expected_role) in expected_archive_roles(archive_name) {
        if !roles_seen.contains_key(&expected_role) {
            report
                .missing
                .entry(archive_name.to_owned())
                .or_default()
                .push(expected_name.to_owned());
            report.findings.push(ReceiptFinding {
                archive: archive_name.to_owned(),
                entry: Some(expected_name.to_owned()),
                status: "missing".into(),
                message: format!("Missing expected receipt '{expected_name}'."),
            });
        }
    }
}

pub(super) fn verify_foundation_archives(
    directory: &Path,
    run: &Run,
    revision: &str,
    archive_verification: &ArchiveVerification,
) -> ArchiveReceiptVerification {
    let mut report = ArchiveReceiptVerification::default();
    if let Some(error) = &archive_verification.directory_error {
        report.findings.push(ReceiptFinding {
            archive: String::new(),
            entry: None,
            status: "failed".into(),
            message: error.clone(),
        });
        return report;
    }
    let mut consistency = RunConsistency::default();
    for (name, id) in &archive_verification.verified {
        let path = directory.join(format!("{id}.zip"));
        match open_plain_file(&path, u64::MAX) {
            Ok(file) => inspect_archive_receipts(
                file,
                name,
                run.id,
                run.run_attempt,
                revision,
                &mut consistency,
                &mut report,
            ),
            Err(error) => {
                let message = error.to_string();
                report
                    .failures
                    .entry(name.clone())
                    .or_default()
                    .push(message.clone());
                report.findings.push(ReceiptFinding {
                    archive: name.clone(),
                    entry: None,
                    status: "failed".into(),
                    message,
                });
            }
        }
    }
    report.complete = archive_verification.complete
        && report.missing.is_empty()
        && report.failures.is_empty()
        && report.run_conflicts.is_empty();
    report
}

const PRISM_REPOSITORY_URL: &str = "https://github.com/symbiogenesis/prism-inference";

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrismArchiveKind<'a> {
    Bundle { target: &'a str },
    Checks { target: &'a str, lane: &'a str },
    SourcePackage { target: &'a str },
    Mutations,
    RuntimeRegression,
    CodecNative,
}

fn classify_prism_archive<'a>(
    archive_name: &'a str,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
) -> Option<PrismArchiveKind<'a>> {
    if let Some(rest) = archive_name.strip_prefix("prism-checks-") {
        for target in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-msvc"] {
            if let Some(after_target) = rest.strip_prefix(target).and_then(|s| s.strip_prefix('-'))
            {
                for lane in [
                    "correctness-0",
                    "correctness-1",
                    "correctness-2",
                    "correctness-3",
                    "checks",
                    "scalar",
                    "parallel-rows",
                    "build",
                ] {
                    if let Some(suffix) = after_target
                        .strip_prefix(lane)
                        .and_then(|s| s.strip_prefix('-'))
                        && suffix == run_id.to_string()
                    {
                        return Some(PrismArchiveKind::Checks { target, lane });
                    }
                }
            }
        }
        return None;
    }
    if archive_name.starts_with("prism-inference-") {
        for target in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-msvc"] {
            if archive_name
                .strip_suffix(target)
                .is_some_and(|prefix| prefix.ends_with('-'))
            {
                return Some(PrismArchiveKind::Bundle { target });
            }
        }
        return None;
    }
    if let Some(rest) = archive_name.strip_prefix("source-package-") {
        for target in [
            "aarch64-pc-windows-msvc",
            "x86_64-pc-windows-msvc",
            "aarch64-unknown-linux-gnu",
        ] {
            if rest == format!("{target}-{run_id}-{run_attempt}") {
                return Some(PrismArchiveKind::SourcePackage { target });
            }
        }
        return None;
    }
    if archive_name == format!("prism-mutations-aarch64-pc-windows-msvc-{run_id}") {
        return Some(PrismArchiveKind::Mutations);
    }
    if archive_name == format!("prism-runtime-regression-{revision}-{run_id}") {
        return Some(PrismArchiveKind::RuntimeRegression);
    }
    if archive_name == format!("prism-native-codec-{revision}-{run_id}") {
        return Some(PrismArchiveKind::CodecNative);
    }
    None
}

fn find_unique_basename<'a, T>(
    items: &'a [(String, T)],
    expected_basename: &str,
) -> Result<&'a (String, T)> {
    let mut matches = items.iter().filter(|(path, _)| {
        path.rsplit('/')
            .next()
            .is_some_and(|base| base.eq_ignore_ascii_case(expected_basename))
    });
    match (matches.next(), matches.next()) {
        (Some(item), None) => Ok(item),
        (Some(_), Some(_)) => Err(format!(
            "Duplicate archive entries matching '{expected_basename}'."
        )),
        (None, _) => Err(format!("Missing expected entry '{expected_basename}'.")),
    }
}

fn find_unique_hashed_basename<'a>(
    hashed_files: &'a BTreeMap<String, (u64, String)>,
    expected_basename: &str,
) -> Result<&'a (u64, String)> {
    let mut matches = hashed_files.iter().filter(|(path, _)| {
        path.rsplit('/')
            .next()
            .is_some_and(|base| base.eq_ignore_ascii_case(expected_basename))
    });
    match (matches.next(), matches.next()) {
        (Some((_, digest)), None) => Ok(digest),
        (Some(_), Some(_)) => Err(format!(
            "Duplicate archive entries matching '{expected_basename}'."
        )),
        (None, _) => Err(format!(
            "Missing expected archive file '{expected_basename}'."
        )),
    }
}

fn verify_prism_bundle_receipt(
    archive_name: &str,
    target: &str,
    object: &Map<String, Value>,
    hashed_files: &BTreeMap<String, (u64, String)>,
    pin: Option<&PrismRuntimePin>,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
) -> Result<()> {
    if object.get("SchemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid Prism bundle receipt SchemaVersion.".into());
    }
    if object.get("Repository").and_then(Value::as_str) != Some(PRISM_REPOSITORY_URL) {
        return Err(
            "Prism bundle receipt Repository differs from symbiogenesis/prism-inference.".into(),
        );
    }
    let source_rev = object
        .get("SourceRevision")
        .and_then(Value::as_str)
        .filter(|sha| is_lower_hex(sha, 40))
        .ok_or("Prism bundle receipt missing valid SourceRevision.")?;
    if source_rev != revision {
        return Err(format!(
            "Stale or mismatched Prism SourceRevision '{source_rev}' (expected '{revision}')."
        ));
    }
    let actual_run_id = parse_positive_u64(
        object
            .get("RunId")
            .ok_or("Prism bundle receipt missing RunId.")?,
        "RunId",
    )?;
    if actual_run_id != run_id {
        return Err(format!(
            "Stale or mismatched Prism RunId {actual_run_id} (expected {run_id})."
        ));
    }
    let actual_attempt = parse_positive_u64(
        object
            .get("RunAttempt")
            .ok_or("Prism bundle receipt missing RunAttempt.")?,
        "RunAttempt",
    )?;
    if actual_attempt != run_attempt {
        return Err(format!(
            "Stale or mismatched Prism RunAttempt {actual_attempt} (expected {run_attempt})."
        ));
    }
    if object.get("Target").and_then(Value::as_str) != Some(target) {
        return Err("Prism bundle receipt target differs from archive target.".into());
    }
    let version = object
        .get("Version")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or("Prism bundle receipt missing Version.")?;
    if let Some(pin) = pin {
        if version != pin.version {
            return Err(format!(
                "Prism bundle receipt version '{version}' differs from pinned '{}'.",
                pin.version
            ));
        }
        if source_rev != pin.commit {
            return Err("Prism bundle receipt SourceRevision differs from pinned commit.".into());
        }
    }
    let toolchain = parse_non_empty_ascii(
        object
            .get("Toolchain")
            .ok_or("Prism bundle receipt missing Toolchain.")?,
        "Toolchain",
    )?;
    if !toolchain.ends_with(target) {
        return Err("Prism bundle receipt Toolchain target mismatch.".into());
    }

    let files = object
        .get("Files")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("Prism bundle receipt missing non-empty Files manifest.")?;
    let mut actual_files = BTreeMap::new();
    for entry in files {
        let entry_obj = entry
            .as_object()
            .ok_or("Prism bundle receipt Files entry must be an object.")?;
        let name = entry_obj
            .get("Name")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .ok_or("Prism bundle receipt file entry missing Name.")?;
        let bytes = entry_obj
            .get("Bytes")
            .and_then(Value::as_u64)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| {
                format!("Prism bundle receipt file '{name}' requires positive Bytes.")
            })?;
        let sha = entry_obj
            .get("Sha256")
            .and_then(Value::as_str)
            .filter(|sha| is_lower_hex(sha, 64))
            .ok_or_else(|| format!("Prism bundle receipt file '{name}' invalid Sha256."))?;
        if actual_files
            .insert(name.to_owned(), (bytes, sha.to_owned()))
            .is_some()
        {
            return Err(format!("Duplicate Prism bundle file '{name}' in manifest."));
        }
    }

    let archive = object
        .get("Archive")
        .and_then(Value::as_object)
        .ok_or("Prism bundle receipt missing Archive descriptor.")?;
    let inner_name = archive
        .get("Name")
        .and_then(Value::as_str)
        .ok_or("Prism bundle receipt Archive missing Name.")?;
    if inner_name != format!("{archive_name}.zip") {
        return Err(format!(
            "Prism bundle receipt Archive.Name '{inner_name}' does not match '{archive_name}.zip'."
        ));
    }
    let inner_bytes = archive
        .get("Bytes")
        .and_then(Value::as_u64)
        .filter(|bytes| *bytes > 0)
        .ok_or("Prism bundle receipt Archive requires positive Bytes.")?;
    let inner_sha = archive
        .get("Sha256")
        .and_then(Value::as_str)
        .filter(|sha| is_lower_hex(sha, 64))
        .ok_or("Prism bundle receipt Archive missing valid Sha256.")?;

    let (actual_inner_bytes, actual_inner_sha) =
        find_unique_hashed_basename(hashed_files, inner_name)?;
    if *actual_inner_bytes != inner_bytes || actual_inner_sha != inner_sha {
        return Err(format!(
            "Inner Prism bundle '{inner_name}' bytes/SHA-256 differ from receipt manifest."
        ));
    }

    if let Some(pin) = pin
        && target == "aarch64-pc-windows-msvc"
    {
        if inner_name != pin.asset.filename
            || inner_bytes != pin.asset.bytes
            || inner_sha != pin.asset.sha256
        {
            return Err(
                "Prism ARM64 bundle differs from committed config/prism-inference.lock.json."
                    .into(),
            );
        }
        if !pin.files.is_empty() {
            let expected_files: BTreeMap<String, (u64, String)> = pin
                .files
                .iter()
                .map(|item| (item.name.clone(), (item.bytes, item.sha256.clone())))
                .collect();
            if actual_files != expected_files {
                return Err(
                    "Prism ARM64 bundle file manifest differs from committed config/prism-inference.lock.json."
                        .into(),
                );
            }
        }
    }
    Ok(())
}

fn verify_prism_command_results(
    object: &Map<String, Value>,
    target: &str,
    lane: &str,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
) -> Result<()> {
    if object.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid Prism command-results.json schema_version.".into());
    }
    let commands = object
        .get("commands")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("Prism command-results.json missing non-empty commands array.")?;
    for entry in commands {
        let cmd = entry
            .as_object()
            .ok_or("Prism command-results.json entry must be an object.")?;
        let source_rev = cmd
            .get("source_revision")
            .and_then(Value::as_str)
            .filter(|sha| is_lower_hex(sha, 40))
            .ok_or("Prism command entry missing valid source_revision.")?;
        if source_rev != revision {
            return Err(format!(
                "Stale or mismatched Prism command source_revision '{source_rev}' (expected '{revision}')."
            ));
        }
        let actual_run_id = parse_positive_u64(
            cmd.get("run_id")
                .ok_or("Prism command entry missing run_id.")?,
            "run_id",
        )?;
        if actual_run_id != run_id {
            return Err(format!(
                "Stale or mismatched Prism command run_id {actual_run_id} (expected {run_id})."
            ));
        }
        let actual_attempt = parse_positive_u64(
            cmd.get("run_attempt")
                .ok_or("Prism command entry missing run_attempt.")?,
            "run_attempt",
        )?;
        if actual_attempt != run_attempt {
            return Err(format!(
                "Stale or mismatched Prism command run_attempt {actual_attempt} (expected {run_attempt})."
            ));
        }
        if let Some(cmd_target) = cmd.get("target").and_then(Value::as_str)
            && cmd_target != target
        {
            return Err(format!(
                "Prism command target '{cmd_target}' differs from expected '{target}'."
            ));
        }
        if let Some(cmd_lane) = cmd.get("lane").and_then(Value::as_str)
            && cmd_lane != lane
        {
            return Err(format!(
                "Prism command lane '{cmd_lane}' differs from expected '{lane}'."
            ));
        }
        if cmd.get("exit_code").and_then(Value::as_u64) != Some(0) {
            return Err("Prism CI command recorded nonzero exit_code.".into());
        }
        if let Some(failure) = cmd.get("failure")
            && !failure.is_null()
        {
            return Err("Prism CI command recorded a failure.".into());
        }
    }
    Ok(())
}

fn verify_prism_correctness_shard(
    object: &Map<String, Value>,
    target: &str,
    lane: &str,
) -> Result<()> {
    let expected_index = lane
        .strip_prefix("correctness-")
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or("Invalid Prism correctness lane name.")?;
    if object.get("index").and_then(Value::as_u64) != Some(expected_index) {
        return Err("Prism correctness-shard.json index differs from lane.".into());
    }
    if object.get("count").and_then(Value::as_u64) != Some(4) {
        return Err("Prism correctness-shard.json count must be 4.".into());
    }
    if object.get("target").and_then(Value::as_str) != Some(target) {
        return Err("Prism correctness-shard.json target mismatch.".into());
    }
    if !object.get("commands").is_some_and(Value::is_array) {
        return Err("Prism correctness-shard.json missing commands array.".into());
    }
    if !object.get("coverage").is_some_and(Value::is_object) {
        return Err("Prism correctness-shard.json missing coverage object.".into());
    }
    Ok(())
}

fn verify_prism_source_package_receipt(
    object: &Map<String, Value>,
    hashed_files: &BTreeMap<String, (u64, String)>,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
) -> Result<()> {
    if object.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid Prism source-package receipt schema_version.".into());
    }
    let source_rev = object
        .get("source_revision")
        .and_then(Value::as_str)
        .filter(|sha| is_lower_hex(sha, 40))
        .ok_or("Prism source-package receipt missing source_revision.")?;
    if source_rev != revision {
        return Err(format!(
            "Stale or mismatched Prism source-package source_revision '{source_rev}'."
        ));
    }
    let actual_run_id = parse_positive_u64(
        object
            .get("run_id")
            .ok_or("Prism source-package receipt missing run_id.")?,
        "run_id",
    )?;
    if actual_run_id != run_id {
        return Err("Stale or mismatched Prism source-package run_id.".into());
    }
    let actual_attempt = parse_positive_u64(
        object
            .get("run_attempt")
            .ok_or("Prism source-package receipt missing run_attempt.")?,
        "run_attempt",
    )?;
    if actual_attempt != run_attempt {
        return Err("Stale or mismatched Prism source-package run_attempt.".into());
    }
    if object.get("models_loaded").and_then(Value::as_bool) != Some(false) {
        return Err("Prism source-package receipt models_loaded must be false.".into());
    }
    let packages = object
        .get("packages")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("Prism source-package receipt missing non-empty packages list.")?;
    let mut seen = BTreeSet::new();
    for pkg in packages {
        let pkg_obj = pkg
            .as_object()
            .ok_or("Prism source-package entry must be an object.")?;
        let name = pkg_obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Prism source-package entry missing name.")?;
        if !seen.insert(name.to_owned()) {
            return Err(format!(
                "Duplicate package '{name}' in source-package receipt."
            ));
        }
        let version = pkg_obj
            .get("version")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Prism source-package entry missing version.")?;
        let bytes = pkg_obj
            .get("bytes")
            .and_then(Value::as_u64)
            .filter(|b| *b > 0)
            .ok_or("Prism source-package entry requires positive bytes.")?;
        let sha256 = pkg_obj
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_lower_hex(s, 64))
            .ok_or("Prism source-package entry invalid sha256.")?;
        let crate_name = format!("{name}-{version}.crate");
        let (actual_bytes, actual_sha) = find_unique_hashed_basename(hashed_files, &crate_name)?;
        if *actual_bytes != bytes || actual_sha != sha256 {
            return Err(format!(
                "Packaged crate '{crate_name}' bytes/SHA-256 differ from source-package receipt."
            ));
        }
    }
    Ok(())
}

fn verify_prism_mutations_receipt(
    object: &Map<String, Value>,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
) -> Result<()> {
    verify_identity_fields(object, run_id, run_attempt, revision, false, false)?;
    if object.get("SchemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid Prism mutation-results.json SchemaVersion.".into());
    }
    if object.get("Success").and_then(Value::as_bool) != Some(true) {
        return Err("Prism mutation-results.json did not succeed.".into());
    }
    if let Some(error) = object.get("Error")
        && !error.is_null()
    {
        return Err("Prism mutation-results.json recorded an error.".into());
    }
    let mutants = object
        .get("Mutants")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("Prism mutation-results.json missing non-empty Mutants array.")?;
    let mut seen = BTreeSet::new();
    for mutant in mutants {
        let m = mutant
            .as_object()
            .ok_or("Prism mutant entry must be an object.")?;
        let name = m
            .get("Name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Prism mutant entry missing Name.")?;
        if !seen.insert(name.to_owned()) {
            return Err(format!(
                "Duplicate mutant '{name}' in mutation-results.json."
            ));
        }
        if m.get("Compiled").and_then(Value::as_bool) != Some(true)
            || m.get("Killed").and_then(Value::as_bool) != Some(true)
        {
            return Err(format!(
                "Prism mutant '{name}' was not compiled and killed."
            ));
        }
    }
    Ok(())
}

fn verify_prism_regression_receipt(
    object: &Map<String, Value>,
    run_id: u64,
    revision: &str,
) -> Result<()> {
    if object.get("SchemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid Prism regression.json SchemaVersion.".into());
    }
    if object.get("Status").and_then(Value::as_str) != Some("pass") {
        return Err("Prism regression.json Status is not pass.".into());
    }
    let proj_rev = object
        .get("ProjectRevision")
        .and_then(Value::as_str)
        .filter(|sha| is_lower_hex(sha, 40))
        .ok_or("Prism regression.json missing valid ProjectRevision.")?;
    if proj_rev != revision {
        return Err(format!(
            "Stale or mismatched Prism regression ProjectRevision '{proj_rev}'."
        ));
    }
    let actual_run_id = parse_positive_u64(
        object
            .get("RunId")
            .ok_or("Prism regression.json missing RunId.")?,
        "RunId",
    )?;
    if actual_run_id != run_id {
        return Err("Stale or mismatched Prism regression RunId.".into());
    }
    if let Some(failures) = object.get("CaseFailures")
        && !failures.as_array().is_some_and(Vec::is_empty)
    {
        return Err("Prism regression.json recorded CaseFailures.".into());
    }
    let cases = object
        .get("Cases")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("Prism regression.json missing non-empty Cases array.")?;
    let mut seen = BTreeSet::new();
    for case in cases {
        let obj = case
            .as_object()
            .ok_or("Prism regression case must be an object.")?;
        let id = obj
            .get("Id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Prism regression case missing Id.")?;
        if !seen.insert(id.to_owned()) {
            return Err(format!("Duplicate Prism regression case '{id}'."));
        }
        if obj.get("Status").and_then(Value::as_str) != Some("pass") {
            return Err(format!("Prism regression case '{id}' did not pass."));
        }
    }
    if let Some(expected_ids) = object.get("ExpectedIds") {
        let expected_arr = expected_ids
            .as_array()
            .ok_or("Prism regression.json ExpectedIds must be an array.")?;
        let expected_set: BTreeSet<String> = expected_arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "ExpectedIds entries must be strings.".to_owned())
            })
            .collect::<Result<_>>()?;
        if expected_set != seen {
            return Err("Prism regression.json Cases do not match ExpectedIds.".into());
        }
    }
    Ok(())
}

fn verify_prism_codec_receipts(
    runtime_obj: &Map<String, Value>,
    supervision_obj: &Map<String, Value>,
    result_obj: &Map<String, Value>,
) -> Result<()> {
    if runtime_obj.get("SchemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err("Invalid Prism runtime-receipt.json SchemaVersion.".into());
    }
    let commit = runtime_obj
        .get("Commit")
        .and_then(Value::as_str)
        .filter(|sha| is_lower_hex(sha, 40))
        .ok_or("Prism runtime-receipt.json missing valid Commit.")?;
    if !runtime_obj
        .get("ArchiveSha256")
        .and_then(Value::as_str)
        .is_some_and(|sha| is_lower_hex(sha, 64))
    {
        return Err("Prism runtime-receipt.json missing valid ArchiveSha256.".into());
    }
    let files = runtime_obj
        .get("Files")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or("Prism runtime-receipt.json missing non-empty Files array.")?;
    let mut seen = BTreeSet::new();
    for file in files {
        let obj = file
            .as_object()
            .ok_or("Prism runtime-receipt.json Files entry must be an object.")?;
        let name = obj
            .get("Name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Prism runtime-receipt.json file missing Name.")?;
        if !seen.insert(name.to_owned()) {
            return Err(format!("Duplicate runtime-receipt.json file '{name}'."));
        }
        if obj
            .get("Bytes")
            .and_then(Value::as_u64)
            .is_none_or(|b| b == 0)
            || !obj
                .get("Sha256")
                .and_then(Value::as_str)
                .is_some_and(|s| is_lower_hex(s, 64))
        {
            return Err(format!(
                "Invalid Bytes or Sha256 for runtime-receipt.json file '{name}'."
            ));
        }
    }
    if supervision_obj.get("Status").and_then(Value::as_str) != Some("owned-native-codec-complete")
        || supervision_obj.get("ModelLoaded").and_then(Value::as_bool) != Some(false)
    {
        return Err("Prism codec supervision.json did not pass model-free contract.".into());
    }
    if result_obj.get("Status").and_then(Value::as_str) != Some("native-fp32-bit-parity-passed")
        || result_obj.get("ModelLoaded").and_then(Value::as_bool) != Some(false)
    {
        return Err("Prism codec result.json did not pass FP32 bit-parity contract.".into());
    }
    if result_obj
        .get("NativeRuntimeCommit")
        .and_then(Value::as_str)
        != Some(commit)
    {
        return Err(
            "Prism codec result.json NativeRuntimeCommit differs from runtime-receipt.json.".into(),
        );
    }
    Ok(())
}

fn record_prism_check_outcome(
    report: &mut ArchiveReceiptVerification,
    archive_name: &str,
    entry_path: &str,
    outcome: Result<()>,
) {
    match outcome {
        Ok(()) => {
            report
                .verified
                .entry(archive_name.to_owned())
                .or_default()
                .push(entry_path.to_owned());
            report.findings.push(ReceiptFinding {
                archive: archive_name.to_owned(),
                entry: Some(entry_path.to_owned()),
                status: "verified".into(),
                message: "Authenticated Prism archive receipt and manifest binding.".into(),
            });
        }
        Err(error) => {
            push_archive_failure(report, archive_name, Some(entry_path.to_owned()), error);
        }
    }
}

pub(super) fn inspect_prism_archive_receipts<R: Read + Seek>(
    reader: R,
    archive_name: &str,
    run_id: u64,
    run_attempt: u64,
    revision: &str,
    pin: Option<&PrismRuntimePin>,
    target_consistency: &mut BTreeMap<String, RunConsistency>,
    report: &mut ArchiveReceiptVerification,
) {
    let Some(kind) = classify_prism_archive(archive_name, run_id, run_attempt, revision) else {
        push_archive_failure(
            report,
            archive_name,
            None,
            format!("Unexpected or stale Prism archive name '{archive_name}'."),
        );
        return;
    };
    let Some(contents) = read_safe_zip_contents(
        reader,
        archive_name,
        &["commands.json"],
        &[".zip", ".crate"],
        report,
    ) else {
        return;
    };

    let check_missing = |report: &mut ArchiveReceiptVerification, name: &str| {
        report
            .missing
            .entry(archive_name.to_owned())
            .or_default()
            .push(name.to_owned());
        report.findings.push(ReceiptFinding {
            archive: archive_name.to_owned(),
            entry: Some(name.to_owned()),
            status: "missing".into(),
            message: format!("Missing expected Prism receipt '{name}'."),
        });
    };

    match kind {
        PrismArchiveKind::Bundle { target } => {
            let expected = format!("{archive_name}.receipt.json");
            match find_unique_basename(&contents.json_objects, &expected) {
                Ok((entry_path, object)) => {
                    let outcome = verify_prism_bundle_receipt(
                        archive_name,
                        target,
                        object,
                        &contents.hashed_files,
                        pin,
                        run_id,
                        run_attempt,
                        revision,
                    );
                    record_prism_check_outcome(report, archive_name, entry_path, outcome);
                }
                Err(error) if error.starts_with("Missing") => check_missing(report, &expected),
                Err(error) => push_archive_failure(report, archive_name, Some(expected), error),
            }
        }
        PrismArchiveKind::Checks { target, lane } => {
            match find_unique_basename(&contents.json_objects, "command-results.json") {
                Ok((entry_path, object)) => {
                    let mut outcome = verify_prism_command_results(
                        object,
                        target,
                        lane,
                        run_id,
                        run_attempt,
                        revision,
                    );
                    if outcome.is_ok()
                        && let Some(commands) = object.get("commands").and_then(Value::as_array)
                    {
                        let consistency = target_consistency.entry(target.to_owned()).or_default();
                        for cmd in commands {
                            if let Some(cmd_obj) = cmd.as_object() {
                                let source = format!("{archive_name}:{entry_path}");
                                if let Err(error) = consistency.record_object(
                                    cmd_obj,
                                    &source,
                                    &mut report.run_conflicts,
                                ) {
                                    outcome = Err(error);
                                    break;
                                }
                            }
                        }
                    }
                    record_prism_check_outcome(report, archive_name, entry_path, outcome);
                }
                Err(error) if error.starts_with("Missing") => {
                    check_missing(report, "command-results.json");
                }
                Err(error) => {
                    push_archive_failure(
                        report,
                        archive_name,
                        Some("command-results.json".into()),
                        error,
                    );
                }
            }
            if lane.starts_with("correctness-") {
                match find_unique_basename(&contents.json_objects, "correctness-shard.json") {
                    Ok((entry_path, object)) => {
                        let outcome = verify_prism_correctness_shard(object, target, lane);
                        record_prism_check_outcome(report, archive_name, entry_path, outcome);
                    }
                    Err(error) if error.starts_with("Missing") => {
                        check_missing(report, "correctness-shard.json");
                    }
                    Err(error) => push_archive_failure(
                        report,
                        archive_name,
                        Some("correctness-shard.json".into()),
                        error,
                    ),
                }
            }
        }
        PrismArchiveKind::SourcePackage { .. } => {
            match find_unique_basename(&contents.json_objects, "receipt.json") {
                Ok((entry_path, object)) => {
                    let outcome = verify_prism_source_package_receipt(
                        object,
                        &contents.hashed_files,
                        run_id,
                        run_attempt,
                        revision,
                    );
                    record_prism_check_outcome(report, archive_name, entry_path, outcome);
                }
                Err(error) if error.starts_with("Missing") => check_missing(report, "receipt.json"),
                Err(error) => {
                    push_archive_failure(report, archive_name, Some("receipt.json".into()), error);
                }
            }
            match find_unique_basename(&contents.json_arrays, "commands.json") {
                Ok((entry_path, items)) => {
                    let outcome = if items.is_empty() || items.iter().any(|item| !item.is_object())
                    {
                        Err("Prism source-package commands.json must be a non-empty array of commands.".into())
                    } else {
                        Ok(())
                    };
                    record_prism_check_outcome(report, archive_name, entry_path, outcome);
                }
                Err(error) if error.starts_with("Missing") => {
                    check_missing(report, "commands.json")
                }
                Err(error) => {
                    push_archive_failure(report, archive_name, Some("commands.json".into()), error);
                }
            }
            let has_lock = contents.present_files.iter().any(|path| {
                path.rsplit('/')
                    .next()
                    .is_some_and(|base| base.eq_ignore_ascii_case("Cargo.lock"))
            });
            if !has_lock {
                check_missing(report, "Cargo.lock");
            }
        }
        PrismArchiveKind::Mutations => {
            match find_unique_basename(&contents.json_objects, "mutation-results.json") {
                Ok((entry_path, object)) => {
                    let outcome =
                        verify_prism_mutations_receipt(object, run_id, run_attempt, revision);
                    record_prism_check_outcome(report, archive_name, entry_path, outcome);
                }
                Err(error) if error.starts_with("Missing") => {
                    check_missing(report, "mutation-results.json");
                }
                Err(error) => push_archive_failure(
                    report,
                    archive_name,
                    Some("mutation-results.json".into()),
                    error,
                ),
            }
        }
        PrismArchiveKind::RuntimeRegression => {
            match find_unique_basename(&contents.json_objects, "regression.json") {
                Ok((entry_path, object)) => {
                    let outcome = verify_prism_regression_receipt(object, run_id, revision);
                    record_prism_check_outcome(report, archive_name, entry_path, outcome);
                }
                Err(error) if error.starts_with("Missing") => {
                    check_missing(report, "regression.json");
                }
                Err(error) => {
                    push_archive_failure(
                        report,
                        archive_name,
                        Some("regression.json".into()),
                        error,
                    );
                }
            }
        }
        PrismArchiveKind::CodecNative => {
            let runtime = find_unique_basename(&contents.json_objects, "runtime-receipt.json");
            let supervision = find_unique_basename(&contents.json_objects, "supervision.json");
            let result = find_unique_basename(&contents.json_objects, "result.json");
            match (runtime, supervision, result) {
                (Ok((rt_path, rt)), Ok((sup_path, sup)), Ok((res_path, res))) => {
                    let outcome = verify_prism_codec_receipts(rt, sup, res);
                    if outcome.is_ok() {
                        for path in [rt_path, sup_path, res_path] {
                            record_prism_check_outcome(report, archive_name, path, Ok(()));
                        }
                    } else if let Err(error) = outcome {
                        push_archive_failure(report, archive_name, Some(res_path.clone()), error);
                    }
                }
                (rt, sup, res) => {
                    for (name, lookup) in [
                        ("runtime-receipt.json", rt),
                        ("supervision.json", sup),
                        ("result.json", res),
                    ] {
                        if let Err(error) = lookup {
                            if error.starts_with("Missing") {
                                check_missing(report, name);
                            } else {
                                push_archive_failure(
                                    report,
                                    archive_name,
                                    Some(name.into()),
                                    error,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn verify_prism_archives(
    directory: &Path,
    run: &Run,
    revision: &str,
    pin: Option<&PrismRuntimePin>,
    archive_verification: &ArchiveVerification,
) -> ArchiveReceiptVerification {
    let mut report = ArchiveReceiptVerification::default();
    if let Some(error) = &archive_verification.directory_error {
        report.findings.push(ReceiptFinding {
            archive: String::new(),
            entry: None,
            status: "failed".into(),
            message: error.clone(),
        });
        return report;
    }
    let mut target_consistency: BTreeMap<String, RunConsistency> = BTreeMap::new();
    for (name, id) in &archive_verification.verified {
        let path = directory.join(format!("{id}.zip"));
        match open_plain_file(&path, u64::MAX) {
            Ok(file) => inspect_prism_archive_receipts(
                file,
                name,
                run.id,
                run.run_attempt,
                revision,
                pin,
                &mut target_consistency,
                &mut report,
            ),
            Err(error) => {
                let message = error.to_string();
                report
                    .failures
                    .entry(name.clone())
                    .or_default()
                    .push(message.clone());
                report.findings.push(ReceiptFinding {
                    archive: name.clone(),
                    entry: None,
                    status: "failed".into(),
                    message,
                });
            }
        }
    }
    report.complete = archive_verification.complete
        && report.missing.is_empty()
        && report.failures.is_empty()
        && report.run_conflicts.is_empty();
    report
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum ReviewDomain {
    R1,
    Device,
    Desktop,
    Quality,
}

impl ReviewDomain {
    fn as_str(self) -> &'static str {
        match self {
            Self::R1 => "r1",
            Self::Device => "device",
            Self::Desktop => "desktop",
            Self::Quality => "quality",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "r1" | "release" | "distribution" => Some(Self::R1),
            "device" | "native-acceptance" | "hardware" => Some(Self::Device),
            "desktop" | "ui" | "chat-ui" => Some(Self::Desktop),
            "quality" | "speech-quality" | "lora-quality" => Some(Self::Quality),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum ReviewOutcome {
    Pass,
    Failure,
    MeasuredNoGo,
    AllowedSkip,
    Pending,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ReviewReceiptRecord {
    file: String,
    domain: ReviewDomain,
    outcome: ReviewOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact: Option<String>,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ReceiptReviewsReport {
    pub(super) complete: bool,
    pub(super) directory: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) directory_error: Option<String>,
    pub(super) passes: Vec<String>,
    pub(super) failures: Vec<String>,
    pub(super) measured_no_go: Vec<String>,
    pub(super) allowed_skips: Vec<String>,
    pub(super) pending: Vec<String>,
    pub(super) missing_domains: Vec<String>,
    pub(super) owner_decisions: Vec<String>,
    pub(super) receipts: Vec<ReviewReceiptRecord>,
}

fn infer_domain_from_path_or_kind(
    relative_path: &str,
    object: &Map<String, Value>,
) -> Option<ReviewDomain> {
    let lower = relative_path.to_ascii_lowercase();
    if let Some(first_segment) = lower.split('/').next()
        && lower.contains('/')
        && let Some(domain) = ReviewDomain::parse(first_segment)
    {
        return Some(domain);
    }
    let hint = unique_field(object, &["kind", "Kind", "operation", "Operation"], "kind")
        .ok()
        .flatten()
        .and_then(|(_, value)| value.as_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let combined = format!("{lower} {hint}");
    if combined.contains("smoke-receipt")
        || combined.contains("release-package")
        || combined.contains("build-manifest")
        || combined.contains("portable-release")
    {
        Some(ReviewDomain::R1)
    } else if combined.contains("acceptance")
        || combined.contains("host.json")
        || combined.contains("capture-tools")
        || combined.contains("request-timing")
        || combined.contains("kv-promotion")
        || combined.contains("hexagon")
        || combined.contains("adreno")
    {
        Some(ReviewDomain::Device)
    } else if combined.contains("desktop")
        || combined.contains("bonsai-chat")
        || combined.contains("chat-ui")
        || combined.contains("chat-package")
    {
        Some(ReviewDomain::Desktop)
    } else if combined.contains("dr-g2")
        || combined.contains("speech-evaluation")
        || combined.contains("listening")
        || combined.contains("lora-diff")
        || combined.contains("quality")
    {
        Some(ReviewDomain::Quality)
    } else {
        None
    }
}

fn classify_review_outcome(object: &Map<String, Value>) -> Result<ReviewOutcome> {
    let mut labels = Vec::new();
    for key in [
        "status", "Status", "outcome", "Outcome", "decision", "Decision", "verdict", "Verdict",
        "result", "Result",
    ] {
        if let Some(value) = object.get(key) {
            let text = value
                .as_str()
                .map(|raw| raw.trim().to_ascii_lowercase())
                .filter(|raw| !raw.is_empty())
                .ok_or_else(|| format!("Invalid {key} field in review receipt."))?;
            labels.push(text);
        }
    }
    let no_go_flag = unique_field(
        object,
        &["measuredNoGo", "MeasuredNoGo", "noGo", "no_go"],
        "measuredNoGo",
    )?
    .and_then(|(_, value)| value.as_bool());
    let passed_flag = unique_field(
        object,
        &["passed", "Passed", "success", "Success"],
        "passed",
    )?
    .map(|(_, value)| {
        parse_bool_flag(value, true).ok_or_else(|| "Invalid passed/Success boolean.".to_owned())
    })
    .transpose()?;
    let allowed_skip_flag = unique_field(
        object,
        &["allowedSkip", "AllowedSkip", "skipAllowed", "skip_allowed"],
        "allowedSkip",
    )?
    .and_then(|(_, value)| value.as_bool())
    .unwrap_or(false);

    fn merge_outcome(derived: &mut Option<ReviewOutcome>, candidate: ReviewOutcome) -> Result<()> {
        match *derived {
            Some(existing) if existing != candidate => {
                Err("Conflicting outcome fields in review receipt.".into())
            }
            _ => {
                *derived = Some(candidate);
                Ok(())
            }
        }
    }

    let mut derived: Option<ReviewOutcome> = None;

    if no_go_flag == Some(true) {
        merge_outcome(&mut derived, ReviewOutcome::MeasuredNoGo)?;
    }
    for label in &labels {
        let outcome = if label == "no-go"
            || label == "measured-no-go"
            || label == "measurednogo"
            || label == "screen-no-go"
            || label.starts_with("no-go-")
        {
            ReviewOutcome::MeasuredNoGo
        } else if label == "allowed-skip" || label == "allowedskip" {
            ReviewOutcome::AllowedSkip
        } else if label == "skipped" {
            if allowed_skip_flag {
                ReviewOutcome::AllowedSkip
            } else {
                return Err("Unapproved skipped status without allowedSkip authorization.".into());
            }
        } else if matches!(label.as_str(), "pending" | "in_progress") {
            ReviewOutcome::Pending
        } else if matches!(
            label.as_str(),
            "pass" | "passed" | "go" | "ok" | "verified" | "covered" | "success"
        ) {
            ReviewOutcome::Pass
        } else if matches!(label.as_str(), "fail" | "failed" | "error" | "rejected") {
            ReviewOutcome::Failure
        } else {
            return Err(format!("Unsupported review receipt outcome '{label}'."));
        };
        merge_outcome(&mut derived, outcome)?;
    }
    if let Some(passed) = passed_flag {
        if passed {
            merge_outcome(&mut derived, ReviewOutcome::Pass)?;
        } else if !matches!(
            derived,
            Some(ReviewOutcome::MeasuredNoGo | ReviewOutcome::AllowedSkip | ReviewOutcome::Pending)
        ) {
            merge_outcome(&mut derived, ReviewOutcome::Failure)?;
        }
    }
    derived.ok_or_else(|| "Missing outcome/passed status in review receipt.".into())
}

fn validate_review_digests(object: &Map<String, Value>) -> Result<()> {
    for key in [
        "sha256",
        "Sha256",
        "artifactSha256",
        "executableSha256",
        "manifestSha256",
        "receiptSha256",
        "modelSha256",
        "adapterSha256",
        "packageSha256",
        "captureToolsSha256",
        "verifiedInferenceLockSha256",
    ] {
        if let Some(value) = object.get(key)
            && !value.is_null()
        {
            let hash = value
                .as_str()
                .filter(|sha| is_lower_hex(sha, 64))
                .ok_or_else(|| format!("Invalid {key} SHA-256 digest in review receipt."))?;
            let _ = hash;
        }
    }
    Ok(())
}

fn collect_review_files(
    root: &Path,
    current: &Path,
    depth: usize,
    visited: &mut usize,
    files: &mut Vec<(String, std::path::PathBuf)>,
    failures: &mut Vec<String>,
) {
    if depth > MAX_REVIEW_DEPTH {
        failures.push(format!(
            "Receipt review directory exceeds maximum depth {MAX_REVIEW_DEPTH}."
        ));
        return;
    }
    let entries = match fs::read_dir(current) {
        Ok(entries) => entries,
        Err(error) => {
            failures.push(format!("Cannot read review directory: {error}"));
            return;
        }
    };
    let mut sorted = Vec::new();
    for entry in entries {
        match entry {
            Ok(entry) => sorted.push(entry.path()),
            Err(error) => failures.push(format!("Failed reading review directory entry: {error}")),
        }
    }
    sorted.sort();
    for path in sorted {
        *visited += 1;
        if *visited > MAX_REVIEW_ENTRIES {
            failures.push(format!(
                "Receipt review directory exceeds maximum entry bound {MAX_REVIEW_ENTRIES}."
            ));
            return;
        }
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                failures.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        if is_link(&metadata) {
            failures.push(format!(
                "Redirected symlink or reparse point rejected in receipt reviews: {}",
                path.display()
            ));
            continue;
        }
        let relative = match path.strip_prefix(root) {
            Ok(rel) => match rel.to_str() {
                Some(text) => text.replace('\\', "/"),
                None => {
                    failures.push("Non-UTF-8 path in receipt reviews directory.".into());
                    continue;
                }
            },
            Err(error) => {
                failures.push(error.to_string());
                continue;
            }
        };
        if !validate_repo_relative_path(&relative) {
            failures.push(format!("Unsafe receipt review relative path '{relative}'."));
            continue;
        }
        if metadata.is_dir() {
            collect_review_files(root, &path, depth + 1, visited, files, failures);
        } else if metadata.is_file() && relative.to_ascii_lowercase().ends_with(".json") {
            files.push((relative, path));
        }
    }
}

pub(super) fn ingest_receipt_reviews(
    directory: &Path,
    revision: &str,
    prism_revision: &str,
) -> ReceiptReviewsReport {
    let mut report = ReceiptReviewsReport {
        directory: directory.to_string_lossy().into_owned(),
        ..ReceiptReviewsReport::default()
    };
    match fs::symlink_metadata(directory) {
        Ok(metadata) if metadata.is_dir() && !is_link(&metadata) => {}
        Ok(_) => {
            report.directory_error =
                Some("Expected a plain non-reparse receipt reviews directory.".into());
            report
                .failures
                .push("Expected a plain non-reparse receipt reviews directory.".into());
            report.missing_domains = [
                ReviewDomain::R1,
                ReviewDomain::Device,
                ReviewDomain::Desktop,
                ReviewDomain::Quality,
            ]
            .into_iter()
            .map(|domain| domain.as_str().to_owned())
            .collect();
            return report;
        }
        Err(error) => {
            let message = error.to_string();
            report.directory_error = Some(message.clone());
            report.failures.push(message);
            report.missing_domains = [
                ReviewDomain::R1,
                ReviewDomain::Device,
                ReviewDomain::Desktop,
                ReviewDomain::Quality,
            ]
            .into_iter()
            .map(|domain| domain.as_str().to_owned())
            .collect();
            return report;
        }
    }

    let mut files = Vec::new();
    let mut visited = 0_usize;
    collect_review_files(
        directory,
        directory,
        0,
        &mut visited,
        &mut files,
        &mut report.failures,
    );

    let mut valid_domains = BTreeSet::new();
    let mut seen_identities: BTreeMap<(ReviewDomain, String), ReviewOutcome> = BTreeMap::new();
    let mut seen_profiles: BTreeMap<(ReviewDomain, String), (String, ReviewOutcome)> =
        BTreeMap::new();
    let mut consistency = RunConsistency::default();
    let mut run_id_seen: Option<(u64, u64, String)> = None;

    for (relative, path) in files {
        let bytes = match read_bounded_plain_file(&path, MAX_RECEIPT_BYTES) {
            Ok(bytes) => bytes,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };
        let object = match parse_unique_json(&bytes) {
            Ok(object) => object,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };

        let explicit_domain = match unique_field(
            &object,
            &["domain", "reviewDomain", "category", "gate"],
            "reviewDomain",
        ) {
            Ok(Some((_, value))) => match value.as_str().and_then(ReviewDomain::parse) {
                Some(domain) => Some(domain),
                None => {
                    report
                        .failures
                        .push(format!("{relative}: unsupported review domain."));
                    continue;
                }
            },
            Ok(None) => None,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };
        let inferred_domain = infer_domain_from_path_or_kind(&relative, &object);
        let domain = match (explicit_domain, inferred_domain) {
            (Some(explicit), Some(inferred)) if explicit != inferred => {
                report.failures.push(format!(
                    "{relative}: conflicting review domain '{}' vs '{}'.",
                    explicit.as_str(),
                    inferred.as_str()
                ));
                continue;
            }
            (Some(domain), _) | (None, Some(domain)) => domain,
            (None, None) => {
                report
                    .failures
                    .push(format!("{relative}: unable to classify review domain."));
                continue;
            }
        };

        let schema_ok = match unique_field(&object, &["schemaVersion", "SchemaVersion"], "schema") {
            Ok(Some((_, value))) => value.as_u64().is_some_and(|version| version > 0),
            Ok(None) => false,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };
        if !schema_ok {
            report.failures.push(format!(
                "{relative}: missing or invalid positive schemaVersion."
            ));
            continue;
        }

        match extract_revision(&object) {
            Ok(Some(actual)) if actual == revision => {}
            Ok(Some(actual)) => {
                report.failures.push(format!(
                    "{relative}: stale or mismatched revision '{actual}' (expected '{revision}')."
                ));
                continue;
            }
            Ok(None) => {
                report
                    .failures
                    .push(format!("{relative}: missing revision field."));
                continue;
            }
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        }

        match unique_field(
            &object,
            &["prismRevision", "prism_revision"],
            "prismRevision",
        ) {
            Ok(Some((_, prism_val))) if prism_val.as_str() != Some(prism_revision) => {
                report.failures.push(format!(
                    "{relative}: mismatched prismRevision (expected '{prism_revision}')."
                ));
                continue;
            }
            Ok(_) => {}
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        }

        if let Err(error) = validate_review_digests(&object) {
            report.failures.push(format!("{relative}: {error}"));
            continue;
        }

        match unique_field(
            &object,
            &["architecture", "Architecture", "target"],
            "architecture",
        ) {
            Ok(Some((_, arch_val))) => {
                let arch = arch_val
                    .as_str()
                    .map(|raw| raw.trim().to_ascii_lowercase())
                    .unwrap_or_default();
                if !matches!(
                    arch.as_str(),
                    "arm64" | "aarch64" | "aarch64-pc-windows-msvc"
                ) {
                    report.failures.push(format!(
                        "{relative}: unsupported non-ARM64 target architecture '{arch}'."
                    ));
                    continue;
                }
            }
            Ok(None) => {}
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        }

        let profile = match unique_field(
            &object,
            &[
                "profile", "Profile", "workload", "Workload", "surface", "check",
            ],
            "profile",
        ) {
            Ok(Some((_, value))) => match parse_non_empty_ascii(value, "profile") {
                Ok(text) => Some(text),
                Err(error) => {
                    report.failures.push(format!("{relative}: {error}"));
                    continue;
                }
            },
            Ok(None) => None,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };

        let device = match unique_field(
            &object,
            &[
                "device",
                "Device",
                "Cpu",
                "cpu",
                "snapdragonFamily",
                "hardware",
            ],
            "device",
        ) {
            Ok(Some((_, value))) => match parse_non_empty_ascii(value, "device") {
                Ok(text) => Some(text),
                Err(error) => {
                    report.failures.push(format!("{relative}: {error}"));
                    continue;
                }
            },
            Ok(None) => None,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };

        let artifact_name = match unique_field(
            &object,
            &["artifact", "artifactName", "file", "package"],
            "artifact",
        ) {
            Ok(Some((_, value))) => match parse_non_empty_ascii(value, "artifact") {
                Ok(text) => Some(text),
                Err(error) => {
                    report.failures.push(format!("{relative}: {error}"));
                    continue;
                }
            },
            Ok(None) => None,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };

        let artifact_digest = match unique_field(
            &object,
            &[
                "artifactSha256",
                "manifestSha256",
                "executableSha256",
                "sha256",
                "Sha256",
            ],
            "artifact digest",
        ) {
            Ok(Some((_, value))) => match parse_non_empty_ascii(value, "artifact digest") {
                Ok(text) => Some(text),
                Err(error) => {
                    report.failures.push(format!("{relative}: {error}"));
                    continue;
                }
            },
            Ok(None) => None,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };

        let artifact = artifact_name.or(artifact_digest).or_else(|| {
            (object.contains_key("Files") || object.contains_key("files"))
                .then(|| "files-manifest".into())
        });

        if domain == ReviewDomain::R1 && artifact.is_none() {
            report.failures.push(format!(
                "{relative}: R1 receipt missing artifact/digest identity."
            ));
            continue;
        }
        if domain == ReviewDomain::Device && (profile.is_none() || device.is_none()) {
            report.failures.push(format!(
                "{relative}: device receipt requires both profile and device identity."
            ));
            continue;
        }
        if domain == ReviewDomain::Desktop && profile.is_none() && artifact.is_none() {
            report.failures.push(format!(
                "{relative}: desktop receipt requires profile or artifact identity."
            ));
            continue;
        }
        if domain == ReviewDomain::Quality && profile.is_none() {
            report.failures.push(format!(
                "{relative}: quality receipt requires profile/workload identity."
            ));
            continue;
        }

        let mut conflicts = Vec::new();
        if let Err(error) = consistency.record_object(&object, &relative, &mut conflicts) {
            report.failures.push(format!("{relative}: {error}"));
            continue;
        }
        if !conflicts.is_empty() {
            report.failures.extend(conflicts);
            continue;
        }
        match (extract_run_id(&object), extract_run_attempt(&object)) {
            (Ok(Some(id)), Ok(Some(attempt))) => match &run_id_seen {
                Some((prev_id, prev_attempt, prev_file))
                    if (*prev_id, *prev_attempt) != (id, attempt) =>
                {
                    report.failures.push(format!(
                        "{relative}: conflicting run identity {id}/{attempt} vs '{prev_file}' ({prev_id}/{prev_attempt})."
                    ));
                    continue;
                }
                Some(_) => {}
                None => run_id_seen = Some((id, attempt, relative.clone())),
            },
            (Err(error), _) | (_, Err(error)) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
            _ => {}
        }

        let outcome = match classify_review_outcome(&object) {
            Ok(outcome) => outcome,
            Err(error) => {
                report.failures.push(format!("{relative}: {error}"));
                continue;
            }
        };

        let explicit_id = object
            .get("receiptId")
            .or_else(|| object.get("id"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let identity_key = explicit_id.unwrap_or_else(|| {
            format!(
                "{}|{}|{}",
                profile.as_deref().unwrap_or(""),
                device.as_deref().unwrap_or(""),
                artifact.as_deref().unwrap_or(&relative)
            )
        });
        if seen_identities
            .insert((domain, identity_key.clone()), outcome)
            .is_some()
        {
            report.failures.push(format!(
                "{relative}: duplicate {} receipt for '{identity_key}'.",
                domain.as_str()
            ));
            continue;
        }
        if let Some(profile_name) = &profile {
            let key = (domain, profile_name.clone());
            if let Some((first_file, first_outcome)) = seen_profiles.get(&key)
                && *first_outcome != outcome
            {
                report.failures.push(format!(
                    "{relative}: conflicting {} outcomes for profile '{profile_name}' vs '{first_file}'.",
                    domain.as_str()
                ));
                continue;
            }
            seen_profiles.insert(key, (relative.clone(), outcome));
        }

        if let Some(decision) = object
            .get("ownerDecision")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            report
                .owner_decisions
                .push(format!("{}: {decision}", domain.as_str()));
        }

        let label = format!("{}: {relative}", domain.as_str());
        match outcome {
            ReviewOutcome::Pass => {
                valid_domains.insert(domain);
                report.passes.push(label);
            }
            ReviewOutcome::Failure => {
                report.failures.push(label);
            }
            ReviewOutcome::MeasuredNoGo => {
                valid_domains.insert(domain);
                report.measured_no_go.push(label);
            }
            ReviewOutcome::AllowedSkip => {
                valid_domains.insert(domain);
                report.allowed_skips.push(label);
            }
            ReviewOutcome::Pending => {
                valid_domains.insert(domain);
                report.pending.push(label);
            }
        }

        report.receipts.push(ReviewReceiptRecord {
            file: relative,
            domain,
            outcome,
            profile,
            device,
            artifact,
        });
    }

    for domain in [
        ReviewDomain::R1,
        ReviewDomain::Device,
        ReviewDomain::Desktop,
        ReviewDomain::Quality,
    ] {
        if !valid_domains.contains(&domain) {
            report.missing_domains.push(domain.as_str().to_owned());
        }
    }

    report.complete = report.directory_error.is_none()
        && report.failures.is_empty()
        && report.missing_domains.is_empty()
        && report.pending.is_empty()
        && report.measured_no_go.is_empty();
    report
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ReadinessSummary {
    pub(super) passes: Vec<String>,
    pub(super) failures: Vec<String>,
    pub(super) measured_no_go: Vec<String>,
    pub(super) allowed_skips: Vec<String>,
    pub(super) pending_work: Vec<String>,
    pub(super) missing_inputs: Vec<String>,
    pub(super) owner_decisions: Vec<String>,
}

pub(super) fn build_readiness_summary(
    workflows: &[Value],
    missing_inputs: &[&str],
    receipt_reviews: Option<&ReceiptReviewsReport>,
    pending: &[&str],
) -> ReadinessSummary {
    let mut summary = ReadinessSummary {
        missing_inputs: missing_inputs
            .iter()
            .map(|item| (*item).to_owned())
            .collect(),
        pending_work: pending.iter().map(|item| (*item).to_owned()).collect(),
        ..ReadinessSummary::default()
    };

    for workflow in workflows {
        let repository = workflow["repository"].as_str().unwrap_or("unknown");
        let repo_short = repository.rsplit('/').next().unwrap_or(repository);
        let workflow_name = workflow["workflow"].as_str().unwrap_or("unknown");
        let label = format!("{repo_short}/{workflow_name}");
        let status = workflow["status"].as_str().unwrap_or("unknown");

        if status == "rejected" {
            let error = workflow["error"].as_str().unwrap_or("rejected");
            summary.failures.push(format!("{label}: {error}"));
            continue;
        }
        if status == "pending" && !workflow["selection"].is_null() {
            summary
                .pending_work
                .push(format!("{label}: selected run is still in progress"));
        }

        let Some(jobs) = workflow["jobs"].as_object() else {
            continue;
        };
        if let Some(passed) = jobs.get("passed").and_then(Value::as_array) {
            for job in passed.iter().filter_map(Value::as_str) {
                summary.passes.push(format!("{label}: {job}"));
            }
        }
        if let Some(skips) = jobs.get("allowedSkips").and_then(Value::as_array) {
            for job in skips.iter().filter_map(Value::as_str) {
                summary.allowed_skips.push(format!("{label}: {job}"));
            }
        }
        if let Some(missing) = jobs.get("missingJobs").and_then(Value::as_array) {
            for job in missing.iter().filter_map(Value::as_str) {
                summary.failures.push(format!("{label}: missing job {job}"));
            }
        }
        if let Some(failures) = jobs.get("failures").and_then(Value::as_array) {
            for failure in failures.iter().filter_map(Value::as_str) {
                summary.failures.push(format!("{label}: {failure}"));
            }
        }
        if let Some(metadata) = jobs.get("artifactMetadata").and_then(Value::as_object) {
            if let Some(missing) = metadata.get("missing").and_then(Value::as_array) {
                for artifact in missing.iter().filter_map(Value::as_str) {
                    summary
                        .failures
                        .push(format!("{label}: missing artifact {artifact}"));
                }
            }
            if let Some(failures) = metadata.get("failures").and_then(Value::as_array) {
                for failure in failures.iter().filter_map(Value::as_str) {
                    summary.failures.push(format!("{label}: {failure}"));
                }
            }
            if let Some(archives) = metadata
                .get("archiveVerification")
                .and_then(Value::as_object)
            {
                if let Some(error) = archives.get("directoryError").and_then(Value::as_str) {
                    summary.failures.push(format!("{label}: {error}"));
                }
                if let Some(missing) = archives.get("missing").and_then(Value::as_object) {
                    for (name, id) in missing {
                        summary
                            .failures
                            .push(format!("{label}: missing archive {name} ({id})"));
                    }
                }
                if let Some(failures) = archives.get("failures").and_then(Value::as_object) {
                    for (name, error) in failures {
                        let text = error.as_str().unwrap_or("archive verification failed");
                        summary
                            .failures
                            .push(format!("{label}: archive {name}: {text}"));
                    }
                }
            }
            if let Some(receipts) = metadata
                .get("receiptVerification")
                .and_then(Value::as_object)
            {
                if let Some(verified) = receipts.get("verified").and_then(Value::as_object) {
                    for (archive, entries) in verified {
                        if let Some(list) = entries.as_array() {
                            for entry in list.iter().filter_map(Value::as_str) {
                                summary.passes.push(format!("{label}: {archive}/{entry}"));
                            }
                        }
                    }
                }
                if let Some(missing) = receipts.get("missing").and_then(Value::as_object) {
                    for (archive, entries) in missing {
                        if let Some(list) = entries.as_array() {
                            for entry in list.iter().filter_map(Value::as_str) {
                                summary
                                    .failures
                                    .push(format!("{label}: missing receipt {archive}/{entry}"));
                            }
                        }
                    }
                }
                if let Some(failures) = receipts.get("failures").and_then(Value::as_object) {
                    for (archive, errors) in failures {
                        if let Some(list) = errors.as_array() {
                            for err in list.iter().filter_map(Value::as_str) {
                                summary.failures.push(format!("{label}: {archive}: {err}"));
                            }
                        }
                    }
                }
                if let Some(conflicts) = receipts.get("runConflicts").and_then(Value::as_array) {
                    for conflict in conflicts.iter().filter_map(Value::as_str) {
                        summary.failures.push(format!("{label}: {conflict}"));
                    }
                }
            }
        }
    }

    match receipt_reviews {
        Some(reviews) => {
            summary.passes.extend(reviews.passes.iter().cloned());
            summary.failures.extend(reviews.failures.iter().cloned());
            summary
                .measured_no_go
                .extend(reviews.measured_no_go.iter().cloned());
            summary
                .allowed_skips
                .extend(reviews.allowed_skips.iter().cloned());
            summary.pending_work.extend(reviews.pending.iter().cloned());
            for domain in &reviews.missing_domains {
                summary
                    .missing_inputs
                    .push(format!("receipt-reviews:{domain}"));
            }
            summary
                .owner_decisions
                .extend(reviews.owner_decisions.iter().cloned());
        }
        None => {
            summary.missing_inputs.push("--receipt-reviews".into());
        }
    }

    summary
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write as _};

    use serde_json::json;
    use zip::{ZipWriter, write::SimpleFileOptions};

    use super::super::tests::REVISION;
    use super::*;
    use crate::impact::workspace::ScratchDir;

    fn zip_fixture(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, bytes) in entries {
            if name.ends_with('/') {
                writer
                    .add_directory(*name, options)
                    .map_err(|error| error.to_string())?;
            } else {
                writer
                    .start_file(*name, options)
                    .map_err(|error| error.to_string())?;
                writer.write_all(bytes).map_err(|error| error.to_string())?;
            }
        }
        Ok(writer
            .finish()
            .map_err(|error| error.to_string())?
            .into_inner())
    }

    #[test]
    fn archive_receipts_verify_exact_run_attempt_and_revision() -> Result<()> {
        let package_receipt = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "RunId": "13",
            "RunAttempt": "2",
            "Toolchain": "nightly-2026-12-25-aarch64-pc-windows-msvc",
            "CompilerIdentity": "rustc-fixed",
            "ModelExecuted": false,
            "Files": [
                {"Name": "bonsai-tools.exe", "Bytes": 100, "Sha256": "b".repeat(64)}
            ]
        }))
        .map_err(|error| error.to_string())?;
        let workflow_contract = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Kind": "bonsai25-acceptance-hosted-controls",
            "Revision": REVISION,
            "RunId": 13,
            "RunAttempt": 2,
            "ModelFreeCases": [
                {"Name": "native_bonsai25_lifecycle_uses_explicit_adapter_free_cpu_profile", "Passed": 1}
            ]
        }))
        .map_err(|error| error.to_string())?;
        let analyzers = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "runId": 13,
            "runAttempt": 2,
            "Toolchain": "nightly-2026-12-25-aarch64-pc-windows-msvc",
            "CompilerIdentity": "rustc-fixed",
            "Success": true,
            "SkippedChecks": [],
            "WorkspaceSha256": "c".repeat(64),
            "LockSha256": "d".repeat(64),
            "RegistrySha256": "e".repeat(64),
            "PlannedCargoInvocations": 1,
            "Checks": [
                {"Name": "packages-clippy", "Phase": "clippy", "Passed": true, "ExitCode": 0}
            ]
        }))
        .map_err(|error| error.to_string())?;
        let lane_checks = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "run_id": "13",
            "run_attempt": "2",
            "Toolchain": "nightly-2026-12-25-aarch64-pc-windows-msvc",
            "CompilerIdentity": "rustc-fixed",
            "Success": true,
            "SkippedChecks": [],
            "WorkspaceSha256": "c".repeat(64),
            "LockSha256": "d".repeat(64),
            "RegistrySha256": "e".repeat(64),
            "PlannedCargoInvocations": 2,
            "Checks": [
                {"Name": "bonsai-broker-clippy", "Phase": "clippy", "Passed": true, "ExitCode": 0},
                {"Name": "bonsai-broker-test", "Phase": "test", "Passed": true, "ExitCode": 0}
            ]
        }))
        .map_err(|error| error.to_string())?;

        let package_zip = zip_fixture(&[
            ("receipt.json", &package_receipt),
            ("workflow-contract.json", &workflow_contract),
            ("strict-release-analyzers.json", &analyzers),
        ])?;
        let lane_zip = zip_fixture(&[("rust-checks.json", &lane_checks)])?;

        let mut consistency = RunConsistency::default();
        let mut report = ArchiveReceiptVerification::default();
        inspect_archive_receipts(
            Cursor::new(package_zip),
            "native-acceptance-bin-13-2",
            13,
            2,
            REVISION,
            &mut consistency,
            &mut report,
        );
        inspect_archive_receipts(
            Cursor::new(lane_zip),
            "broker-checks-core-broker-13",
            13,
            2,
            REVISION,
            &mut consistency,
            &mut report,
        );
        assert!(report.failures.is_empty(), "{:?}", report.failures);
        assert!(report.missing.is_empty(), "{:?}", report.missing);
        assert!(
            report.run_conflicts.is_empty(),
            "{:?}",
            report.run_conflicts
        );
        assert_eq!(
            report
                .verified
                .get("native-acceptance-bin-13-2")
                .map(Vec::len),
            Some(3)
        );
        assert_eq!(
            report
                .verified
                .get("broker-checks-core-broker-13")
                .map(Vec::len),
            Some(1)
        );

        // Traversal, duplicate JSON keys, non-UTF-8 and oversized entry count are rejected.
        let traversal = zip_fixture(&[("../receipt.json", &package_receipt)])?;
        let duplicate_json_keys =
            zip_fixture(&[("rust-checks.json", br#"{"Revision":"a","Revision":"a"}"#)])?;
        let non_utf8 = zip_fixture(&[("rust-checks.json", &[0xff, 0xfe, 0x00])])?;
        let mut too_many = Vec::with_capacity(MAX_ARCHIVE_ENTRIES + 1);
        for index in 0..=MAX_ARCHIVE_ENTRIES {
            too_many.push((format!("extra-{index}.txt"), b"ok".to_vec()));
        }
        let too_many_refs: Vec<(&str, &[u8])> = too_many
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        let oversized_entries = zip_fixture(&too_many_refs)?;

        for (label, bytes) in [
            ("traversal", traversal),
            ("duplicate-keys", duplicate_json_keys),
            ("non-utf8", non_utf8),
            ("entry-cap", oversized_entries),
        ] {
            let mut bad_report = ArchiveReceiptVerification::default();
            let mut bad_consistency = RunConsistency::default();
            inspect_archive_receipts(
                Cursor::new(bytes),
                "broker-checks-core-broker-13",
                13,
                2,
                REVISION,
                &mut bad_consistency,
                &mut bad_report,
            );
            assert!(!bad_report.failures.is_empty(), "{label}");
        }
        Ok(())
    }

    #[test]
    fn archive_receipts_reject_stale_duplicate_and_conflicting_cache_hits() -> Result<()> {
        let stale_cached = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": "f".repeat(40),
            "runId": 13,
            "runAttempt": 2,
            "CargoTimingCache": {"Mode": "cached", "PrimaryKey": "k1", "MatchedKey": "k1"},
            "Success": true,
            "SkippedChecks": [],
            "Checks": [{"Name": "bonsai-broker-test", "Passed": true, "ExitCode": 0}]
        }))
        .map_err(|error| error.to_string())?;
        let prior_attempt_cached = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "runId": 13,
            "runAttempt": 1,
            "CargoTimingCache": {"Mode": "cached", "PrimaryKey": "k1", "MatchedKey": "k1"},
            "Success": true,
            "SkippedChecks": [],
            "Checks": [{"Name": "bonsai-broker-test", "Passed": true, "ExitCode": 0}]
        }))
        .map_err(|error| error.to_string())?;
        let duplicate_check = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "Success": true,
            "SkippedChecks": [],
            "Checks": [
                {"Name": "bonsai-broker-test", "Passed": true, "ExitCode": 0},
                {"Name": "bonsai-broker-test", "Passed": true, "ExitCode": 0}
            ]
        }))
        .map_err(|error| error.to_string())?;
        let missing_receipt = zip_fixture(&[("notes.txt", b"no json receipt")])?;

        for (label, bytes) in [
            (
                "stale-revision",
                zip_fixture(&[("rust-checks.json", &stale_cached)])?,
            ),
            (
                "prior-attempt",
                zip_fixture(&[("rust-checks.json", &prior_attempt_cached)])?,
            ),
            (
                "duplicate-check",
                zip_fixture(&[("rust-checks.json", &duplicate_check)])?,
            ),
        ] {
            let mut consistency = RunConsistency::default();
            let mut report = ArchiveReceiptVerification::default();
            inspect_archive_receipts(
                Cursor::new(bytes),
                "broker-checks-core-broker-13",
                13,
                2,
                REVISION,
                &mut consistency,
                &mut report,
            );
            assert!(
                !report.failures.is_empty(),
                "{label} must be rejected even on cache hit"
            );
        }

        let mut missing_consistency = RunConsistency::default();
        let mut missing_report = ArchiveReceiptVerification::default();
        inspect_archive_receipts(
            Cursor::new(missing_receipt),
            "broker-checks-core-broker-13",
            13,
            2,
            REVISION,
            &mut missing_consistency,
            &mut missing_report,
        );
        assert_eq!(
            missing_report
                .missing
                .get("broker-checks-core-broker-13")
                .map(Vec::as_slice),
            Some(["rust-checks.json".to_owned()].as_slice())
        );

        // Conflicting LockSha256 across two cache-hit lane archives is flagged.
        let lane_a = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "LockSha256": "a".repeat(64),
            "Success": true,
            "SkippedChecks": [],
            "Checks": [{"Name": "bonsai-broker-test", "Passed": true, "ExitCode": 0}]
        }))
        .map_err(|error| error.to_string())?;
        let lane_b = serde_json::to_vec(&json!({
            "SchemaVersion": 2,
            "Revision": REVISION,
            "LockSha256": "b".repeat(64),
            "Success": true,
            "SkippedChecks": [],
            "Checks": [{"Name": "bonsai-chat-test", "Passed": true, "ExitCode": 0}]
        }))
        .map_err(|error| error.to_string())?;
        let mut conflict_consistency = RunConsistency::default();
        let mut conflict_report = ArchiveReceiptVerification::default();
        inspect_archive_receipts(
            Cursor::new(zip_fixture(&[("rust-checks.json", &lane_a)])?),
            "broker-checks-core-broker-13",
            13,
            2,
            REVISION,
            &mut conflict_consistency,
            &mut conflict_report,
        );
        inspect_archive_receipts(
            Cursor::new(zip_fixture(&[("rust-checks.json", &lane_b)])?),
            "broker-checks-ui-broker-13",
            13,
            2,
            REVISION,
            &mut conflict_consistency,
            &mut conflict_report,
        );
        assert!(!conflict_report.run_conflicts.is_empty());

        // Duplicate ZIP central directory entries are rejected.
        let first = "a.json";
        let second = "b.json";
        let valid_bytes = br#"{"Revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}"#;
        let mut duplicate_zip = zip_fixture(&[(first, valid_bytes), (second, valid_bytes)])?;
        let central_name = duplicate_zip
            .windows(second.len())
            .rposition(|window| window == second.as_bytes())
            .ok_or("Missing central directory name.")?;
        duplicate_zip[central_name..central_name + second.len()].copy_from_slice(first.as_bytes());
        let mut dup_consistency = RunConsistency::default();
        let mut dup_report = ArchiveReceiptVerification::default();
        inspect_archive_receipts(
            Cursor::new(duplicate_zip),
            "broker-checks-core-broker-13",
            13,
            2,
            REVISION,
            &mut dup_consistency,
            &mut dup_report,
        );
        assert!(!dup_report.failures.is_empty());
        Ok(())
    }

    #[test]
    fn readiness_summary_separates_passes_failures_nogo_skips_pending_missing_and_decisions()
    -> Result<()> {
        let scratch = ScratchDir::new("Bonsai-ReceiptReviews")?;
        for subdir in ["r1", "device", "desktop", "quality"] {
            fs::create_dir(scratch.join(subdir)).map_err(|error| error.to_string())?;
        }
        let prism_revision = "b".repeat(40);
        // R1 passing release-package smoke receipt
        fs::write(
            scratch.join("r1/smoke-receipt.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "sourceRevision": REVISION,
                "prismRevision": prism_revision,
                "artifact": "bonsai-portable-arm64.exe",
                "manifestSha256": "c".repeat(64),
                "passed": true
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        // Device measured no-go outcome (not a failure, not an allowed skip)
        fs::write(
            scratch.join("device/kv-promotion.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "bonsai25-pq2-k4v3",
                "device": "Snapdragon X2 Elite Extreme",
                "architecture": "Arm64",
                "status": "no-go",
                "passed": false,
                "ownerDecision": "Retain FP16 KV default; keep K4/V3 no-go."
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        // Desktop allowed skip
        fs::write(
            scratch.join("desktop/ui-clean-install.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "desktop-clean-machine",
                "status": "skipped",
                "allowedSkip": true
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        // Quality stale revision failure
        fs::write(
            scratch.join("quality/dr-g2-score.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": "f".repeat(40),
                "profile": "bonsai25-pq2-daisyrose",
                "passed": true
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;

        let reviews = ingest_receipt_reviews(scratch.path(), REVISION, &prism_revision);
        assert_eq!(reviews.passes, ["r1: r1/smoke-receipt.json"]);
        assert_eq!(reviews.measured_no_go, ["device: device/kv-promotion.json"]);
        assert_eq!(
            reviews.allowed_skips,
            ["desktop: desktop/ui-clean-install.json"]
        );
        assert_eq!(reviews.failures.len(), 1);
        assert!(reviews.failures[0].contains("stale or mismatched revision"));
        assert_eq!(reviews.missing_domains, ["quality"]);
        assert_eq!(
            reviews.owner_decisions,
            ["device: Retain FP16 KV default; keep K4/V3 no-go."]
        );

        let workflows = vec![json!({
            "repository": "symbiogenesis/SnapdragonBonsaiRunner",
            "workflow": "foundation.yml",
            "status": "incomplete",
            "selection": {"runId": 13, "runAttempt": 2},
            "jobs": {
                "passed": ["changes", "broker / core"],
                "allowedSkips": ["Bonsai 2.5 model acceptance package"],
                "missingJobs": [],
                "failures": [],
                "artifactMetadata": {
                    "matched": {},
                    "missing": [],
                    "failures": [],
                    "receiptVerification": {
                        "complete": true,
                        "verified": {"broker-checks-core-broker-13": ["rust-checks.json"]},
                        "missing": {},
                        "failures": {},
                        "runConflicts": []
                    }
                }
            }
        })];
        let summary = build_readiness_summary(
            &workflows,
            &["--source-checks", "--prism-foundation"],
            Some(&reviews),
            &["R2 package, case and backend receipts"],
        );
        assert!(
            summary
                .passes
                .contains(&"SnapdragonBonsaiRunner/foundation.yml: changes".to_owned())
        );
        assert!(
            summary
                .passes
                .contains(&"r1: r1/smoke-receipt.json".to_owned())
        );
        assert_eq!(summary.failures.len(), 1);
        assert_eq!(summary.measured_no_go, ["device: device/kv-promotion.json"]);
        assert_eq!(
            summary.allowed_skips,
            [
                "SnapdragonBonsaiRunner/foundation.yml: Bonsai 2.5 model acceptance package",
                "desktop: desktop/ui-clean-install.json"
            ]
        );
        assert_eq!(
            summary.pending_work,
            ["R2 package, case and backend receipts"]
        );
        assert_eq!(
            summary.missing_inputs,
            [
                "--source-checks",
                "--prism-foundation",
                "receipt-reviews:quality"
            ]
        );
        assert_eq!(
            summary.owner_decisions,
            ["device: Retain FP16 KV default; keep K4/V3 no-go."]
        );
        Ok(())
    }

    #[test]
    fn receipt_reviews_reject_duplicates_conflicts_unapproved_skips_and_bad_dirs() -> Result<()> {
        let missing_dir = ScratchDir::new("Bonsai-MissingReviews")?;
        let absent = missing_dir.join("absent");
        let absent_report = ingest_receipt_reviews(&absent, REVISION, &"b".repeat(40));
        assert!(absent_report.directory_error.is_some());
        assert!(!absent_report.complete);
        assert_eq!(absent_report.missing_domains.len(), 4);

        let scratch = ScratchDir::new("Bonsai-BadReviews")?;
        for subdir in ["r1", "device", "desktop", "quality"] {
            fs::create_dir(scratch.join(subdir)).map_err(|error| error.to_string())?;
        }
        // Duplicate R1 receipts with same artifact identity
        let r1_payload = serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "sourceRevision": REVISION,
            "artifact": "bonsai-portable.exe",
            "passed": true
        }))
        .map_err(|error| error.to_string())?;
        fs::write(scratch.join("r1/first.json"), &r1_payload).map_err(|error| error.to_string())?;
        fs::write(scratch.join("r1/second.json"), &r1_payload)
            .map_err(|error| error.to_string())?;
        // Conflicting device outcomes for the same profile
        fs::write(
            scratch.join("device/arm-a.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "bonsai25-pq2-no-adapter-row4",
                "device": "Snapdragon X Elite",
                "artifact": "pkg-a",
                "passed": true
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        fs::write(
            scratch.join("device/arm-b.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "bonsai25-pq2-no-adapter-row4",
                "device": "Snapdragon X2 Elite Extreme",
                "artifact": "pkg-b",
                "status": "no-go"
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        // Unapproved skip in desktop
        fs::write(
            scratch.join("desktop/unapproved-skip.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "desktop-update",
                "status": "skipped"
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        // Pending in quality
        fs::write(
            scratch.join("quality/pending-listening.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "q1-listening",
                "status": "pending"
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;

        let report = ingest_receipt_reviews(scratch.path(), REVISION, &"b".repeat(40));
        assert!(!report.complete);
        assert!(
            report
                .failures
                .iter()
                .any(|err| err.contains("duplicate r1"))
        );
        assert!(
            report
                .failures
                .iter()
                .any(|err| err.contains("conflicting device outcomes"))
        );
        assert!(
            report
                .failures
                .iter()
                .any(|err| err.contains("Unapproved skipped"))
        );
        assert_eq!(report.pending, ["quality: quality/pending-listening.json"]);
        Ok(())
    }

    #[test]
    fn prism_archive_receipts_verify_manifests_and_reject_tampered_stale_or_missing() -> Result<()>
    {
        let inner_zip = b"valid-prism-runtime-zip".to_vec();
        let inner_digest = bonsai_native_hash::hash_bytes(&inner_zip).map_err(|e| e.to_string())?;
        let inner_sha = const_hex::encode(inner_digest);
        let inner_len = u64::try_from(inner_zip.len()).map_err(|e| e.to_string())?;

        let crate_bytes = b"valid-crate-bytes".to_vec();
        let crate_digest =
            bonsai_native_hash::hash_bytes(&crate_bytes).map_err(|e| e.to_string())?;
        let crate_sha = const_hex::encode(crate_digest);
        let crate_len = u64::try_from(crate_bytes.len()).map_err(|e| e.to_string())?;

        let pin = PrismRuntimePin {
            version: "0.1.59".into(),
            commit: REVISION.into(),
            asset: super::super::PrismAssetPin {
                filename: "prism-inference-0.1.59-aarch64-pc-windows-msvc.zip".into(),
                bytes: inner_len,
                sha256: inner_sha.clone(),
            },
            files: vec![super::super::PrismBundleFile {
                name: "prism-inference.exe".into(),
                bytes: 2048,
                sha256: "a".repeat(64),
            }],
        };

        let bundle_receipt = serde_json::to_vec(&json!({
            "SchemaVersion": 1,
            "Repository": "https://github.com/symbiogenesis/prism-inference",
            "SourceRevision": REVISION,
            "Version": "0.1.59",
            "Target": "aarch64-pc-windows-msvc",
            "Toolchain": "nightly-2026-12-25-aarch64-pc-windows-msvc",
            "Files": [{"Name": "prism-inference.exe", "Bytes": 2048, "Sha256": "a".repeat(64)}],
            "Archive": {
                "Name": "prism-inference-0.1.59-aarch64-pc-windows-msvc.zip",
                "Bytes": inner_len,
                "Sha256": inner_sha
            },
            "RunId": 13,
            "RunAttempt": 2
        }))
        .map_err(|e| e.to_string())?;

        let valid_bundle = zip_fixture(&[
            (
                "prism-inference-0.1.59-aarch64-pc-windows-msvc.receipt.json",
                &bundle_receipt,
            ),
            (
                "prism-inference-0.1.59-aarch64-pc-windows-msvc.zip",
                &inner_zip,
            ),
        ])?;
        let tampered_inner_zip = zip_fixture(&[
            (
                "prism-inference-0.1.59-aarch64-pc-windows-msvc.receipt.json",
                &bundle_receipt,
            ),
            (
                "prism-inference-0.1.59-aarch64-pc-windows-msvc.zip",
                b"tampered-prism-runtime!",
            ),
        ])?;

        let mut report = ArchiveReceiptVerification::default();
        let mut consistency = BTreeMap::new();
        inspect_prism_archive_receipts(
            Cursor::new(valid_bundle),
            "prism-inference-0.1.59-aarch64-pc-windows-msvc",
            13,
            2,
            REVISION,
            Some(&pin),
            &mut consistency,
            &mut report,
        );
        assert!(report.failures.is_empty(), "{:?}", report.failures);
        assert!(report.missing.is_empty(), "{:?}", report.missing);

        let mut bad_inner = ArchiveReceiptVerification::default();
        let mut bad_consistency = BTreeMap::new();
        inspect_prism_archive_receipts(
            Cursor::new(tampered_inner_zip),
            "prism-inference-0.1.59-aarch64-pc-windows-msvc",
            13,
            2,
            REVISION,
            Some(&pin),
            &mut bad_consistency,
            &mut bad_inner,
        );
        assert!(
            bad_inner
                .failures
                .get("prism-inference-0.1.59-aarch64-pc-windows-msvc")
                .is_some_and(|errs| errs.iter().any(|e| e.contains("differ from receipt")))
        );

        // Pin mismatch is rejected.
        let mut mismatched_pin = pin.clone();
        mismatched_pin.asset.sha256 = "f".repeat(64);
        let mut pin_report = ArchiveReceiptVerification::default();
        let mut pin_consistency = BTreeMap::new();
        inspect_prism_archive_receipts(
            Cursor::new(zip_fixture(&[
                (
                    "prism-inference-0.1.59-aarch64-pc-windows-msvc.receipt.json",
                    &bundle_receipt,
                ),
                (
                    "prism-inference-0.1.59-aarch64-pc-windows-msvc.zip",
                    &inner_zip,
                ),
            ])?),
            "prism-inference-0.1.59-aarch64-pc-windows-msvc",
            13,
            2,
            REVISION,
            Some(&mismatched_pin),
            &mut pin_consistency,
            &mut pin_report,
        );
        assert!(!pin_report.failures.is_empty());

        // Source-package archive validates .crate digest and Cargo.lock presence.
        let src_pkg_receipt = serde_json::to_vec(&json!({
            "schema_version": 1,
            "source_revision": REVISION,
            "run_id": "13",
            "run_attempt": "2",
            "packages": [{"name": "bonsai-ternary", "version": "0.1.0", "bytes": crate_len, "sha256": crate_sha}],
            "models_loaded": false
        }))
        .map_err(|e| e.to_string())?;
        let commands = serde_json::to_vec(&json!([{"argv": ["cargo", "package"]}]))
            .map_err(|e| e.to_string())?;
        let bad_crate = zip_fixture(&[
            ("receipt.json", &src_pkg_receipt),
            ("commands.json", &commands),
            ("Cargo.lock", b"# lock"),
            ("bonsai-ternary-0.1.0.crate", b"wrong-crate-bytes"),
        ])?;
        let missing_lock = zip_fixture(&[
            ("receipt.json", &src_pkg_receipt),
            ("commands.json", &commands),
            ("bonsai-ternary-0.1.0.crate", &crate_bytes),
        ])?;

        for (label, bytes, expect_missing) in [
            ("tampered-crate", bad_crate, false),
            ("missing-lock", missing_lock, true),
        ] {
            let mut pkg_report = ArchiveReceiptVerification::default();
            let mut pkg_consistency = BTreeMap::new();
            inspect_prism_archive_receipts(
                Cursor::new(bytes),
                "source-package-aarch64-pc-windows-msvc-13-2",
                13,
                2,
                REVISION,
                None,
                &mut pkg_consistency,
                &mut pkg_report,
            );
            if expect_missing {
                assert!(
                    !pkg_report.missing.is_empty(),
                    "{label} should record missing Cargo.lock"
                );
            } else {
                assert!(
                    !pkg_report.failures.is_empty(),
                    "{label} should reject tampered crate"
                );
            }
        }

        // Checks, mutations, regression, and codec failure modes are rejected.
        let failed_cmd = serde_json::to_vec(&json!({
            "schema_version": 1,
            "commands": [{
                "source_revision": REVISION,
                "run_id": "13",
                "run_attempt": "2",
                "target": "aarch64-pc-windows-msvc",
                "lane": "correctness-0",
                "exit_code": 101,
                "failure": "Command exited with status 101"
            }]
        }))
        .map_err(|e| e.to_string())?;
        let shard = serde_json::to_vec(&json!({
            "index": 0,
            "count": 4,
            "target": "aarch64-pc-windows-msvc",
            "commands": [],
            "coverage": {}
        }))
        .map_err(|e| e.to_string())?;
        let surviving_mutant = serde_json::to_vec(&json!({
            "SchemaVersion": 1,
            "Success": true,
            "Error": null,
            "Mutants": [{"Name": "ZeroScale", "Test": "guard_zero_scale_boundary", "Compiled": true, "Killed": false}]
        }))
        .map_err(|e| e.to_string())?;
        let stale_regression = serde_json::to_vec(&json!({
            "SchemaVersion": 1,
            "Status": "pass",
            "ProjectRevision": "f".repeat(40),
            "RunId": "13",
            "Cases": [{"Id": "tests/test-gguf.cpp", "Status": "pass"}]
        }))
        .map_err(|e| e.to_string())?;
        let bad_codec_rt = serde_json::to_vec(&json!({
            "SchemaVersion": 1,
            "Commit": REVISION,
            "ArchiveSha256": "d".repeat(64),
            "Files": [{"Name": "llama-server.exe", "Bytes": 128, "Sha256": "e".repeat(64)}]
        }))
        .map_err(|e| e.to_string())?;
        let bad_codec_sup = serde_json::to_vec(&json!({
            "Status": "owned-native-codec-complete",
            "ModelLoaded": false
        }))
        .map_err(|e| e.to_string())?;
        let bad_codec_res = serde_json::to_vec(&json!({
            "Status": "native-fp32-bit-parity-passed",
            "ModelLoaded": false,
            "NativeRuntimeCommit": "f".repeat(40)
        }))
        .map_err(|e| e.to_string())?;

        for (archive_name, zip_bytes) in [
            (
                "prism-checks-aarch64-pc-windows-msvc-correctness-0-13".to_owned(),
                zip_fixture(&[
                    ("command-results.json", &failed_cmd),
                    ("correctness-shard.json", &shard),
                ])?,
            ),
            (
                "prism-mutations-aarch64-pc-windows-msvc-13".to_owned(),
                zip_fixture(&[("mutation-results.json", &surviving_mutant)])?,
            ),
            (
                format!("prism-runtime-regression-{REVISION}-13"),
                zip_fixture(&[("regression.json", &stale_regression)])?,
            ),
            (
                format!("prism-native-codec-{REVISION}-13"),
                zip_fixture(&[
                    ("native/runtime-receipt.json", &bad_codec_rt),
                    ("native/supervision.json", &bad_codec_sup),
                    ("native/result.json", &bad_codec_res),
                ])?,
            ),
        ] {
            let mut r = ArchiveReceiptVerification::default();
            let mut c = BTreeMap::new();
            inspect_prism_archive_receipts(
                Cursor::new(zip_bytes),
                &archive_name,
                13,
                2,
                REVISION,
                None,
                &mut c,
                &mut r,
            );
            assert!(!r.failures.is_empty(), "{archive_name} should fail");
        }
        Ok(())
    }
}
