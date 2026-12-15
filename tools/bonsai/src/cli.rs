//! Native command input, including direct chat options and bounded JSON streams.

use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

const MAX_REQUEST_BYTES: u64 = 16 * 1024 * 1024;
// The experimental probe emits at most 32 MiB; allow its selected rows plus metadata.
const MAX_WEIGHT_PATCH_REQUEST_BYTES: u64 = 48 * 1024 * 1024;
// Legacy scoring permits 24 responses of 1 Mi UTF-16 units, including JSON escapes.
const MAX_QUALIFICATION_REQUEST_BYTES: u64 = 160 * 1024 * 1024;
const MAX_JSON_PARSE_ERROR_BYTES: usize = 256;

fn parse_json(bytes: &[u8]) -> Result<Value, serde_json::Error> {
    serde_json::from_slice(bytes)
}

pub(crate) fn bounded_json_error(error: &serde_json::Error) -> String {
    let category = match error.classify() {
        serde_json::error::Category::Io => "I/O failure",
        serde_json::error::Category::Syntax => "syntax error",
        serde_json::error::Category::Data => "data error",
        serde_json::error::Category::Eof => "unexpected end of input",
    };
    let mut message = format!(
        "Invalid JSON command request ({category} at line {}, column {}).",
        error.line(),
        error.column()
    );
    message.truncate(message.floor_char_boundary(MAX_JSON_PARSE_ERROR_BYTES));
    message
}

fn decode(
    reader: impl Read,
    maximum: u64,
    parse: impl FnOnce(&[u8]) -> Result<Value, serde_json::Error>,
) -> crate::Result<Value> {
    let bytes = crate::bounded_input::read(reader, maximum).map_err(|error| {
        error.into_message(&format!("Command request exceeds {maximum} bytes."))
    })?;
    let request = parse(&bytes).map_err(|error| bounded_json_error(&error))?;
    if !request.is_object() {
        return Err("Command request must be a JSON object.".into());
    }
    Ok(request)
}

fn file_request(
    path: &Path,
    maximum: u64,
    parse: impl FnOnce(&[u8]) -> Result<Value, serde_json::Error>,
) -> crate::Result<Value> {
    if !path.is_absolute() {
        return Err("Request path must be expanded and absolute.".into());
    }
    bonsai_artifacts::validate_external_path(path).map_err(|error| error.to_string())?;
    let file = crate::bounded_input::open_regular_file(path)?;
    if file.metadata().map_err(|error| error.to_string())?.len() > maximum {
        return Err(format!("Command request exceeds {maximum} bytes."));
    }
    decode(file, maximum, parse)
}

/// Reads a command's JSON request object from `--request -`, `--request PATH`, or `--json OBJECT`
/// within the caller-provided byte bound.
///
/// # Errors
/// Rejects malformed options, non-Unicode inline JSON, unsafe paths, or non-object/oversized JSON.
pub fn json_request(arguments: &[OsString], maximum: u64) -> crate::Result<Value> {
    json_request_with(arguments, maximum, parse_json)
}

fn json_request_with(
    arguments: &[OsString],
    maximum: u64,
    parse: impl FnOnce(&[u8]) -> Result<Value, serde_json::Error>,
) -> crate::Result<Value> {
    match arguments {
        [option, source] if option == "--request" && source == "-" => {
            decode(std::io::stdin().lock(), maximum, parse)
        }
        [option, source] if option == "--request" => {
            file_request(Path::new(source), maximum, parse)
        }
        [option, source] if option == "--json" => decode(
            source
                .to_str()
                .ok_or("Inline JSON must be Unicode.")?
                .as_bytes(),
            maximum,
            parse,
        ),
        _ => Err("Use --request ABSOLUTE_JSON_PATH, --request -, or --json JSON_OBJECT.".into()),
    }
}

/// Parses command JSON input from stdin, an expanded absolute file path, or inline JSON.
///
/// # Errors
/// Rejects malformed options, non-Unicode inline JSON, unsafe paths, or oversized/non-object JSON.
pub fn request(command: &str, arguments: &[OsString]) -> crate::Result<Value> {
    if command == "weight-edit-eval"
        && let [name, args @ ..] = arguments
        && name == "prepare-daisyrose"
    {
        return prepare_daisyrose(args);
    }
    if matches!(
        command,
        "calibration-manifest"
            | "teacher-forced-compare"
            | "greedy-trajectory-compare"
            | "sampled-continuation-compare"
    ) {
        return json_request_with(arguments, 1024 * 1024, crate::strict_json::decode);
    }
    if matches!(
        command,
        "cpu-evaluation"
            | "creative-review"
            | "evidence-archive"
            | "lora-diff-audit"
            | "native-reference"
            | "runtime-promotion"
            | "speech-lora"
            | "steering-extract"
            | "weight-edit-eval"
            | "zwz2-screen"
    ) {
        return json_request_with(arguments, MAX_REQUEST_BYTES, crate::strict_json::decode);
    }
    if command == "adapter-stack" {
        if matches!(
            arguments.first().and_then(|arg| arg.to_str()),
            Some("--request" | "--json")
        ) {
            return json_request_with(arguments, MAX_REQUEST_BYTES, crate::strict_json::decode);
        }
        return adapter_stack(arguments);
    }
    if command == "qualification" {
        return json_request_with(
            arguments,
            MAX_QUALIFICATION_REQUEST_BYTES,
            crate::strict_json::decode,
        );
    }
    let maximum = match command {
        "weight-patch" => MAX_WEIGHT_PATCH_REQUEST_BYTES,
        _ => MAX_REQUEST_BYTES,
    };
    json_request(arguments, maximum)
}

fn repository() -> crate::Result<PathBuf> {
    let current = std::env::current_dir().map_err(|error| error.to_string())?;
    current
        .ancestors()
        .find(|path| {
            path.join("tools/bonsai/Cargo.toml").is_file()
                && path.join("config/prism-inference.lock.json").is_file()
        })
        .map(Path::to_owned)
        .ok_or_else(|| "Run chat from a Runner checkout or supply --repository-root PATH.".into())
}

fn chat_options(arguments: &[OsString]) -> crate::Result<Map<String, Value>> {
    let mut request = Map::new();
    let mut extras = Vec::new();
    let mut values = arguments.iter();
    while let Some(option) = values.next() {
        let option = option.to_str().ok_or("Chat options must be Unicode.")?;
        let (key, boolean, numeric) = match option {
            "--data-directory" => ("DataDirectory", false, false),
            "--repository-root" => ("RepositoryRoot", false, false),
            "--working-directory" => ("WorkingDirectory", false, false),
            "--chat-path" => ("ChatPath", false, false),
            "--broker-path" => ("BrokerPath", false, false),
            "--asr-path" => ("AsrPath", false, false),
            "--tts-path" => ("TtsPath", false, false),
            "--tts-quantization" => ("TtsQuantization", false, false),
            "--tts-threads" => ("TtsThreads", false, true),
            "--no-tts-weight-edit" => ("NoTtsWeightEdit", true, false),
            "--tts-weight-edit" => ("TtsWeightEdit", true, false),
            "--no-asr-weight-edit" => ("NoAsrWeightEdit", true, false),
            "--asr-weight-edit" => ("AsrWeightEdit", true, false),
            "--native-row-workers" => ("NativeRowWorkers", false, true),
            "--prompt-reuse" => ("PromptReuse", false, false),
            "--prompt-reuse-checkpoints" => ("PromptReuseCheckpoints", false, true),
            "--prompt-reuse-checkpoint-bytes" => ("PromptReuseCheckpointBytes", false, true),
            "--kv-cache" => ("KvCache", false, false),
            "--cpu-prefill-tokens" => ("CpuPrefillTokens", false, true),
            "--cpu-prefill-gdn" => ("CpuPrefillGdn", false, false),
            "--spec-type" => ("SpecType", false, false),
            "--draft-max" => ("DraftMax", false, true),
            "--cpu-family" => ("CpuFamily", false, false),
            "--placement" => ("Placement", false, false),
            "--hexagon-poll-ms" => ("HexagonPollMs", false, true),
            "--graphics-backend" => ("GraphicsBackend", false, false),
            "--frontend-port" => ("FrontendPort", false, true),
            "--backend-port" => ("BackendPort", false, true),
            "--canary-port" => ("CanaryPort", false, true),
            "--tts-port" => ("TtsPort", false, true),
            "--canary-key-file" => ("CanaryKeyFile", false, false),
            "--tts-key-file" => ("TtsKeyFile", false, false),
            "--native-engine" => ("NativeEngine", true, false),
            "--publisher-engine" => return Err(crate::chat_launch::PUBLISHER_ENGINE_RETIRED.into()),
            "--require-broker-pipe" => ("RequireBrokerPipe", true, false),
            "--nariq" => ("NariqVariant", false, false),
            "--bonsai-2-5" => ("Bonsai25Variant", false, false),
            "--daisyrose-lora" => ("DaisyRoseLora", false, false),
            "--no-daisyrose-lora" => ("NoDaisyRoseLora", true, false),
            "--extra-lora" => ("ExtraLoras", false, false),
            "--compacted-ffn-plan" => ("CompactedFfnPlan", false, false),
            "--ffn-compensation" => ("FfnCompensation", false, false),
            "--residual-direction" => ("ResidualDirection", false, false),
            "--no-residual-direction" => ("NoResidualDirection", true, false),
            "--no-mmproj" => ("NoMmproj", true, false),
            "--vision-projector" => ("VisionProjector", false, false),
            "--no-tts" => ("NoTts", true, false),
            "--no-speech-models" => ("NoSpeechModels", true, false),
            "--speech-models-only" => ("SpeechModelsOnly", true, false),
            "--force-build" => ("ForceBuild", true, false),
            _ => return Err(format!("Unknown chat option: {option}")),
        };
        let value = if boolean {
            Value::Bool(true)
        } else {
            let text = values
                .next()
                .and_then(|value| value.to_str())
                .ok_or_else(|| format!("Missing Unicode value for {option}."))?;
            if numeric {
                Value::from(
                    text.parse::<u64>()
                        .map_err(|_| format!("{option} requires an unsigned integer."))?,
                )
            } else {
                Value::from(text)
            }
        };
        if key == "ExtraLoras" {
            if extras.len() >= bonsai_cpu_policy::chat_startup::MAX_EXTRA_LORAS {
                return Err("At most three --extra-lora paths are supported.".into());
            }
            extras.push(value);
        } else if request.insert(key.into(), value).is_some() {
            return Err(format!("Repeated or conflicting chat option: {option}"));
        }
    }
    if !extras.is_empty() {
        request.insert("ExtraLoras".into(), Value::Array(extras));
    }
    if request.contains_key("NariqVariant") && request.contains_key("Bonsai25Variant") {
        return Err(
            "Weight selection flags (`--nariq`, `--bonsai-2-5`) are mutually exclusive.".into(),
        );
    }
    if request.contains_key("NoMmproj") && request.contains_key("VisionProjector") {
        return Err("`--no-mmproj` cannot be combined with `--vision-projector`.".into());
    }
    Ok(request)
}

/// Builds the native launch request from human-facing command-line options.
///
/// # Errors
/// Rejects unknown, repeated or incomplete options and unavailable default paths.
/// Launch policy validates the complete request before starting an application.
pub fn chat(arguments: &[OsString]) -> crate::Result<Value> {
    let mut request = chat_options(arguments)?;
    if !request.contains_key("RepositoryRoot") {
        request.insert(
            "RepositoryRoot".into(),
            serde_json::to_value(repository()?).map_err(|error| error.to_string())?,
        );
    }
    if !request.contains_key("DataDirectory") {
        let data = crate::data_dir::default_data_directory()
            .map_err(|_| "Supply --data-directory or set LOCALAPPDATA.".to_owned())?;
        request.insert(
            "DataDirectory".into(),
            serde_json::to_value(data).map_err(|error| error.to_string())?,
        );
    }
    Ok(Value::Object(request))
}

/// Builds a verified installed-package launch without a source checkout.
///
/// # Errors
/// Rejects source-build/executable overrides, malformed options and missing paths.
pub fn installed_chat(arguments: &[OsString]) -> crate::Result<Value> {
    let (installation, arguments) = match arguments {
        [option, directory, rest @ ..] if option == "--installation-directory" => {
            (PathBuf::from(directory), rest)
        }
        _ => {
            let executable = std::env::current_exe().map_err(|error| error.to_string())?;
            let directory = executable
                .parent()
                .and_then(Path::parent)
                .ok_or("Missing installed maintenance executable directory.")?;
            (directory.to_path_buf(), arguments)
        }
    };
    if !installation.is_absolute() {
        return Err("Installation directory must be expanded and absolute.".into());
    }
    let options = installed_chat_options(arguments)?;
    Ok(serde_json::json!({
        "operation": "start", "installationDirectory": installation, "options": options
    }))
}

pub(crate) fn installed_chat_options(arguments: &[OsString]) -> crate::Result<Value> {
    let mut options = chat_options(arguments)?;
    crate::chat_package::check_launch_option_names(&options)?;
    if !options.contains_key("DataDirectory") {
        let data = crate::data_dir::default_data_directory()
            .map_err(|_| "Supply --data-directory or set LOCALAPPDATA.".to_owned())?;
        options.insert(
            "DataDirectory".into(),
            serde_json::to_value(data).map_err(|error| error.to_string())?,
        );
    }
    Ok(Value::Object(options))
}

fn take_unicode_value<'a>(
    flag: &str,
    iter: &mut std::iter::Peekable<std::slice::Iter<'a, OsString>>,
) -> crate::Result<&'a str> {
    iter.next()
        .and_then(|v| v.to_str())
        .filter(|s| !s.starts_with("--"))
        .ok_or_else(|| format!("Missing value for {flag}."))
}

fn take_unicode_list<'a>(
    flag: &str,
    iter: &mut std::iter::Peekable<std::slice::Iter<'a, OsString>>,
    dst: &mut Vec<String>,
) -> crate::Result<()> {
    let first = take_unicode_value(flag, iter)?;
    dst.push(first.to_owned());
    while let Some(next) = iter.peek().and_then(|v| v.to_str()) {
        if next.starts_with("--") {
            break;
        }
        let item = iter
            .next()
            .and_then(|v| v.to_str())
            .ok_or_else(|| format!("{flag} arguments must be Unicode."))?;
        dst.push(item.to_owned());
    }
    Ok(())
}

fn prepare_daisyrose(arguments: &[OsString]) -> crate::Result<Value> {
    let mut request = Map::new();
    request.insert("operation".into(), "prepare-daisyrose".into());
    let mut iter = arguments.iter().peekable();
    while let Some(option) = iter.next() {
        let flag = option
            .to_str()
            .ok_or("Expected Unicode DaisyRose options.")?;
        let (key, value) = match flag {
            "--data" => (
                "dataDirectory",
                Value::from(take_unicode_value(flag, &mut iter)?),
            ),
            "--parent" => (
                "adapterPath",
                Value::from(take_unicode_value(flag, &mut iter)?),
            ),
            "--output" => (
                "outputPath",
                Value::from(take_unicode_value(flag, &mut iter)?),
            ),
            "--no-activate" => ("noActivate", Value::Bool(true)),
            "--replace-existing" => ("replaceExisting", Value::Bool(true)),
            "--edit-config" | "--reallocate-config" => {
                let key = if flag == "--edit-config" {
                    "editConfig"
                } else {
                    "reallocateConfig"
                };
                let raw = take_unicode_value(flag, &mut iter)?;
                (
                    key,
                    decode(
                        raw.as_bytes(),
                        MAX_REQUEST_BYTES,
                        crate::strict_json::decode,
                    )?,
                )
            }
            _ => return Err(format!("Unknown prepare-daisyrose option {flag}.")),
        };
        if request.insert(key.into(), value).is_some() {
            return Err(format!("Repeated prepare-daisyrose option {flag}."));
        }
    }
    if !request.contains_key("outputPath") {
        return Err("prepare-daisyrose requires --output with a fresh absolute GGUF path.".into());
    }
    if request.contains_key("noActivate") && request.contains_key("replaceExisting")
        || request.contains_key("editConfig") && request.contains_key("reallocateConfig")
    {
        return Err("Conflicting prepare-daisyrose options.".into());
    }
    Ok(Value::Object(request))
}

/// Parses adapter inspection, planning and local activation commands into a
/// typed JSON request object.
///
/// # Errors
/// Rejects missing subcommands, non-Unicode arguments, unknown/duplicate flags, invalid numeric
/// strength values, and missing required options.
pub fn adapter_stack(arguments: &[OsString]) -> crate::Result<Value> {
    let Some((subcommand, rest)) = arguments.split_first() else {
        return Err("Use adapter-stack audit, orthogonalize, plan, activate or deactivate.".into());
    };
    let subcommand = subcommand
        .to_str()
        .ok_or("adapter-stack subcommand must be Unicode.")?;
    let mut iter = rest.iter().peekable();
    let mut request = Map::new();

    match subcommand {
        "audit" => {
            request.insert("operation".into(), Value::String("audit".into()));
            let mut adapters = Vec::new();
            let mut json_flag = false;
            while let Some(arg) = iter.next() {
                let flag = arg
                    .to_str()
                    .ok_or("adapter-stack audit options must be Unicode.")?;
                match flag {
                    "--adapter" => take_unicode_list(flag, &mut iter, &mut adapters)?,
                    "--json" => {
                        if json_flag {
                            return Err("Repeated --json flag in adapter-stack audit.".into());
                        }
                        json_flag = true;
                    }
                    other => {
                        return Err(format!("Unknown adapter-stack audit option: {other}"));
                    }
                }
            }
            if !(1..=4).contains(&adapters.len()) {
                return Err(format!(
                    "adapter-stack audit requires 1..=4 --adapter paths, got {}.",
                    adapters.len()
                ));
            }
            request.insert(
                "adapters".into(),
                Value::Array(adapters.into_iter().map(Value::String).collect()),
            );
            if json_flag {
                request.insert("json".into(), Value::Bool(true));
            }
        }
        "orthogonalize" => {
            request.insert("operation".into(), Value::String("orthogonalize".into()));
            let mut primary: Option<String> = None;
            let mut secondary: Option<String> = None;
            let mut output: Option<String> = None;
            let mut strength: Option<f64> = None;
            let mut json_flag = false;
            while let Some(arg) = iter.next() {
                let flag = arg
                    .to_str()
                    .ok_or("adapter-stack orthogonalize options must be Unicode.")?;
                match flag {
                    "--primary" => {
                        if primary.is_some() {
                            return Err("Repeated --primary option.".into());
                        }
                        primary = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--secondary" => {
                        if secondary.is_some() {
                            return Err("Repeated --secondary option.".into());
                        }
                        secondary = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--output" => {
                        if output.is_some() {
                            return Err("Repeated --output option.".into());
                        }
                        output = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--strength" => {
                        if strength.is_some() {
                            return Err("Repeated --strength option.".into());
                        }
                        let raw = take_unicode_value(flag, &mut iter)?;
                        let parsed = raw.parse::<f64>().map_err(|_| {
                            format!("--strength must be a finite number in 0..=1, got '{raw}'.")
                        })?;
                        if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
                            return Err(format!(
                                "--strength must be finite and in 0.0..=1.0, got {parsed}."
                            ));
                        }
                        strength = Some(parsed);
                    }
                    "--json" => {
                        if json_flag {
                            return Err("Repeated --json flag.".into());
                        }
                        json_flag = true;
                    }
                    other => {
                        return Err(format!(
                            "Unknown adapter-stack orthogonalize option: {other}"
                        ));
                    }
                }
            }
            request.insert(
                "primaryPath".into(),
                Value::String(
                    primary.ok_or("adapter-stack orthogonalize requires --primary <gguf>.")?,
                ),
            );
            request.insert(
                "secondaryPath".into(),
                Value::String(
                    secondary.ok_or("adapter-stack orthogonalize requires --secondary <gguf>.")?,
                ),
            );
            request.insert(
                "outputPath".into(),
                Value::String(
                    output.ok_or("adapter-stack orthogonalize requires --output <gguf>.")?,
                ),
            );
            if let Some(s) = strength {
                request.insert("strength".into(), Value::from(s));
            }
            if json_flag {
                request.insert("json".into(), Value::Bool(true));
            }
        }
        "plan" | "activate" | "deactivate" => {
            request.insert("operation".into(), Value::String(subcommand.into()));
            let mut data_dir: Option<String> = None;
            let mut primary: Option<String> = None;
            let mut extra = Vec::new();
            let mut compacted_ffn: Option<String> = None;
            let mut ffn_compensation: Option<String> = None;
            let mut steering: Option<String> = None;
            let mut json_flag = false;
            while let Some(arg) = iter.next() {
                let flag = arg.to_str().ok_or("Use Unicode for stack options.")?;
                let common = matches!(flag, "--data" | "--bonsai-2-5" | "--json");
                if subcommand == "deactivate" && !common {
                    return Err("Use only --data, --bonsai-2-5 and --json to deactivate.".into());
                }
                match flag {
                    "--data" => {
                        if data_dir.is_some() {
                            return Err("Repeated --data option.".into());
                        }
                        data_dir = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--bonsai-2-5" | "--primary-scale-bits" => {
                        let key = if flag == "--bonsai-2-5" {
                            "bonsai25Variant"
                        } else {
                            "primaryScaleBits"
                        };
                        let value = take_unicode_value(flag, &mut iter)?;
                        if request.insert(key.into(), Value::from(value)).is_some() {
                            return Err(format!("Repeated {flag} option."));
                        }
                    }
                    "--primary" => {
                        if primary.is_some() {
                            return Err("Repeated --primary option.".into());
                        }
                        primary = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--extra" => take_unicode_list(flag, &mut iter, &mut extra)?,
                    "--compacted-ffn" => {
                        if compacted_ffn.is_some() {
                            return Err("Repeated --compacted-ffn option.".into());
                        }
                        compacted_ffn = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--ffn-compensation" => {
                        if ffn_compensation.is_some() {
                            return Err("Repeated --ffn-compensation option.".into());
                        }
                        ffn_compensation = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--steering" => {
                        if steering.is_some() {
                            return Err("Repeated --steering option.".into());
                        }
                        steering = Some(take_unicode_value(flag, &mut iter)?.to_owned());
                    }
                    "--json" => {
                        if json_flag {
                            return Err("Repeated --json flag.".into());
                        }
                        json_flag = true;
                    }
                    other => {
                        return Err(format!(
                            "Unknown adapter-stack {subcommand} option: {other}"
                        ));
                    }
                }
            }
            request.insert(
                "dataDirectory".into(),
                Value::String(data_dir.ok_or("Specify the chat data directory with --data.")?),
            );
            if let Some(p) = primary {
                request.insert("primaryPath".into(), Value::String(p));
            }
            if !extra.is_empty() {
                request.insert(
                    "extraPaths".into(),
                    Value::Array(extra.into_iter().map(Value::String).collect()),
                );
            }
            if let Some(c) = compacted_ffn {
                request.insert("compactedFfnPath".into(), Value::String(c));
            }
            if let Some(f) = ffn_compensation {
                request.insert("ffnCompensationPath".into(), Value::String(f));
            }
            if let Some(s) = steering {
                request.insert("steeringPath".into(), Value::String(s));
            }
            if json_flag {
                request.insert("json".into(), Value::Bool(true));
            }
        }
        other => {
            return Err(format!(
                "Unknown adapter-stack subcommand '{other}'; expected audit, orthogonalize, plan, activate or deactivate."
            ));
        }
    }

    Ok(Value::Object(request))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_edit_flags_reach_source_and_installed_chat_in_slot_order() -> crate::Result<()> {
        let root = std::env::temp_dir().join("Edited model");
        let mut args = vec![
            "--data-directory".into(),
            root.clone().into_os_string(),
            "--no-daisyrose-lora".into(),
            "--compacted-ffn-plan".into(),
            root.join("plan.json").into_os_string(),
            "--ffn-compensation".into(),
            root.join("recovery.json").into_os_string(),
            "--residual-direction".into(),
            root.join("style.sb2str02").into_os_string(),
        ];
        let extras = ["b.gguf", "c.gguf", "a.gguf"].map(|name| root.join(name));
        for path in &extras {
            args.extend(["--extra-lora".into(), path.clone().into_os_string()]);
        }
        let source = Value::Object(chat_options(&args)?);
        assert_eq!(installed_chat_options(&args)?, source);
        assert_eq!(source["ExtraLoras"], serde_json::json!(extras));
        assert_eq!(source["NoDaisyRoseLora"], true);
        assert_eq!(
            source["CompactedFfnPlan"],
            serde_json::json!(root.join("plan.json"))
        );
        assert_eq!(
            source["FfnCompensation"],
            serde_json::json!(root.join("recovery.json"))
        );
        assert_eq!(
            source["ResidualDirection"],
            serde_json::json!(root.join("style.sb2str02"))
        );
        for flag in ["--extra-lora", "--compacted-ffn-plan", "--ffn-compensation"] {
            assert!(chat_options(&[flag.into()]).is_err());
            let mut bad = args.clone();
            bad.extend([flag.into(), root.join("other").into_os_string()]);
            assert!(installed_chat_options(&bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn installed_chat_preserves_options_and_rejects_source_overrides() -> crate::Result<()> {
        let root = std::env::temp_dir().join("Bonsai installed package");
        let prefix = vec![
            "--installation-directory".into(),
            root.clone().into_os_string(),
            "--data-directory".into(),
            root.join("user data").into_os_string(),
        ];
        let mut arguments = prefix.clone();
        arguments.extend([
            "--no-speech-models".into(),
            "--no-mmproj".into(),
            "--no-daisyrose-lora".into(),
            "--native-engine".into(),
        ]);
        let request = installed_chat(&arguments)?;
        assert_eq!(request["operation"], "start");
        assert_eq!(request["installationDirectory"], serde_json::json!(root));
        assert_eq!(request["options"]["NativeEngine"], true);
        assert_eq!(request["options"]["NoMmproj"], true);
        assert_eq!(request["options"]["NoDaisyRoseLora"], true);
        assert_eq!(request["options"]["NoSpeechModels"], true);
        for (flag, key) in [
            ("--asr-weight-edit", "AsrWeightEdit"),
            ("--no-asr-weight-edit", "NoAsrWeightEdit"),
            ("--tts-weight-edit", "TtsWeightEdit"),
            ("--no-tts-weight-edit", "NoTtsWeightEdit"),
        ] {
            let mut speech = prefix.clone();
            speech.push(flag.into());
            assert_eq!(installed_chat(&speech)?["options"][key], true);
            speech.push(flag.into());
            assert!(installed_chat(&speech).is_err());
        }
        let adapter = root.join("user data/adapters/daisyrose.gguf");
        let mut explicit = prefix.clone();
        explicit.extend(["--daisyrose-lora".into(), adapter.clone().into_os_string()]);
        assert_eq!(
            installed_chat(&explicit)?["options"]["DaisyRoseLora"],
            serde_json::json!(adapter)
        );
        assert_eq!(
            chat_options(&["--no-residual-direction".into()])?["NoResidualDirection"],
            true
        );
        assert_eq!(
            chat_options(&[
                "--residual-direction".into(),
                root.join("refusal_dir_fp32.bin").into_os_string()
            ])?["ResidualDirection"],
            serde_json::json!(root.join("refusal_dir_fp32.bin"))
        );
        assert!(
            chat_options(&[
                "--no-residual-direction".into(),
                "--no-residual-direction".into()
            ])
            .is_err()
        );
        assert!(chat_options(&["--residual-direction".into()]).is_err());
        for forbidden in ["--repository-root", "--chat-path", "--broker-path"] {
            let mut arguments = prefix.clone();
            arguments.extend([forbidden.into(), root.clone().into_os_string()]);
            assert!(installed_chat(&arguments).is_err());
        }
        let mut arguments = prefix;
        arguments.push("--force-build".into());
        assert!(installed_chat(&arguments).is_err());
        assert!(installed_chat(&["--installation-directory".into(), "relative".into()]).is_err());
        assert_eq!(
            Value::Object(chat_options(&[
                "--require-broker-pipe".into(),
                "--prompt-reuse".into(),
                "prompt-end-and-latest".into(),
                "--prompt-reuse-checkpoints".into(),
                "4".into(),
                "--prompt-reuse-checkpoint-bytes".into(),
                "134217728".into(),
                "--kv-cache".into(),
                "f16".into(),
                "--cpu-prefill-tokens".into(),
                "16".into(),
                "--cpu-prefill-gdn".into(),
                "wy-f32".into(),
                "--spec-type".into(),
                "suffix".into(),
                "--draft-max".into(),
                "4".into(),
                "--cpu-family".into(),
                "x2".into(),
            ])?),
            serde_json::json!({
                "RequireBrokerPipe": true,
                "PromptReuse": "prompt-end-and-latest",
                "PromptReuseCheckpoints": 4,
                "PromptReuseCheckpointBytes": 134_217_728,
                "KvCache": "f16",
                "CpuPrefillTokens": 16,
                "CpuPrefillGdn": "wy-f32",
                "SpecType": "suffix",
                "DraftMax": 4,
                "CpuFamily": "x2",
            })
        );
        let installed_branch = installed_chat(&[
            "--installation-directory".into(),
            std::env::temp_dir()
                .join("Bonsai installed branch")
                .into_os_string(),
            "--require-broker-pipe".into(),
            "--prompt-reuse".into(),
            "prompt-end-and-latest".into(),
            "--prompt-reuse-checkpoints".into(),
            "4".into(),
            "--cpu-prefill-tokens".into(),
            "16".into(),
            "--spec-type".into(),
            "suffix".into(),
            "--draft-max".into(),
            "4".into(),
            "--cpu-family".into(),
            "x1".into(),
        ])?;
        assert_eq!(installed_branch["options"]["RequireBrokerPipe"], true);
        assert_eq!(installed_branch["options"]["CpuPrefillTokens"], 16);
        assert_eq!(installed_branch["options"]["DraftMax"], 4);
        assert_eq!(installed_branch["options"]["CpuFamily"], "x1");
        Ok(())
    }

    #[test]
    fn bounded_input_rejects_nonobjects_truncation_and_overflow() -> crate::Result<()> {
        assert_eq!(decode(&b"{\"a\":1}"[..], 7, parse_json)?["a"], 1);
        for bytes in [&b"[]"[..], b"null", b"{", b"{} trailing", b"{}       "] {
            assert!(decode(bytes, 8, parse_json).is_err());
        }
        assert!(decode(&b"{}"[..], 1, parse_json).is_err());

        let secret_payload = br#"{"token":"SUPER_SECRET_SCALAR_VALUE_DO_NOT_ECHO" bad"#;
        let error = decode(&secret_payload[..], 1024, parse_json)
            .err()
            .ok_or("Expected malformed JSON error.")?;
        assert!(error.len() <= MAX_JSON_PARSE_ERROR_BYTES);
        assert!(!error.contains("SUPER_SECRET_SCALAR_VALUE_DO_NOT_ECHO"));
        assert!(error.contains("line 1"));
        Ok(())
    }

    #[test]
    fn zwz2_cli_rejects_duplicate_discovery_pins() {
        let duplicate = r#"{"schemaVersion":2,"operation":"compare","discovery":{"receiptSha256":"one","receiptSha256":"two"}}"#;
        assert!(request("zwz2-screen", &["--json".into(), duplicate.into()]).is_err());
    }

    #[test]
    fn native_reference_cli_rejects_duplicate_replay_pins() -> crate::Result<()> {
        let valid = r#"{"operation":"public-replay","expectedReportSha256":"pin"}"#;
        assert_eq!(
            request("native-reference", &["--json".into(), valid.into()])?["expectedReportSha256"],
            "pin"
        );
        let duplicate = r#"{"operation":"public-replay","expectedReportSha256":"pin","expected\u0052eportSha256":"other"}"#;
        assert!(request("native-reference", &["--json".into(), duplicate.into()]).is_err());
        Ok(())
    }

    #[test]
    fn cpu_evaluation_cli_rejects_duplicate_replay_pins() -> crate::Result<()> {
        let valid = r#"{"operation":"evaluate-source-comparison","ownerSha256":"pin"}"#;
        assert_eq!(
            request("cpu-evaluation", &["--json".into(), valid.into()])?["ownerSha256"],
            "pin"
        );
        let duplicate = r#"{"operation":"evaluate-source-comparison","ownerSha256":"pin","owner\u0053ha256":"other"}"#;
        assert!(request("cpu-evaluation", &["--json".into(), duplicate.into()]).is_err());
        Ok(())
    }

    #[test]
    fn prepare_daisyrose_cli_selects_frozen_or_custom_recipe_unambiguously() -> crate::Result<()> {
        let parse = |args: &[&str]| {
            let mut words = vec![
                OsString::from("prepare-daisyrose"),
                "--output".into(),
                "new.gguf".into(),
            ];
            words.extend(args.iter().copied().map(OsString::from));
            request("weight-edit-eval", &words)
        };
        assert_eq!(
            parse(&[])?,
            serde_json::json!({"operation":"prepare-daisyrose","outputPath":"new.gguf"})
        );
        let config = r#"{"siteGains":{"blk.0.ffn_down.weight":1.5}}"#;
        let custom = parse(&[
            "--edit-config",
            config,
            "--no-activate",
            "--parent",
            "test file.gguf",
        ])?;
        assert_eq!(
            custom["editConfig"]["siteGains"]["blk.0.ffn_down.weight"],
            1.5
        );
        assert_eq!(custom["noActivate"], true);
        assert_eq!(custom["adapterPath"], "test file.gguf");
        assert!(parse(&["--no-activate", "--replace-existing"]).is_err());
        assert!(parse(&["--edit-config", config, "--reallocate-config", "{}"]).is_err());
        assert!(parse(&["--edit-config", r#"{"siteGains":{},"siteGains":{}}"#]).is_err());
        assert!(parse(&["--output", "other.gguf"]).is_err());
        assert!(parse(&["--data"]).is_err());
        Ok(())
    }

    #[test]
    fn lora_diff_audit_cli_rejects_ambiguous_weight_edit_evidence() -> crate::Result<()> {
        let valid = r#"{"operation":"dr-g2-apply-reviews","drG2ApplyConfig":{"inputPins":{"evidenceSha256":"pin"}}}"#;
        assert_eq!(
            request("lora-diff-audit", &["--json".into(), valid.into()])?["drG2ApplyConfig"]["inputPins"]
                ["evidenceSha256"],
            "pin"
        );
        let duplicate = r#"{"operation":"dr-g2-apply-reviews","drG2ApplyConfig":{"inputPins":{"evidenceSha256":"pin","evidence\u0053ha256":"other"}}}"#;
        assert!(request("lora-diff-audit", &["--json".into(), duplicate.into()]).is_err());
        Ok(())
    }

    #[test]
    fn chat_options_preserve_types_and_reject_ambiguous_input() -> crate::Result<()> {
        let options = chat_options(&[
            "--native-engine".into(),
            "--native-row-workers".into(),
            "4".into(),
            "--cpu-prefill-tokens".into(),
            "16".into(),
            "--data-directory".into(),
            "C:\\Data with spaces".into(),
        ])?;
        assert_eq!(options["NativeEngine"], true);
        assert_eq!(options["NativeRowWorkers"], 4);
        assert_eq!(options["CpuPrefillTokens"], 16);
        assert_eq!(options["DataDirectory"], "C:\\Data with spaces");
        for arguments in [
            vec!["--no-tts", "--no-tts"],
            vec!["--native-row-workers", "-1"],
            vec!["--data-directory"],
            vec!["--typo"],
            vec!["--no-tts", "false"],
        ] {
            assert!(
                chat_options(&arguments.into_iter().map(Into::into).collect::<Vec<_>>()).is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn legacy_swift_and_orca_cli_flags_are_rejected() -> crate::Result<()> {
        for flag in [
            "--use-original-pq2",
            "--use-repacked-ptq1",
            "--use-abliterate-lora",
            "--no-abliterate-lora",
        ] {
            assert!(chat_options(&[flag.into()]).is_err());
        }
        Ok(())
    }

    #[test]
    fn graphics_backend_option_preserves_explicit_selection_and_rejects_duplicates()
    -> crate::Result<()> {
        assert!(chat_options(&[])?.get("GraphicsBackend").is_none());
        for backend in ["dx12", "vulkan", "gl"] {
            assert_eq!(
                chat_options(&["--graphics-backend".into(), backend.into()])?["GraphicsBackend"],
                backend
            );
        }
        for arguments in [
            vec!["--graphics-backend"],
            vec!["--graphics-backend", "dx12", "--graphics-backend", "vulkan"],
        ] {
            assert!(
                chat_options(&arguments.into_iter().map(Into::into).collect::<Vec<_>>()).is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn placement_option_survives_source_and_installed_restart_parsing() -> crate::Result<()> {
        assert!(chat_options(&[])?.get("Placement").is_none());
        let root = std::env::temp_dir().join("Bonsai placement package");
        for placement in ["auto", "cpu"] {
            let selection = ["--placement".into(), placement.into()];
            assert_eq!(chat_options(&selection)?["Placement"], placement);
            let mut arguments = vec![
                "--installation-directory".into(),
                root.clone().into_os_string(),
                "--data-directory".into(),
                root.join("data").into_os_string(),
            ];
            arguments.extend(selection);
            assert_eq!(
                installed_chat(&arguments)?["options"]["Placement"],
                placement
            );
        }
        for arguments in [
            vec!["--placement"],
            vec!["--placement", "auto", "--placement", "cpu"],
            vec!["--placement", "cpu", "--placement", "cpu"],
        ] {
            assert!(
                chat_options(&arguments.into_iter().map(Into::into).collect::<Vec<_>>()).is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn portable_cpu_recovery_options_preserve_the_existing_data_directory() -> crate::Result<()> {
        let data = std::env::temp_dir().join("Bonsai existing data");
        let options = installed_chat_options(&[
            "--bonsai-2-5".into(),
            "pq2".into(),
            "--placement".into(),
            "cpu".into(),
            "--no-daisyrose-lora".into(),
            "--no-residual-direction".into(),
            "--data-directory".into(),
            data.clone().into_os_string(),
        ])?;
        assert_eq!(
            options,
            serde_json::json!({
                "Bonsai25Variant": "pq2",
                "Placement": "cpu",
                "NoDaisyRoseLora": true,
                "NoResidualDirection": true,
                "DataDirectory": data
            })
        );
        Ok(())
    }

    #[test]
    fn engine_options_reject_retired_publisher_and_preserve_explicit_native_selection()
    -> crate::Result<()> {
        assert!(chat_options(&[])?.get("NativeEngine").is_none());
        assert_eq!(
            chat_options(&["--publisher-engine".into()]),
            Err(crate::chat_launch::PUBLISHER_ENGINE_RETIRED.into())
        );
        assert_eq!(
            chat_options(&["--native-engine".into()])?["NativeEngine"],
            true
        );
        let daisy = std::env::temp_dir().join("daisyrose-cli.gguf");
        assert_eq!(
            chat_options(&["--daisyrose-lora".into(), daisy.clone().into()])?["DaisyRoseLora"],
            serde_json::to_value(&daisy).map_err(|e| e.to_string())?
        );
        assert_eq!(
            chat_options(&["--no-daisyrose-lora".into()])?["NoDaisyRoseLora"],
            true
        );
        assert!(
            chat_options(&["--no-daisyrose-lora".into(), "--no-daisyrose-lora".into()]).is_err()
        );
        assert!(chat_options(&["--daisyrose-lora".into()]).is_err());
        assert!(
            chat_options(&[
                "--daisyrose-lora".into(),
                daisy.clone().into(),
                "--daisyrose-lora".into(),
                daisy.into()
            ])
            .is_err()
        );
        for first in ["--native-engine", "--publisher-engine"] {
            for second in ["--native-engine", "--publisher-engine"] {
                assert!(chat_options(&[first.into(), second.into()]).is_err());
            }
        }
        for variant in ["2.5bpw", "3.0bpw", "2.0bpw"] {
            assert_eq!(
                chat_options(&["--nariq".into(), variant.into()])?["NariqVariant"],
                variant
            );
        }
        for conflict in [
            vec!["--nariq", "2.5bpw", "--nariq", "3.0bpw"],
            vec!["--bonsai-2-5", "pq2", "--nariq", "2.5bpw"],
            vec!["--bonsai-2-5", "pq2", "--bonsai-2-5", "ptq1"],
        ] {
            assert!(
                chat_options(&conflict.into_iter().map(Into::into).collect::<Vec<_>>()).is_err()
            );
        }
        for variant in ["pq2", "ptq1"] {
            assert_eq!(
                chat_options(&["--bonsai-2-5".into(), variant.into()])?["Bonsai25Variant"],
                variant
            );
        }
        Ok(())
    }

    #[test]
    fn vision_projector_option_preserves_selection_and_rejects_conflicts() -> crate::Result<()> {
        assert!(chat_options(&[])?.get("VisionProjector").is_none());
        let root = std::env::temp_dir().join("Bonsai vision projector package");
        for projector in ["bonsai", "zwz2"] {
            let selection = ["--vision-projector".into(), projector.into()];
            assert_eq!(chat_options(&selection)?["VisionProjector"], projector);
            let mut arguments = vec![
                "--installation-directory".into(),
                root.clone().into_os_string(),
                "--data-directory".into(),
                root.join("data").into_os_string(),
            ];
            arguments.extend(selection);
            assert_eq!(
                installed_chat(&arguments)?["options"]["VisionProjector"],
                projector
            );
        }
        for arguments in [
            vec!["--vision-projector"],
            vec!["--vision-projector", "bonsai", "--vision-projector", "zwz2"],
            vec!["--no-mmproj", "--vision-projector", "zwz2"],
            vec!["--vision-projector", "bonsai", "--no-mmproj"],
        ] {
            assert!(
                chat_options(&arguments.into_iter().map(Into::into).collect::<Vec<_>>()).is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn file_request_rejects_traversal_directories_git_paths_and_oversized_files()
    -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-CliRequest")?;
        let valid = scratch.join("request.json");
        std::fs::write(&valid, b"{\"ok\":true}").map_err(|error| error.to_string())?;
        assert_eq!(file_request(&valid, 64, parse_json)?["ok"], true);
        assert!(file_request(&valid, 4, parse_json).is_err());
        assert!(file_request(Path::new("relative.json"), 64, parse_json).is_err());
        assert!(file_request(&scratch.join("..\\request.json"), 64, parse_json).is_err());
        assert!(file_request(scratch.path(), 64, parse_json).is_err());
        let repo = scratch.join("repo");
        std::fs::create_dir(&repo).map_err(|error| error.to_string())?;
        std::fs::create_dir(repo.join(".git")).map_err(|error| error.to_string())?;
        let inside_git = repo.join("request.json");
        std::fs::write(&inside_git, b"{}").map_err(|error| error.to_string())?;
        assert!(file_request(&inside_git, 64, parse_json).is_err());
        Ok(())
    }

    #[test]
    fn default_data_directory_uses_snapdragon_bonsai_when_omitted() -> crate::Result<()> {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            let expected = serde_json::to_value(
                PathBuf::from(local_app_data).join(crate::data_dir::DEFAULT_DIR_NAME),
            )
            .map_err(|error| error.to_string())?;
            let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(Path::parent)
                .ok_or("Missing repository root.")?;
            let chat_request = chat(&[
                "--repository-root".into(),
                repo_root.as_os_str().to_os_string(),
            ])?;
            assert_eq!(chat_request["DataDirectory"], expected);
            let installed_root = std::env::temp_dir().join("Bonsai default installed dir");
            let installed_request =
                installed_chat(&["--installation-directory".into(), installed_root.into()])?;
            assert_eq!(installed_request["options"]["DataDirectory"], expected);
        }
        Ok(())
    }

    #[test]
    fn adapter_stack_cli_parses_audit_orthogonalize_and_plan_flags() -> crate::Result<()> {
        let audit_req = request(
            "adapter-stack",
            &[
                "audit".into(),
                "--adapter".into(),
                "C:\\a.gguf".into(),
                "C:\\b.gguf".into(),
                "--json".into(),
            ],
        )?;
        assert_eq!(audit_req["operation"], "audit");
        assert_eq!(
            audit_req["adapters"],
            serde_json::json!(["C:\\a.gguf", "C:\\b.gguf"])
        );
        assert_eq!(audit_req["json"], true);

        let ortho_req = request(
            "adapter-stack",
            &[
                "orthogonalize".into(),
                "--primary".into(),
                "C:\\p.gguf".into(),
                "--secondary".into(),
                "C:\\s.gguf".into(),
                "--output".into(),
                "C:\\o.gguf".into(),
                "--strength".into(),
                "0.75".into(),
            ],
        )?;
        assert_eq!(ortho_req["operation"], "orthogonalize");
        assert_eq!(ortho_req["strength"], 0.75);

        let plan_req = request(
            "adapter-stack",
            &[
                "plan".into(),
                "--data".into(),
                "C:\\data".into(),
                "--primary".into(),
                "C:\\p.gguf".into(),
                "--extra".into(),
                "C:\\e1.gguf".into(),
                "--extra".into(),
                "C:\\e2.gguf".into(),
                "--compacted-ffn".into(),
                "C:\\ffn.json".into(),
                "--ffn-compensation".into(),
                "C:\\comp.json".into(),
                "--steering".into(),
                "C:\\steer.bin".into(),
                "--json".into(),
            ],
        )?;
        assert_eq!(plan_req["operation"], "plan");
        assert_eq!(
            plan_req["extraPaths"],
            serde_json::json!(["C:\\e1.gguf", "C:\\e2.gguf"])
        );
        assert_eq!(plan_req["steeringPath"], "C:\\steer.bin");

        let mut args = [
            "deactivate".into(),
            "--data".into(),
            "C:\\data".into(),
            "--bonsai-2-5".into(),
            "pq2".into(),
        ];
        let clear = request("adapter-stack", &args)?;
        assert_eq!(clear["operation"], "deactivate");
        assert_eq!(clear["bonsai25Variant"], "pq2");
        args[3] = "--primary".into();
        args[4] = "C:\\p.gguf".into();
        assert!(request("adapter-stack", &args).is_err());
        args[0] = "activate".into();
        let install = request("adapter-stack", &args)?;
        assert_eq!(install["operation"], "activate");
        assert_eq!(install["primaryPath"], "C:\\p.gguf");

        assert!(request("adapter-stack", &["audit".into()]).is_err());
        assert!(
            request(
                "adapter-stack",
                &[
                    "orthogonalize".into(),
                    "--primary".into(),
                    "C:\\p.gguf".into(),
                    "--secondary".into(),
                    "C:\\s.gguf".into(),
                    "--output".into(),
                    "C:\\o.gguf".into(),
                    "--strength".into(),
                    "1.5".into(),
                ]
            )
            .is_err()
        );
        Ok(())
    }
}
