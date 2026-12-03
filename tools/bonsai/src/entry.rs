//! Application commands shared by the console and graphical entry points.

use serde_json::Value;
use std::io::Write as _;
use std::process::ExitCode;

const APPLICATION_COMMANDS: &[&str] = &[
    "chat",
    "installed-chat",
    "bundled-chat",
    "chat-launch",
    "chat-prepare",
    "chat-package",
    "chat-bundle",
    "app-update",
    "startup-diagnostics",
];

pub(super) trait ExtraCommands {
    const NAMES: &'static [&'static str];
    fn startup(command: &str, request: &Value) -> bool;
    #[cfg(windows)]
    fn needs_caller(command: &str, request: &Value) -> bool;
    fn dispatch(command: &str, request: Value) -> bonsai_tools::Result<Value>;
}

fn initialize_startup(request: &mut Value) -> bonsai_tools::Result<()> {
    let object = request.as_object_mut().ok_or("Invalid startup request.")?;
    let parent = match (
        object.remove("parentProcessId"),
        object.remove("parentCreationTimeFileTime"),
    ) {
        (None, None) => {
            #[cfg(windows)]
            {
                Some(
                    bonsai_windows_process::parent_process_identity()
                        .map_err(|error| error.to_string())?,
                )
            }
            #[cfg(not(windows))]
            {
                None
            }
        }
        (Some(id), Some(creation)) => {
            let id = id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .filter(|id| *id != 0)
                .ok_or("Invalid startup caller identity.")?;
            let creation = creation
                .as_u64()
                .filter(|creation| *creation != 0)
                .ok_or("Invalid startup caller identity.")?;
            Some((id, creation))
        }
        _ => return Err("Incomplete startup caller identity.".into()),
    };
    bonsai_tools::startup_cancel::initialize(parent)
}
fn execute<E: ExtraCommands>(include_extra: bool) -> bonsai_tools::Result<Value> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    if arguments
        .first()
        .is_some_and(|argument| argument == "updated-chat")
    {
        if !bonsai_tools::chat_package::bundle::current_is_bundled()? {
            return Err("Updated chat requires a verified portable bundle.".into());
        }
        // The bounded replacement helper exits after spawning this new root.
        // Its lifetime must not cancel the reopened application's preparation.
        bonsai_tools::startup_cancel::initialize(None)?;
        return bonsai_tools::chat_package::bundle::launch(&arguments[1..]);
    }
    let bundled_command = arguments
        .first()
        .is_some_and(|argument| argument == "bundled-chat");
    if bundled_command
        || (arguments.is_empty() && bonsai_tools::chat_package::bundle::current_is_bundled()?)
    {
        initialize_startup(&mut serde_json::json!({}))?;
        return bonsai_tools::chat_package::bundle::launch(if bundled_command {
            &arguments[1..]
        } else {
            &[]
        });
    }
    let commands = if include_extra {
        E::NAMES
    } else {
        APPLICATION_COMMANDS
    };
    if arguments.len() == 1 && arguments[0] == "--version" {
        return Ok(bonsai_tools::version_with_commands(commands));
    }
    if arguments.len() == 1 && arguments[0] == "--help" {
        return Ok(serde_json::json!({
            "Usage": "bonsai-tools COMMAND --request ABSOLUTE_JSON_PATH | --request - | --json JSON_OBJECT; bonsai-tools chat [--repository-root PATH] [--data-directory PATH] [--native-engine] [--bonsai-2-5 pq2|ptq1] [--no-speech-models]; bonsai-tools installed-chat [--installation-directory PATH] [--data-directory PATH] [--no-speech-models]; SnapdragonBonsaiRunner.exe [bundled-chat [--data-directory PATH] [--no-speech-models]]",
            "Commands": commands,
            "Chat": "Native Rust chat selects Bonsai 2.5 PQ2 or PTQ1 using cached artifacts and available memory. Use --bonsai-2-5 pq2 --placement cpu --no-daisyrose-lora --no-residual-direction for explicit CPU recovery. Full release qualification is pending. See tools/bonsai/README.md."
        }));
    }
    let command = arguments
        .first()
        .and_then(|value| value.to_str())
        .ok_or("Unknown or missing maintenance command; use --help.")?;
    if !include_extra && !APPLICATION_COMMANDS.contains(&command) {
        return Err("Unknown maintenance command.".into());
    }
    let mut request = if command == "installed-chat" {
        bonsai_tools::cli::installed_chat(&arguments[1..])?
    } else if command == "chat" {
        bonsai_tools::cli::chat(&arguments[1..])?
    } else {
        bonsai_tools::cli::request(command, &arguments[1..])?
    };
    let command = if command == "installed-chat" {
        "chat-package"
    } else if command == "chat" {
        "chat-launch"
    } else {
        command
    };
    let startup = matches!(command, "chat-launch" | "chat-prepare" | "chat-bundle")
        || (command == "chat-package"
            && matches!(request["operation"].as_str(), Some("launch" | "start")))
        || (include_extra && E::startup(command, &request));
    if startup {
        initialize_startup(&mut request)?;
    }
    #[cfg(windows)]
    if !startup
        && include_extra
        && E::needs_caller(command, &request)
        && request.get("parentProcessId").is_none()
        && request.get("parentCreationTimeFileTime").is_none()
    {
        let (id, creation) =
            bonsai_windows_process::parent_process_identity().map_err(|error| error.to_string())?;
        request["parentProcessId"] = id.into();
        request["parentCreationTimeFileTime"] = creation.into();
    }
    dispatch::<E>(command, request, include_extra)
}

fn dispatch<E: ExtraCommands>(
    command: &str,
    request: Value,
    include_extra: bool,
) -> bonsai_tools::Result<Value> {
    match command {
        "chat-launch" => bonsai_tools::chat_launch::run(request),
        "chat-prepare" => bonsai_tools::chat_launch::prepare_run(request),
        "chat-package" => bonsai_tools::chat_package::run(request),
        "chat-bundle" => bonsai_tools::chat_package::bundle::run(request),
        "app-update" => bonsai_tools::app_update::run(request),
        "startup-diagnostics" => bonsai_tools::startup_diagnostics::run(request),
        _ if include_extra => E::dispatch(command, request),
        _ => Err("Unknown maintenance command.".into()),
    }
}
/// Runs the shared protocol entry with the selected Windows presentation policy.
#[expect(
    clippy::redundant_pub_crate,
    reason = "Keep the shared binary entry private while satisfying unreachable_pub."
)]
pub(super) fn run<E: ExtraCommands>(graphical_launcher: bool, include_extra: bool) -> ExitCode {
    let graphical = cfg!(windows)
        && graphical_launcher
        && std::env::args_os().nth(1).is_none_or(|argument| {
            matches!(
                argument.to_str(),
                Some("bundled-chat" | "updated-chat" | "installed-chat" | "chat")
            )
        });
    #[cfg(windows)]
    if graphical_launcher && !graphical {
        bonsai_windows_process::attach_parent_console();
    }
    match execute::<E>(include_extra) {
        Ok(_) if graphical => ExitCode::SUCCESS,
        Ok(value) => {
            let mut output = std::io::stdout().lock();
            if serde_json::to_writer(&mut output, &value).is_err()
                || output.write_all(b"\n").is_err()
            {
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            #[cfg(windows)]
            if graphical {
                bonsai_windows_process::show_startup_error(&error);
            } else {
                let _ = writeln!(std::io::stderr().lock(), "{error}");
            }
            #[cfg(not(windows))]
            let _ = writeln!(std::io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}
