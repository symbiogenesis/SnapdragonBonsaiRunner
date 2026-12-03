//! Windowless entry point for the native application distribution.
#![forbid(unsafe_code)]
#![cfg_attr(windows, windows_subsystem = "windows")]

mod entry;

enum NoExtraCommands {}

impl entry::ExtraCommands for NoExtraCommands {
    const NAMES: &'static [&'static str] = &[];

    fn startup(_command: &str, _request: &serde_json::Value) -> bool {
        false
    }

    #[cfg(windows)]
    fn needs_caller(_command: &str, _request: &serde_json::Value) -> bool {
        false
    }

    fn dispatch(
        _command: &str,
        _request: serde_json::Value,
    ) -> bonsai_tools::Result<serde_json::Value> {
        Err("Unknown maintenance command.".into())
    }
}

fn main() -> std::process::ExitCode {
    entry::run::<NoExtraCommands>(true, false)
}
