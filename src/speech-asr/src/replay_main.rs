//! Explicit source-bound independent ASR packet consumer; no native fallback.
#![forbid(unsafe_code)]

#[cfg(windows)]
#[path = "replay/consumer.rs"]
mod consumer;
#[cfg(windows)]
#[path = "replay/edit_capture.rs"]
mod edit_capture;

use std::process::ExitCode;

fn main() -> ExitCode {
    bonsai_speech_service::replay_harness::run_cli_main(
        || {
            #[cfg(windows)]
            {
                let mut args = std::env::args_os().skip(1);
                if args.next().as_deref() == Some(std::ffi::OsStr::new("--edit-capture")) {
                    edit_capture::run(args)
                } else {
                    consumer::run()
                }
            }
            #[cfg(not(windows))]
            {
                Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "Native Windows ARM64 is required.",
                ))
            }
        },
        "ASR replay request or report failed.",
    )
}
