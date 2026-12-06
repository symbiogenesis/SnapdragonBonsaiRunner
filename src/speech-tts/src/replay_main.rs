//! Explicit source-bound independent TTS replay; no audio device or native fallback.
#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    bonsai_speech_service::replay_harness::run_cli_main(
        || {
            #[cfg(windows)]
            {
                let mut args = std::env::args_os().skip(1);
                if args.next().as_deref() == Some(std::ffi::OsStr::new("--edit-capture")) {
                    bonsai_speech_tts::edit_capture::run(args)
                } else {
                    bonsai_speech_tts::replay_consumer::run()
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
        "TTS replay request or report failed.",
    )
}
