#![forbid(unsafe_code)]
//! Explicit development-only broker with optional owned Windows backend launch.

use bonsai_broker::runtime::{DevelopmentConfig, RunExit, USAGE, run};
use std::{env, ffi::OsString, io::Write, process::ExitCode};

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1).peekable();
    #[cfg(windows)]
    if args
        .peek()
        .is_some_and(|value| value == "--markdown-worker")
    {
        args.next();
        // Dispatch before broker configuration, credentials, Tokio or listeners.
        // The desktop image cannot initialize under the headless Win32k policy.
        return if args.next().is_none()
            && bonsai_windows_credentials::is_app_container().unwrap_or(false)
            && bonsai_markdown::serve(&mut std::io::stdin().lock(), &mut std::io::stdout().lock())
                .is_ok()
        {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    if args.peek().is_some_and(|value| value == "--help") {
        args.next();
        #[cfg(windows)]
        let help = format!("{USAGE}{}", bonsai_broker::launcher::LAUNCH_USAGE);
        #[cfg(not(windows))]
        let help = USAGE;
        return if args.next().is_none() && std::io::stdout().write_all(help.as_bytes()).is_ok() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    let args: Vec<_> = args.collect();
    #[cfg(windows)]
    return bonsai_windows_process::with_broker_trace(|| run_broker(args));
    #[cfg(not(windows))]
    run_broker(args)
}

fn run_broker(args: Vec<OsString>) -> ExitCode {
    if args
        .iter()
        .any(|argument| argument == "--launch-development")
    {
        return launched(args);
    }
    let Ok(configuration) = DevelopmentConfig::parse(args) else {
        let _result = std::io::stderr().write_all(USAGE.as_bytes());
        return ExitCode::FAILURE;
    };
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return failure(b"Development runtime initialization failed.\n");
    };
    runtime.block_on(async {
        let Ok(owner) = configuration.bind().await else {
            return failure(b"Development configuration, key-file access or binding failed.\n");
        };
        let service = owner.service();
        let notice = format!(
            "DEVELOPMENT ONLY: listening on http://127.0.0.1:{}; key ACLs and backend identity are unverified. Ctrl-C stops requests.\n",
            service.port()
        );
        if std::io::stdout().write_all(notice.as_bytes()).is_err() {
            service.close();
            return ExitCode::FAILURE;
        }
        match run(service, tokio::signal::ctrl_c()).await.exit {
            RunExit::Shutdown => ExitCode::SUCCESS,
            RunExit::ShutdownFailure => failure(b"Shutdown notification failed; requests stopped.\n"),
            RunExit::AdmissionClosed => {
                failure(b"Admission closed; establish a stopped or freshly owned backend before restarting.\n")
            }
            RunExit::AcceptFailure => failure(b"Development listener failed; requests stopped.\n"),
        }
    })
}

#[cfg(windows)]
fn launched(args: Vec<OsString>) -> ExitCode {
    use bonsai_broker::launcher::{LAUNCH_USAGE, LaunchConfig, LaunchError};
    use bonsai_broker::owner_shutdown::{self, OwnerShutdown};

    let Ok((args, owner_control)) = OwnerShutdown::take_arguments(args) else {
        return failure(b"Private owner shutdown control rejected.\n");
    };
    let configuration = match LaunchConfig::parse_host(args) {
        Ok(configuration) => configuration,
        Err(error) => {
            let _confirmed = confirm_owner_cleanup(owner_control.as_ref());
            return if error == LaunchError::RetiredPublisher {
                failure(b"The Swift Bonsai 2 publisher engine has been retired. Select --profile native-chat for Bonsai 2.5.\n")
            } else {
                failure(
                    format!("Development backend launch failed: {error:?}.\n{LAUNCH_USAGE}")
                        .as_bytes(),
                )
            };
        }
    };
    let broker_pipe = configuration.uses_broker_pipe_transport();
    let profile_name = configuration.profile().name();
    if configuration.is_check_only() {
        return match configuration.check() {
            Ok(check) => {
                let message = format!(
                    "Pinned artifacts and {profile_name} launch policy verified. Current memory admission: {}. No credentials or process created.\n",
                    check.memory_admitted,
                );
                if std::io::stdout().write_all(message.as_bytes()).is_ok() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(error) => launch_failure(error, broker_pipe),
        };
    }
    let containment = if configuration.requires_native_sandbox() {
        "Native filesystem and egress sandbox enforced; same-user bypass remains unqualified."
    } else {
        "Explicit unisolated development backend; filesystem, token and egress isolation remain unqualified."
    };
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        let _confirmed = confirm_owner_cleanup(owner_control.as_ref());
        return failure(b"Development launch runtime initialization failed.\n");
    };
    runtime.block_on(async {
        let mut shutdown = std::pin::pin!(owner_shutdown::shutdown(owner_control.as_ref()));
        let owner = match configuration.start(shutdown.as_mut()).await {
            Ok(owner) => owner,
            Err(error) => {
                if owner_shutdown::startup_cleanup_confirmed(error) {
                    let _confirmed = confirm_owner_cleanup(owner_control.as_ref());
                }
                return launch_failure(error, broker_pipe);
            }
        };
        let modalities = if owner.vision_enabled() {
            "text, image"
        } else {
            "text"
        };
        let vision_projector_status =
            bonsai_broker::launcher::vision_projector_declaration(owner.vision_projector());
        let daisyrose_status = if owner.daisyrose_enabled() {
            let tenths = owner.daisyrose_default_scale_tenths();
            let rank_part = owner
                .daisyrose_max_rank()
                .map(|rank| format!(", rank {rank}"))
                .unwrap_or_default();
            let sha_part = owner
                .daisyrose_sha256()
                .map(|sha| format!(", sha256 {sha}"))
                .unwrap_or_default();
            format!(
                "available, default scale {}.{tx}{rank_part}{sha_part}",
                tenths / 10,
                tx = tenths % 10
            )
        } else {
            "unavailable".to_owned()
        };
        let residual_status = if owner.residual_projection_enabled() {
            let enabled_label = if owner.residual_projection_default_enabled() {
                "on"
            } else {
                "off"
            };
            let tenths = owner.residual_projection_default_scale_tenths();
            let np_label = if owner.residual_projection_default_norm_preserving() {
                "on"
            } else {
                "off"
            };
            let format_label = if owner.residual_projection_is_v2() {
                "v2"
            } else {
                "v1"
            };
            let threshold_label = if owner.residual_projection_threshold_supported() {
                "on"
            } else {
                "off"
            };
            let sha_part = owner
                .residual_projection_sha256()
                .map(|sha| format!(", sha256 {sha}"))
                .unwrap_or_default();
            format!(
                "available, default {enabled_label}, default scale {}.{tx}, norm preserving {np_label}, format {format_label}, threshold {threshold_label}{sha_part}",
                tenths / 10,
                tx = tenths % 10
            )
        } else {
            "unavailable".to_owned()
        };
        let cognitive_status = if owner.cognitive_controls_enabled() {
            "available"
        } else {
            "unavailable"
        };
        let extra_lora_adapters = owner.extra_lora_adapters();
        let extra_loras_status = if extra_lora_adapters.is_empty() {
            "unavailable".to_owned()
        } else {
            let mut entries = Vec::with_capacity(extra_lora_adapters.len());
            for (slot_id, max_rank, sha256) in extra_lora_adapters {
                entries.push(format!("slot {slot_id} rank {max_rank} sha256 {sha256}"));
            }
            entries.join(", ")
        };
        let compacted_ffn_status = if owner.compacted_ffn_active() {
            "active"
        } else {
            "inactive"
        };
        let notice = format!(
            "DEVELOPMENT ONLY: owned {profile_name} backend ready; listening on http://127.0.0.1:{}.\nContext tokens: {}\nInput modalities: {modalities}\nVision projector: {vision_projector_status}\nDaisyRose adapter: {daisyrose_status}\nExtra LoRA adapters: {extra_loras_status}\nCompacted FFN: {compacted_ffn_status}\nOrca residual projection: {residual_status}\nCognitive controls: {cognitive_status}\nProtected credentials and technical evidence: {}\n{containment} Ctrl-C stops the complete owned Job.\n",
            owner.port(), owner.context_tokens(), owner.evidence_directory().display()
        );
        let notified = std::io::stdout().write_all(notice.as_bytes()).is_ok();
        let result = if notified {
            owner.run(shutdown.as_mut()).await
        } else {
            // Even a failed readiness notice must run explicit model cleanup;
            // neither the outer tool Job nor PSEC Drop is an acknowledgment.
            owner.run(async { Ok(()) }).await
        };
        owned_result(result, notified, owner_control.as_ref())
    })
}

#[cfg(windows)]
fn owned_result(
    result: Result<bonsai_broker::runtime::RunReport, bonsai_broker::launcher::LaunchError>,
    notified: bool,
    control: Option<&bonsai_broker::owner_shutdown::OwnerShutdown>,
) -> ExitCode {
    if !matches!(result, Err(bonsai_broker::launcher::LaunchError::Stop))
        && !confirm_owner_cleanup(control)
    {
        return failure(b"Private model cleanup acknowledgment failed.\n");
    }
    if !notified {
        return ExitCode::FAILURE;
    }
    match result {
        Ok(report) if report.exit == RunExit::Shutdown => ExitCode::SUCCESS,
        Ok(_) => failure(b"Admission closed; the owned backend has been stopped.\n"),
        Err(error) => {
            let message = format!("Owned backend stopped after launcher failure: {error:?}.\n");
            failure(message.as_bytes())
        }
    }
}

#[cfg(windows)]
fn confirm_owner_cleanup(control: Option<&bonsai_broker::owner_shutdown::OwnerShutdown>) -> bool {
    control.is_none_or(|control| control.confirm_cleanup().is_ok())
}

#[cfg(windows)]
fn launch_failure(error: bonsai_broker::launcher::LaunchError, broker_pipe: bool) -> ExitCode {
    use bonsai_broker::launcher::LaunchError;
    let guidance = match error {
        LaunchError::NativeRuntime => {
            " Provision the pinned Rust runtime with bonsai-tools provision, operation inference, using the same dataDirectory."
        }
        LaunchError::SandboxEnvironment => {
            " Restart from a terminal or app session without inherited service credentials."
        }
        LaunchError::SandboxUnavailable => {
            match (
                broker_pipe,
                bonsai_windows_process::windows_reboot_pending(),
            ) {
                (true, true) => {
                    " Native Windows sandbox support (PSEC 1.1) is unavailable because a Windows Update restart is pending. Restart Windows, then reopen Bonsai. No unisolated fallback was attempted."
                }
                (false, true) => {
                    " Native Windows sandbox support with container-hosted loopback is unavailable because a Windows Update restart is pending. Restart Windows, then reopen Bonsai. No unisolated fallback was attempted."
                }
                (true, false) => {
                    " Native Windows sandbox support (PSEC 1.1) is unavailable on this Windows build. Install the latest Windows updates and restart Windows. No unisolated fallback was attempted."
                }
                (false, false) => {
                    " Native Windows sandbox support with container-hosted loopback is unavailable. Update Windows to a supported build and restart Windows. No unisolated fallback was attempted."
                }
            }
        }
        LaunchError::Sandbox => {
            " Native sandbox policy could not be applied. No unisolated fallback was attempted."
        }
        _ => "",
    };
    failure(format!("Development backend launch failed: {error:?}.{guidance}\n").as_bytes())
}

#[cfg(not(windows))]
fn launched(_args: Vec<OsString>) -> ExitCode {
    failure(b"Owned backend launching requires Windows.\n")
}

fn failure(message: &[u8]) -> ExitCode {
    let _result = std::io::stderr().write_all(message);
    ExitCode::FAILURE
}
