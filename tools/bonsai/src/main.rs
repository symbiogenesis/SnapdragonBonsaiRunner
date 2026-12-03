//! Console entry point for packaged Bonsai maintenance tools.
#![forbid(unsafe_code)]

mod entry;
#[path = "entry/maintenance.rs"]
mod maintenance;

fn main() -> std::process::ExitCode {
    entry::run::<maintenance::MaintenanceCommands>(false, true)
}
