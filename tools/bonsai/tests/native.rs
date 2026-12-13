//! Model-free native process integration tests for `bonsai-tools`.
#![cfg(all(windows, feature = "test-probe"))]
#![forbid(unsafe_code)]

// Standard Command launches can inherit a concurrent release probe's temporary
// stdout/stderr handles and block its cleanup. Keep those launches together on
// the read side so the supervisor cases still run in parallel.
static CHILD_LAUNCH: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[path = "native/completion.rs"]
mod completion;
#[path = "native/release_process.rs"]
mod release_process;
#[path = "native/runtime_probe.rs"]
mod runtime_probe;
