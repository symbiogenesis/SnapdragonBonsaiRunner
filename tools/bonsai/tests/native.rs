//! Model-free native process integration tests for `bonsai-tools`.
#![cfg(all(windows, feature = "test-probe"))]
#![forbid(unsafe_code)]

use bonsai_tools::{Result, startup_cancel};

#[path = "native/completion.rs"]
mod completion;
#[path = "native/release_process.rs"]
mod release_process;
#[path = "native/runtime_probe.rs"]
mod runtime_probe;
