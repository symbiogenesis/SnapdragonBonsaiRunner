//! Scoped registration for the broker's diagnostic ETW markers.

use std::sync::atomic::{AtomicBool, Ordering};
use tracelogging as tlg;

tlg::define_provider!(
    BROKER_PROVIDER,
    "SnapdragonBonsaiRunner.Broker",
    id("1b122668-e911-4d08-8b98-39e682ff9642")
);

static REGISTERING: AtomicBool = AtomicBool::new(false);

struct Registration;

impl Drop for Registration {
    fn drop(&mut self) {
        let _status = BROKER_PROVIDER.unregister();
        REGISTERING.store(false, Ordering::Release);
    }
}

/// Registers the broker's ETW provider for the duration of `work`.
///
/// Call around the native broker entry point. A concurrent or nested caller
/// shares the provider while the registering call remains active. Registration
/// failure does not stop the broker. An ETW session opts in to collect events.
pub fn with_broker_trace<T>(work: impl FnOnce() -> T) -> T {
    let _registration = REGISTERING
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
        .then(|| {
            // SAFETY: Only the call holding REGISTERING may register or
            // unregister. The private guard unregisters before this function
            // returns, including when the callback unwinds.
            let _status = unsafe { BROKER_PROVIDER.register() };
            Registration
        });
    work()
}

/// Returns whether an ETW session has enabled broker markers.
pub fn broker_trace_enabled() -> bool {
    BROKER_PROVIDER.enabled(tlg::Level::Informational, 1)
}

/// Emits a timestamped broker marker with fixed stage and edge labels.
///
/// Supply source-defined labels only. The process-local operation number and
/// bounded output group index leave request and artifact contents out of ETW.
pub fn broker_trace_marker(operation: u64, stage: &'static str, edge: &'static str, group: u32) {
    tlg::write_event!(
        BROKER_PROVIDER,
        "BrokerMarker",
        level(Informational),
        keyword(0x1),
        u64("Operation", &operation),
        str8("Stage", stage),
        str8("Edge", edge),
        u32("Group", &group),
    );
}
