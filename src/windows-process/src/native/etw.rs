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

#[cfg(test)]
mod tests {
    use super::{REGISTERING, broker_trace_enabled, broker_trace_marker, with_broker_trace};
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::atomic::Ordering;
    use std::sync::{Mutex, MutexGuard};

    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    fn lock_serial() -> MutexGuard<'static, ()> {
        match TEST_SERIAL.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    #[test]
    fn with_broker_trace_registers_handles_reentrancy_and_cleans_up_on_unwind() {
        let _guard = lock_serial();
        assert!(!REGISTERING.load(Ordering::Acquire));

        let outer = with_broker_trace(|| {
            assert!(REGISTERING.load(Ordering::Acquire));

            // Re-entrant call shares the active registration without clearing it on exit.
            let inner = with_broker_trace(|| {
                assert!(REGISTERING.load(Ordering::Acquire));
                42_u32
            });
            assert_eq!(inner, 42);
            assert!(REGISTERING.load(Ordering::Acquire));

            // A nested unwind must leave the outer registration intact.
            let nested_unwind = catch_unwind(AssertUnwindSafe(|| {
                with_broker_trace(|| {
                    assert!(REGISTERING.load(Ordering::Acquire));
                    resume_unwind(Box::new("nested broker trace unwind"));
                });
            }));
            assert!(nested_unwind.is_err());
            assert!(REGISTERING.load(Ordering::Acquire));

            // Concurrent thread callers share the outer registration cleanly.
            let peer = std::thread::spawn(|| {
                with_broker_trace(|| {
                    assert!(REGISTERING.load(Ordering::Acquire));
                    99_u32
                })
            });
            assert!(matches!(peer.join(), Ok(99)));
            assert!(REGISTERING.load(Ordering::Acquire));
            7_u32
        });

        assert_eq!(outer, 7);
        assert!(!REGISTERING.load(Ordering::Acquire));

        // Unwinding out of the owning scope still unregisters and clears REGISTERING.
        let outer_unwind = catch_unwind(AssertUnwindSafe(|| {
            with_broker_trace(|| {
                assert!(REGISTERING.load(Ordering::Acquire));
                resume_unwind(Box::new("outer broker trace unwind"));
            });
        }));
        assert!(outer_unwind.is_err());
        assert!(!REGISTERING.load(Ordering::Acquire));

        // Registration recovers after an unwind.
        let reregistered = with_broker_trace(|| REGISTERING.load(Ordering::Acquire));
        assert!(reregistered);
        assert!(!REGISTERING.load(Ordering::Acquire));
    }

    #[test]
    fn broker_trace_helpers_are_safe_noops_without_active_session() {
        let _guard = lock_serial();
        assert!(!REGISTERING.load(Ordering::Acquire));

        assert!(!broker_trace_enabled());
        broker_trace_marker(0, "startup", "start", 0);
        broker_trace_marker(1, "request", "start", 0);
        broker_trace_marker(1, "response-payload", "delivered", 128);

        let enabled_during_scope = with_broker_trace(|| {
            assert!(REGISTERING.load(Ordering::Acquire));
            let enabled = broker_trace_enabled();
            broker_trace_marker(2, "startup", "complete", 0);
            broker_trace_marker(2, "response-payload", "first-ready", 0);
            broker_trace_marker(2, "response-payload", "delivered", 1);
            enabled
        });
        assert!(!enabled_during_scope);
        assert!(!broker_trace_enabled());
        assert!(!REGISTERING.load(Ordering::Acquire));
    }
}
