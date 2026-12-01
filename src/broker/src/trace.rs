//! Broker-local IDs and bounded, content-free ETW markers.

#[derive(Clone, Copy, Default)]
pub(crate) struct TraceId(u64);

impl TraceId {
    pub(crate) fn new() -> Self {
        #[cfg(windows)]
        if bonsai_windows_process::broker_trace_enabled() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT_ID: AtomicU64 = AtomicU64::new(1);
            return Self(NEXT_ID.fetch_add(1, Ordering::Relaxed));
        }
        Self::default()
    }

    pub(crate) fn mark(self, stage: &'static str, edge: &'static str) {
        self.event(stage, edge, 0);
    }

    fn event(self, stage: &'static str, edge: &'static str, group: u32) {
        #[cfg(windows)]
        if self.0 != 0 {
            bonsai_windows_process::broker_trace_marker(self.0, stage, edge, group);
        }
        #[cfg(not(windows))]
        let _ = (self.0, stage, edge, group);
    }
}

pub(crate) struct TraceScope {
    id: TraceId,
    stage: &'static str,
}

impl TraceScope {
    pub(crate) fn new(stage: &'static str) -> Self {
        let id = TraceId::new();
        id.mark(stage, "start");
        Self { id, stage }
    }

    pub(crate) const fn id(&self) -> TraceId {
        self.id
    }

    pub(crate) fn finish(&mut self, success: bool) {
        self.id
            .mark(self.stage, if success { "complete" } else { "failed" });
        self.id = TraceId::default();
    }
}

impl Drop for TraceScope {
    fn drop(&mut self) {
        self.id.mark(self.stage, "interrupted");
    }
}

#[derive(Default)]
pub(crate) struct DeliveryTrace {
    id: TraceId,
    groups: u32,
}

impl DeliveryTrace {
    pub(crate) const fn new(id: TraceId) -> Self {
        Self { id, groups: 0 }
    }

    pub(crate) fn ready(&self) {
        if self.groups == 0 {
            self.id.mark("response-payload", "first-ready");
        }
    }

    pub(crate) fn delivered(&mut self) {
        if self.id.0 != 0 && self.groups < 128 {
            self.groups += 1;
            self.id.event("response-payload", "delivered", self.groups);
        }
    }
}
