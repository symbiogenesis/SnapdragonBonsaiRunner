//! Broker-local IDs and bounded, content-free ETW markers.

#[derive(Clone, Copy, Default)]
pub(crate) struct TraceId(u64);

impl TraceId {
    pub(crate) fn new() -> Self {
        let enabled = {
            #[cfg(windows)]
            let etw = bonsai_windows_process::broker_trace_enabled();
            #[cfg(not(windows))]
            let etw = false;
            #[cfg(test)]
            {
                etw || test_sink_active()
            }
            #[cfg(not(test))]
            {
                etw
            }
        };
        if enabled {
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
        if self.0 != 0 {
            #[cfg(test)]
            record_test_event(self.0, stage, edge, group);
            #[cfg(windows)]
            bonsai_windows_process::broker_trace_marker(self.0, stage, edge, group);
        }
        #[cfg(not(any(windows, test)))]
        let _ = (stage, edge, group);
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

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TraceEvent {
    operation: u64,
    stage: &'static str,
    edge: &'static str,
    group: u32,
}

#[cfg(test)]
std::thread_local! {
    static TEST_SINK: std::cell::RefCell<Option<Vec<TraceEvent>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn test_sink_active() -> bool {
    TEST_SINK.with_borrow(Option::is_some)
}

#[cfg(test)]
fn record_test_event(operation: u64, stage: &'static str, edge: &'static str, group: u32) {
    TEST_SINK.with_borrow_mut(|slot| {
        if let Some(events) = slot.as_mut() {
            events.push(TraceEvent {
                operation,
                stage,
                edge,
                group,
            });
        }
    });
}

#[cfg(test)]
fn capture_events<T>(work: impl FnOnce() -> T) -> (T, Vec<TraceEvent>) {
    struct Restore(Option<Vec<TraceEvent>>);

    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_SINK.with_borrow_mut(|slot| {
                *slot = self.0.take();
            });
        }
    }

    let prior = TEST_SINK.with_borrow_mut(|slot| slot.replace(Vec::new()));
    let _restore = Restore(prior);
    let output = work();
    let captured = TEST_SINK.with_borrow_mut(|slot| slot.take().unwrap_or_default());
    (output, captured)
}

#[cfg(test)]
mod tests {
    use super::{DeliveryTrace, TraceEvent, TraceId, TraceScope, capture_events};
    use std::io;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::path::Path;

    const BROKER_PROVIDER_GUID: &str = "1b122668-e911-4d08-8b98-39e682ff9642";
    const BROKER_PROVIDER_NAME: &str = "SnapdragonBonsaiRunner.Broker";
    const WPR_PROFILE_NAME: &str = "RunnerBroker";
    const WPR_PROFILE_ID: &str = "RunnerBroker.Verbose.Memory";

    const BROKER_STAGE_EDGES: &[(&str, &[&str])] = &[
        ("startup", &["start", "complete", "failed", "interrupted"]),
        ("policy-and-admission", &["start", "complete"]),
        ("launch-artifact-verification", &["start", "complete"]),
        ("credentials-and-runtime", &["start", "complete"]),
        ("process-creation", &["start", "complete"]),
        ("authenticated-readiness", &["start", "complete"]),
        ("native-identity", &["start", "complete"]),
        ("frontend-binding", &["start", "complete"]),
        (
            "model-verification",
            &["start", "complete", "failed", "interrupted"],
        ),
        ("request", &["start", "complete", "failed", "interrupted"]),
        ("request-intake", &["rate-rejected", "admitted"]),
        ("token-count", &["start", "complete", "failed"]),
        ("generation-exchange", &["start", "headers", "failed"]),
        ("response-payload", &["first-ready", "delivered"]),
        ("response-framing", &["complete"]),
        (
            "owned-process-stop",
            &["start", "complete", "failed", "interrupted"],
        ),
    ];

    const CORE_BROKER_STAGES: &[&str] = &[
        "startup",
        "model-verification",
        "request",
        "request-intake",
        "token-count",
        "generation-exchange",
        "response-payload",
        "response-framing",
        "owned-process-stop",
    ];

    fn is_fixed_kebab_label(label: &str) -> bool {
        let bytes = label.as_bytes();
        if bytes.is_empty() || bytes.len() > 40 {
            return false;
        }
        let first_ok = bytes.first().is_some_and(u8::is_ascii_lowercase);
        let last_ok = bytes.last().is_some_and(u8::is_ascii_lowercase);
        let chars_ok = bytes
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || *byte == b'-');
        let no_double_dash = !label.contains("--");
        first_ok && last_ok && chars_ok && no_double_dash
    }

    #[test]
    fn trace_scope_records_start_finish_outcomes_and_interrupted_on_drop() {
        let mut disabled = TraceScope::new("request");
        assert_eq!(disabled.id().0, 0);
        disabled.finish(true);
        drop(disabled);

        let ((complete_id, failed_id, dropped_id, unwound_id), events) = capture_events(|| {
            let mut complete = TraceScope::new("request");
            let complete_id = complete.id().0;
            complete.finish(true);
            // A repeated finish or Drop after finish must not emit another event.
            complete.finish(false);
            drop(complete);

            let mut failed = TraceScope::new("model-verification");
            let failed_id = failed.id().0;
            failed.finish(false);
            drop(failed);

            let dropped_id = {
                let scope = TraceScope::new("owned-process-stop");
                scope.id().0
            };

            let mut unwound_id = 0_u64;
            let unwind_res = catch_unwind(AssertUnwindSafe(|| {
                let scope = TraceScope::new("startup");
                unwound_id = scope.id().0;
                resume_unwind(Box::new("simulated trace scope unwind"));
            }));
            assert!(unwind_res.is_err());

            (complete_id, failed_id, dropped_id, unwound_id)
        });

        assert_ne!(complete_id, 0);
        assert_ne!(failed_id, 0);
        assert_ne!(dropped_id, 0);
        assert_ne!(unwound_id, 0);
        assert_ne!(complete_id, failed_id);
        assert_ne!(failed_id, dropped_id);
        assert_ne!(dropped_id, unwound_id);

        assert_eq!(
            events,
            vec![
                TraceEvent {
                    operation: complete_id,
                    stage: "request",
                    edge: "start",
                    group: 0,
                },
                TraceEvent {
                    operation: complete_id,
                    stage: "request",
                    edge: "complete",
                    group: 0,
                },
                TraceEvent {
                    operation: failed_id,
                    stage: "model-verification",
                    edge: "start",
                    group: 0,
                },
                TraceEvent {
                    operation: failed_id,
                    stage: "model-verification",
                    edge: "failed",
                    group: 0,
                },
                TraceEvent {
                    operation: dropped_id,
                    stage: "owned-process-stop",
                    edge: "start",
                    group: 0,
                },
                TraceEvent {
                    operation: dropped_id,
                    stage: "owned-process-stop",
                    edge: "interrupted",
                    group: 0,
                },
                TraceEvent {
                    operation: unwound_id,
                    stage: "startup",
                    edge: "start",
                    group: 0,
                },
                TraceEvent {
                    operation: unwound_id,
                    stage: "startup",
                    edge: "interrupted",
                    group: 0,
                },
            ]
        );
    }

    #[test]
    fn delivery_trace_emits_first_ready_once_and_caps_groups_at_128() {
        let mut disabled = DeliveryTrace::default();
        for _ in 0..150 {
            disabled.ready();
            disabled.delivered();
        }
        assert_eq!(disabled.groups, 0);

        let (op_id, events) = capture_events(|| {
            let id = TraceId::new();
            let mut delivery = DeliveryTrace::new(id);
            for _ in 0..150 {
                delivery.ready();
                delivery.delivered();
            }
            assert_eq!(delivery.groups, 128);
            id.0
        });

        assert_ne!(op_id, 0);
        assert_eq!(events.len(), 129);
        assert_eq!(
            events[0],
            TraceEvent {
                operation: op_id,
                stage: "response-payload",
                edge: "first-ready",
                group: 0,
            }
        );
        let ready_count = events
            .iter()
            .filter(|event| event.edge == "first-ready")
            .count();
        assert_eq!(ready_count, 1);

        let delivered_groups: Vec<u32> = events
            .iter()
            .skip(1)
            .map(|event| {
                assert_eq!(event.operation, op_id);
                assert_eq!(event.stage, "response-payload");
                assert_eq!(event.edge, "delivered");
                event.group
            })
            .collect();
        let expected_groups: Vec<u32> = (1_u32..=128).collect();
        assert_eq!(delivered_groups, expected_groups);
    }

    #[test]
    fn broker_stages_and_edges_stay_fixed_kebab_case_and_content_free() {
        for (stage, edges) in BROKER_STAGE_EDGES {
            assert!(
                is_fixed_kebab_label(stage),
                "stage label must be fixed kebab-case: {stage}"
            );
            assert!(!edges.is_empty());
            for edge in *edges {
                assert!(
                    is_fixed_kebab_label(edge),
                    "edge label must be fixed kebab-case: {edge}"
                );
            }
        }

        let (_, events) = capture_events(|| {
            let mut startup = TraceScope::new("startup");
            for phase in [
                "policy-and-admission",
                "launch-artifact-verification",
                "credentials-and-runtime",
                "process-creation",
                "authenticated-readiness",
                "native-identity",
                "frontend-binding",
            ] {
                startup.id().mark(phase, "start");
                startup.id().mark(phase, "complete");
            }
            startup.finish(true);

            let mut model_verify = TraceScope::new("model-verification");
            model_verify.finish(true);

            let mut rate_rejected = TraceScope::new("request");
            rate_rejected.id().mark("request-intake", "rate-rejected");
            rate_rejected.finish(true);

            let mut request = TraceScope::new("request");
            request.id().mark("request-intake", "admitted");
            request.id().mark("token-count", "start");
            request.id().mark("token-count", "complete");
            request.id().mark("generation-exchange", "start");
            request.id().mark("generation-exchange", "headers");
            let mut delivery = DeliveryTrace::new(request.id());
            delivery.ready();
            delivery.delivered();
            request.id().mark("response-framing", "complete");
            request.finish(true);

            let mut failed_request = TraceScope::new("request");
            failed_request.id().mark("request-intake", "admitted");
            failed_request.id().mark("token-count", "start");
            failed_request.id().mark("token-count", "failed");
            failed_request.id().mark("generation-exchange", "start");
            failed_request.id().mark("generation-exchange", "failed");
            failed_request.finish(false);

            let mut stop = TraceScope::new("owned-process-stop");
            stop.finish(true);
        });

        assert!(!events.is_empty());
        for core_stage in CORE_BROKER_STAGES {
            assert!(
                events.iter().any(|event| event.stage == *core_stage),
                "missing core broker stage {core_stage}"
            );
        }

        for event in &events {
            assert_ne!(event.operation, 0);
            let allowed_edges = BROKER_STAGE_EDGES
                .iter()
                .find(|(stage, _)| *stage == event.stage)
                .map(|(_, edges)| *edges);
            assert!(
                allowed_edges.is_some_and(|edges| edges.contains(&event.edge)),
                "unexpected stage/edge pair: ({}, {})",
                event.stage,
                event.edge
            );
            if event.stage == "response-payload" && event.edge == "delivered" {
                assert!((1..=128).contains(&event.group));
            } else {
                assert_eq!(event.group, 0);
            }
            for forbidden in ["Bearer", "127.0.0.1", "C:\\", "{", "}", "prompt", "secret"] {
                assert!(!event.stage.contains(forbidden));
                assert!(!event.edge.contains(forbidden));
            }
        }
    }

    struct XmlElement {
        name: String,
        attrs: Vec<(String, String)>,
        children: Vec<XmlElement>,
    }

    impl XmlElement {
        fn attr(&self, key: &str) -> Option<&str> {
            self.attrs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        }

        fn find_descendant<'a>(
            &'a self,
            tag: &str,
            predicate: &dyn Fn(&Self) -> bool,
        ) -> Option<&'a Self> {
            if self.name == tag && predicate(self) {
                return Some(self);
            }
            for child in &self.children {
                if let Some(found) = child.find_descendant(tag, predicate) {
                    return Some(found);
                }
            }
            None
        }
    }

    fn parse_xml_document(input: &str) -> io::Result<XmlElement> {
        let mut rest = input.trim_start_matches('\u{feff}');
        loop {
            rest = rest.trim_start();
            if let Some(after_decl) = rest.strip_prefix("<?") {
                let Some(end) = after_decl.find("?>") else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unterminated XML declaration",
                    ));
                };
                rest = &after_decl[end + 2..];
            } else if let Some(after_comment) = rest.strip_prefix("<!--") {
                let Some(end) = after_comment.find("-->") else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unterminated XML comment",
                    ));
                };
                rest = &after_comment[end + 3..];
            } else {
                break;
            }
        }
        let (root, tail) = parse_xml_element(rest)?;
        if !tail.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected trailing XML content",
            ));
        }
        Ok(root)
    }

    fn parse_xml_element(input: &str) -> io::Result<(XmlElement, &str)> {
        let Some(after_lt) = input.trim_start().strip_prefix('<') else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected XML opening tag",
            ));
        };
        let name_end = after_lt
            .find(|ch: char| ch.is_ascii_whitespace() || ch == '>' || ch == '/')
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "unterminated tag name"))?;
        let name = &after_lt[..name_end];
        if name.is_empty() || name.starts_with('/') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid XML tag name",
            ));
        }
        let mut rest = &after_lt[name_end..];
        let mut attrs = Vec::new();
        let self_closing = loop {
            rest = rest.trim_start();
            if let Some(after_close) = rest.strip_prefix("/>") {
                rest = after_close;
                break true;
            }
            if let Some(after_close) = rest.strip_prefix('>') {
                rest = after_close;
                break false;
            }
            let eq = rest.find('=').ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "expected '=' in attr")
            })?;
            let attr_name = rest[..eq].trim();
            if attr_name.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "empty XML attribute name",
                ));
            }
            rest = rest[eq + 1..].trim_start();
            let quote = rest
                .chars()
                .next()
                .filter(|ch| *ch == '"' || *ch == '\'')
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "expected quoted XML attribute")
                })?;
            let after_quote = &rest[quote.len_utf8()..];
            let val_end = after_quote.find(quote).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "unterminated XML attribute")
            })?;
            let attr_value = &after_quote[..val_end];
            attrs.push((attr_name.to_owned(), attr_value.to_owned()));
            rest = &after_quote[val_end + quote.len_utf8()..];
        };

        let mut children = Vec::new();
        if !self_closing {
            loop {
                rest = rest.trim_start();
                if let Some(after_comment) = rest.strip_prefix("<!--") {
                    let Some(end) = after_comment.find("-->") else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "unterminated XML comment",
                        ));
                    };
                    rest = &after_comment[end + 3..];
                    continue;
                }
                if let Some(after_end) = rest.strip_prefix("</") {
                    let close_end = after_end.find('>').ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "unterminated closing tag")
                    })?;
                    let close_name = after_end[..close_end].trim();
                    if close_name != name {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "mismatched XML closing tag",
                        ));
                    }
                    rest = &after_end[close_end + 1..];
                    break;
                }
                let (child, next_rest) = parse_xml_element(rest)?;
                children.push(child);
                rest = next_rest;
            }
        }

        Ok((
            XmlElement {
                name: name.to_owned(),
                attrs,
                children,
            },
            rest,
        ))
    }

    #[test]
    fn wpr_profile_matches_broker_etw_provider_and_keyword_contract() -> io::Result<()> {
        let wprp_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/bonsai/runner-broker.wprp");
        let xml = std::fs::read_to_string(&wprp_path)?;
        let root = parse_xml_document(&xml)?;
        assert_eq!(root.name, "WindowsPerformanceRecorder");

        let profiles = root
            .find_descendant("Profiles", &|_| true)
            .ok_or_else(|| io::Error::other("missing <Profiles> element"))?;

        let collector = profiles
            .find_descendant("EventCollector", &|el| {
                el.attr("Name") == Some(BROKER_PROVIDER_NAME)
            })
            .ok_or_else(|| io::Error::other("missing broker <EventCollector>"))?;
        let collector_id = collector
            .attr("Id")
            .ok_or_else(|| io::Error::other("missing EventCollector Id"))?;

        let provider = profiles
            .find_descendant("EventProvider", &|el| {
                el.attr("Name")
                    .is_some_and(|guid| guid.eq_ignore_ascii_case(BROKER_PROVIDER_GUID))
            })
            .ok_or_else(|| io::Error::other("missing matching <EventProvider> GUID"))?;
        assert_eq!(provider.attr("Name"), Some(BROKER_PROVIDER_GUID));
        assert_eq!(provider.attr("Level"), Some("4"));
        let provider_id = provider
            .attr("Id")
            .ok_or_else(|| io::Error::other("missing EventProvider Id"))?;
        let keyword = provider
            .find_descendant("Keyword", &|el| el.attr("Value") == Some("0x1"))
            .ok_or_else(|| io::Error::other("missing <Keyword Value=\"0x1\" />"))?;
        assert_eq!(keyword.attr("Value"), Some("0x1"));

        let profile = profiles
            .find_descendant("Profile", &|el| el.attr("Name") == Some(WPR_PROFILE_NAME))
            .ok_or_else(|| io::Error::other("missing RunnerBroker <Profile>"))?;
        assert_eq!(profile.attr("Id"), Some(WPR_PROFILE_ID));
        assert_eq!(profile.attr("Name"), Some(WPR_PROFILE_NAME));
        assert_eq!(profile.attr("LoggingMode"), Some("Memory"));
        assert_eq!(profile.attr("DetailLevel"), Some("Verbose"));

        let collector_ref = profile
            .find_descendant("EventCollectorId", &|el| {
                el.attr("Value") == Some(collector_id)
            })
            .ok_or_else(|| io::Error::other("RunnerBroker profile missing EventCollectorId"))?;
        let provider_ref = collector_ref
            .find_descendant("EventProviderId", &|el| {
                el.attr("Value") == Some(provider_id)
            })
            .ok_or_else(|| io::Error::other("RunnerBroker profile missing EventProviderId"))?;
        assert_eq!(provider_ref.attr("Value"), Some(provider_id));
        Ok(())
    }
}
