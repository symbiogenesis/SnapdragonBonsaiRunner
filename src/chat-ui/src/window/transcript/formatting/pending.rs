//! Per-message asynchronous parser state. Production never parses in the UI.
use super::{MAX_MARKDOWN_BYTES, egui, wire};
use std::{
    any::Any,
    sync::Arc,
    time::{Duration, Instant},
};

fn decode_wire(source: &str, bytes: &[u8]) -> Option<Arc<dyn Any + Send + Sync>> {
    let doc = wire::decode(source, bytes)?;
    let erased: Arc<dyn Any + Send + Sync> = Arc::new(doc);
    Some(erased)
}

const STREAM_COALESCE_MIN_WINDOW: Duration = Duration::from_millis(80);
const STREAM_COALESCE_MEDIUM_WINDOW: Duration = Duration::from_millis(160);
const STREAM_COALESCE_LARGE_WINDOW: Duration = Duration::from_millis(280);
const STREAM_COALESCE_MEDIUM_BYTES: usize = 8 * 1024;
const STREAM_COALESCE_LARGE_BYTES: usize = 32 * 1024;

const fn stream_coalesce_window(source_len: usize) -> Duration {
    if source_len < STREAM_COALESCE_MEDIUM_BYTES {
        STREAM_COALESCE_MIN_WINDOW
    } else if source_len < STREAM_COALESCE_LARGE_BYTES {
        STREAM_COALESCE_MEDIUM_WINDOW
    } else {
        STREAM_COALESCE_LARGE_WINDOW
    }
}

fn coalesce_delay(
    streaming: bool,
    last_dispatch: Option<Instant>,
    now: Instant,
    dispatched_len: usize,
    source: &str,
) -> Option<Duration> {
    if !streaming {
        return None;
    }
    let last = last_dispatch?;
    let elapsed = now.saturating_duration_since(last);
    let window = stream_coalesce_window(source.len());
    if elapsed >= window {
        return None;
    }
    let bytes = source.as_bytes();
    let tail_start = dispatched_len.min(bytes.len());
    // Only a newly received newline can complete a blank line, even when the
    // separator starts in the previously dispatched prefix or splits CRLF.
    let paragraph_added = memchr::memchr_iter(b'\n', &bytes[tail_start..]).any(|index| {
        let before_newline = &bytes[..tail_start + index];
        before_newline
            .strip_suffix(b"\r")
            .unwrap_or(before_newline)
            .iter()
            .rev()
            .copied()
            .find(|byte| !matches!(byte, b' ' | b'\t'))
            == Some(b'\n')
    });
    if !paragraph_added {
        return Some(window - elapsed);
    }
    (elapsed < STREAM_COALESCE_MIN_WINDOW).then(|| STREAM_COALESCE_MIN_WINDOW - elapsed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefixMeta {
    epoch: u64,
    byte_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TicketMeta {
    epoch: u64,
    full_len: usize,
    settled_len: usize,
}

#[derive(Default)]
pub(in crate::window::transcript) struct Pending {
    revision: Option<u64>,
    parsed: Option<Arc<super::ParsedDocument>>,
    parsed_meta: Option<PrefixMeta>,
    parsed_source: Option<Arc<str>>,
    parsed_was_merged: bool,
    settled_source_len: usize,
    settled_epoch: Option<u64>,
    settled_parts: Vec<Arc<wire::Document>>,
    suffix_failed_epoch: Option<u64>,
    was_streaming: bool,
    failed: bool,
    cleanup_failed: bool,
    service: Option<Arc<crate::markdown_service::Service>>,
    ticket: Option<crate::markdown_service::Ticket>,
    ticket_meta: Option<TicketMeta>,
    ticket_source: Option<Arc<str>>,
    request_dirty: bool,
    last_dispatch: Option<Instant>,
    dispatched_len: usize,
    #[cfg(test)]
    asynchronous_fixture: bool,
}

impl Pending {
    pub(in crate::window::transcript) fn parsed_for(
        &self,
        epoch: u64,
        source: &str,
    ) -> Option<(&Arc<super::ParsedDocument>, usize)> {
        let parsed = self.parsed.as_ref()?;
        let meta = self.parsed_meta?;
        if meta.epoch == epoch {
            (source.len() >= meta.byte_len && source.is_char_boundary(meta.byte_len))
                .then_some((parsed, meta.byte_len))
        } else {
            let prefix = self.parsed_source.as_deref()?;
            source.starts_with(prefix).then_some((parsed, prefix.len()))
        }
    }

    pub(in crate::window::transcript) const fn failed(&self) -> bool {
        self.failed
    }

    pub(in crate::window::transcript) const fn cleanup_failed(&self) -> bool {
        self.cleanup_failed
    }

    fn reset_settled(&mut self) {
        self.settled_source_len = 0;
        self.settled_epoch = None;
        self.settled_parts.clear();
    }

    const fn ticket_is_suffix(&self) -> bool {
        matches!(self.ticket_meta, Some(meta) if meta.settled_len > 0)
    }

    fn begin_revision(&mut self, revision: u64, epoch: u64, source: &str, streaming: bool) -> bool {
        self.revision = Some(revision);
        if source.is_empty() || source.len() > MAX_MARKDOWN_BYTES {
            self.parsed = None;
            self.parsed_meta = None;
            self.parsed_source = None;
            self.parsed_was_merged = false;
            self.reset_settled();
            self.suffix_failed_epoch = None;
            self.failed = false;
            self.ticket_meta = None;
            self.ticket_source = None;
            self.request_dirty = false;
            self.last_dispatch = None;
            self.dispatched_len = 0;
            return true;
        }
        if self.settled_source_len > 0
            && (!streaming
                || self.settled_epoch != Some(epoch)
                || source.len() < self.settled_source_len
                || !source.is_char_boundary(self.settled_source_len)
                || self.suffix_failed_epoch == Some(epoch))
        {
            self.reset_settled();
        }
        let (exact_parsed, preserves_parsed) = match self.parsed_meta {
            Some(meta) if meta.epoch == epoch => (
                source.len() == meta.byte_len,
                source.len() >= meta.byte_len && source.is_char_boundary(meta.byte_len),
            ),
            Some(_) => match self.parsed_source.as_deref() {
                Some(prefix) if source.starts_with(prefix) => {
                    let prefix_len = prefix.len();
                    self.parsed_meta = Some(PrefixMeta {
                        epoch,
                        byte_len: prefix_len,
                    });
                    (source.len() == prefix_len, true)
                }
                _ => (false, false),
            },
            None => (false, false),
        };
        let (exact_ticket, preserves_ticket) = match self.ticket_meta {
            Some(meta)
                if meta.settled_len > 0
                    && (!streaming
                        || meta.epoch != epoch
                        || source.len() < meta.settled_len
                        || !source.is_char_boundary(meta.settled_len)
                        || meta.settled_len != self.settled_source_len) =>
            {
                (false, false)
            }
            Some(meta) if meta.epoch == epoch => (
                source.len() == meta.full_len,
                source.len() >= meta.full_len && source.is_char_boundary(meta.full_len),
            ),
            Some(meta) if meta.settled_len == 0 => match self.ticket_source.as_deref() {
                Some(prefix) if source.starts_with(prefix) => {
                    let prefix_len = prefix.len();
                    self.ticket_meta = Some(TicketMeta {
                        epoch,
                        full_len: prefix_len,
                        settled_len: 0,
                    });
                    (source.len() == prefix_len, true)
                }
                _ => (false, false),
            },
            Some(_) | None => (false, false),
        };
        let needs_final_full_doc = !streaming && self.parsed_was_merged;
        if exact_parsed && !needs_final_full_doc {
            self.request_dirty = false;
            self.failed = false;
            if !preserves_ticket && self.ticket_meta.is_some() {
                self.ticket_meta = None;
                self.ticket_source = None;
                return true;
            }
            return false;
        }
        if exact_ticket {
            self.request_dirty = false;
            self.failed = false;
            return false;
        }
        if !preserves_parsed {
            self.parsed = None;
            self.parsed_meta = None;
            self.parsed_source = None;
            self.parsed_was_merged = false;
        }
        if !preserves_ticket {
            self.ticket_meta = None;
            self.ticket_source = None;
        }
        if !preserves_parsed && !preserves_ticket {
            self.last_dispatch = None;
            self.dispatched_len = 0;
        }
        self.failed = false;
        self.request_dirty = true;
        !preserves_ticket
    }

    pub(in crate::window::transcript) fn changed(&self) -> bool {
        #[cfg(test)]
        if !self.asynchronous_fixture {
            return self.revision.is_none();
        }
        self.request_dirty
            || self.ticket.is_some()
            || self
                .service
                .as_ref()
                .is_some_and(|service| service.cleanup_failed() != self.cleanup_failed)
    }

    #[cfg(test)]
    fn refresh_fixture(
        &mut self,
        _ui: &egui::Ui,
        revision: u64,
        epoch: u64,
        source: &str,
        streaming: bool,
    ) -> bool {
        let streaming_stopped = self.was_streaming && !streaming;
        self.was_streaming = streaming;
        let needs_completion_reset =
            !streaming && (self.settled_source_len > 0 || self.parsed_was_merged);
        if self.revision == Some(revision) && !streaming_stopped && !needs_completion_reset {
            return false;
        }
        self.revision = Some(revision);
        if !streaming {
            self.reset_settled();
        } else if self.settled_source_len > 0
            && (self.settled_epoch != Some(epoch)
                || source.len() <= self.settled_source_len
                || !source.is_char_boundary(self.settled_source_len)
                || self.suffix_failed_epoch == Some(epoch))
        {
            self.reset_settled();
        }
        if !source.is_empty() && source.len() <= MAX_MARKDOWN_BYTES && !needs_completion_reset {
            let exact = match self.parsed_meta {
                Some(meta) if meta.epoch == epoch => source.len() == meta.byte_len,
                Some(_) => self.parsed_source.as_deref() == Some(source),
                None => false,
            };
            if exact {
                self.parsed_meta = Some(PrefixMeta {
                    epoch,
                    byte_len: source.len(),
                });
                return false;
            }
        }
        // Headless UI fixtures exercise the same validated DTO without starting
        // real sandboxes. Native containment remains an independent gate.
        if source.len() > MAX_MARKDOWN_BYTES {
            self.reset_settled();
            self.parsed = None;
            self.parsed_meta = None;
            self.parsed_source = None;
            self.parsed_was_merged = false;
            return true;
        }
        let settled_len = if streaming
            && self.settled_source_len > 0
            && self.settled_source_len < source.len()
            && self.settled_epoch == Some(epoch)
            && self.suffix_failed_epoch != Some(epoch)
        {
            self.settled_source_len
        } else {
            0
        };
        let suffix = &source[settled_len..];
        let mut decoded = wire::decode(suffix, &super::parse_wire(suffix)).map(Arc::new);
        let mut used_settled_len = settled_len;
        if decoded.is_none() && settled_len > 0 {
            self.reset_settled();
            self.suffix_failed_epoch = Some(epoch);
            used_settled_len = 0;
            decoded = wire::decode(source, &super::parse_wire(source)).map(Arc::new);
        }
        let Some(raw_doc) = decoded else {
            self.reset_settled();
            self.parsed = None;
            self.parsed_meta = None;
            self.parsed_source = None;
            self.parsed_was_merged = false;
            return true;
        };
        let rebased = super::rebase_document(raw_doc, used_settled_len);
        let merged = if used_settled_len > 0 {
            self.parsed_was_merged = true;
            self.parsed_source = None;
            Arc::new(super::ParsedDocument::from_parts(
                &self.settled_parts,
                Arc::clone(&rebased),
            ))
        } else {
            self.parsed_was_merged = false;
            self.parsed_source = Some(Arc::from(source));
            Arc::new(super::ParsedDocument::from_single(Arc::clone(&rebased)))
        };
        self.parsed_meta = Some(PrefixMeta {
            epoch,
            byte_len: source.len(),
        });
        self.parsed = Some(merged);
        if streaming
            && self.suffix_failed_epoch != Some(epoch)
            && let Some((new_settled, newly_settled)) = super::extract_settled_prefix(
                &source[used_settled_len..],
                used_settled_len,
                &rebased,
            )
        {
            self.settled_source_len = new_settled;
            self.settled_epoch = Some(epoch);
            self.settled_parts.push(newly_settled);
        }
        true
    }

    pub(in crate::window::transcript) fn refresh(
        &mut self,
        ui: &egui::Ui,
        revision: u64,
        epoch: u64,
        source: &str,
        streaming: bool,
    ) -> bool {
        #[cfg(test)]
        if !self.asynchronous_fixture {
            return self.refresh_fixture(ui, revision, epoch, source, streaming);
        }
        use crate::markdown_service::{Admission, DecodedStatus, Service};
        let mut changed = false;
        if let Some(service) = &self.service {
            let failed = service.cleanup_failed();
            changed = self.cleanup_failed != failed;
            self.cleanup_failed = failed;
        }
        let streaming_stopped = self.was_streaming && !streaming;
        self.was_streaming = streaming;
        let needs_completion_reset = !streaming
            && !self.failed
            && (self.settled_source_len > 0
                || self.ticket_is_suffix()
                || (self.parsed_was_merged && !self.request_dirty && self.ticket.is_none()));
        if self.revision != Some(revision) || streaming_stopped || needs_completion_reset {
            if self.begin_revision(revision, epoch, source, streaming)
                && let Some(service) = &self.service
                && let Some(ticket) = self.ticket.take()
            {
                service.release(ticket);
            }
            changed = true;
            if source.is_empty() || source.len() > MAX_MARKDOWN_BYTES {
                return changed;
            }
        }
        if let Some(service) = &self.service
            && let Some(ticket) = self.ticket
        {
            match service.poll_decoded::<wire::Document>(ticket) {
                DecodedStatus::Pending => {}
                DecodedStatus::Ready(layout) => {
                    let ticket_meta = self.ticket_meta.take();
                    let ticket_source = self.ticket_source.take();
                    service.release(ticket);
                    self.ticket = None;
                    if let (Some(t_meta), Some(t_source)) = (ticket_meta, ticket_source) {
                        if t_meta.settled_len == 0 {
                            let doc =
                                Arc::new(super::ParsedDocument::from_single(Arc::clone(&layout)));
                            self.parsed = Some(doc);
                            self.parsed_meta = Some(PrefixMeta {
                                epoch: t_meta.epoch,
                                byte_len: t_meta.full_len,
                            });
                            self.parsed_source = Some(Arc::clone(&t_source));
                            self.parsed_was_merged = false;
                            self.failed = false;
                            if streaming
                                && t_meta.epoch == epoch
                                && self.suffix_failed_epoch != Some(epoch)
                                && source.len() >= t_meta.full_len
                                && let Some((new_settled, newly_settled)) =
                                    super::extract_settled_prefix(&t_source, 0, &layout)
                            {
                                self.settled_source_len = new_settled;
                                self.settled_epoch = Some(epoch);
                                self.settled_parts = vec![newly_settled];
                            }
                        } else if !streaming
                            || t_meta.epoch != epoch
                            || t_meta.settled_len != self.settled_source_len
                            || self.settled_epoch != Some(epoch)
                            || source.len() < t_meta.full_len
                        {
                            self.reset_settled();
                            self.last_dispatch = None;
                            self.dispatched_len = 0;
                            self.request_dirty = true;
                        } else {
                            let rebased = super::rebase_document(layout, t_meta.settled_len);
                            let doc = Arc::new(super::ParsedDocument::from_parts(
                                &self.settled_parts,
                                Arc::clone(&rebased),
                            ));
                            self.parsed = Some(doc);
                            self.parsed_meta = Some(PrefixMeta {
                                epoch: t_meta.epoch,
                                byte_len: t_meta.full_len,
                            });
                            self.parsed_source = None;
                            self.parsed_was_merged = true;
                            self.failed = false;
                            if self.suffix_failed_epoch != Some(epoch)
                                && let Some((new_settled, newly_settled)) =
                                    super::extract_settled_prefix(
                                        &t_source,
                                        t_meta.settled_len,
                                        &rebased,
                                    )
                            {
                                self.settled_source_len = new_settled;
                                self.settled_parts.push(newly_settled);
                            }
                        }
                    } else {
                        service.reject();
                        self.reset_settled();
                        self.parsed = None;
                        self.parsed_meta = None;
                        self.parsed_source = None;
                        self.parsed_was_merged = false;
                        self.failed = true;
                        self.request_dirty = false;
                    }
                    changed = true;
                }
                DecodedStatus::Failed => {
                    let was_suffix = self.ticket_meta.take().is_some_and(|m| m.settled_len > 0);
                    let unavailable = service.unavailable();
                    service.release(ticket);
                    self.ticket_source = None;
                    self.ticket = None;
                    self.reset_settled();
                    self.parsed = None;
                    self.parsed_meta = None;
                    self.parsed_source = None;
                    self.parsed_was_merged = false;
                    if was_suffix && !unavailable {
                        self.suffix_failed_epoch = Some(epoch);
                        self.last_dispatch = None;
                        self.dispatched_len = 0;
                        self.failed = false;
                        self.request_dirty = true;
                    } else {
                        self.failed = true;
                        self.request_dirty = false;
                        ui.ctx().request_repaint_after(Duration::from_secs(5));
                    }
                    changed = true;
                }
            }
        }
        if self.ticket.is_none() && !self.failed && self.request_dirty {
            let now = Instant::now();
            if let Some(delay) = coalesce_delay(
                streaming,
                self.last_dispatch,
                now,
                self.dispatched_len,
                source,
            ) {
                ui.ctx().request_repaint_after(delay);
                return changed;
            }
            let use_suffix = streaming
                && self.settled_source_len > 0
                && self.settled_source_len < source.len()
                && self.settled_epoch == Some(epoch)
                && self.suffix_failed_epoch != Some(epoch)
                && source.is_char_boundary(self.settled_source_len);
            if !use_suffix && self.settled_source_len > 0 {
                self.reset_settled();
            }
            let settled_len = if use_suffix {
                self.settled_source_len
            } else {
                0
            };
            let Some(service) = Service::get_or_init(&mut self.service, ui.ctx()) else {
                // Recovered messages can precede the asynchronously prepared
                // broker image. Startup will repaint when it becomes available.
                return changed;
            };
            let request_source: Arc<str> = Arc::from(&source[settled_len..]);
            match service.request_decoded(Arc::clone(&request_source), decode_wire) {
                Admission::Admitted(ticket) => {
                    self.ticket = Some(ticket);
                    self.ticket_meta = Some(TicketMeta {
                        epoch,
                        full_len: source.len(),
                        settled_len,
                    });
                    self.ticket_source = Some(request_source);
                    self.request_dirty = false;
                    self.last_dispatch = Some(now);
                    self.dispatched_len = source.len();
                }
                Admission::InvalidInput | Admission::Unavailable => {
                    self.reset_settled();
                    self.failed = true;
                    self.request_dirty = false;
                    changed = true;
                }
                Admission::Busy => {
                    // Backpressure is temporary. Retry admission on an upcoming frame
                    // without retaining an extra source clone or restarting a failed worker.
                    ui.ctx().request_repaint_after(Duration::from_millis(25));
                }
            }
        }
        changed
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(service) = &self.service
            && let Some(ticket) = self.ticket.take()
        {
            service.release(ticket);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        markdown_service::Service,
        window::{State, client, mpsc, startup_tests, transcript::Role},
    };
    use egui_kittest::Harness;

    #[test]
    fn prefix_extension_retains_parsed_layout_and_active_ticket() {
        let mut pending = Pending::default();
        let first = "# Title\n";
        assert!(pending.begin_revision(1, 0, first, true));
        assert!(pending.request_dirty);

        // Simulate dispatch of the first ticket and completion of parsed prefix.
        pending.ticket_meta = Some(TicketMeta {
            epoch: 0,
            full_len: first.len(),
            settled_len: 0,
        });
        pending.ticket_source = Some(Arc::from(first));
        pending.request_dirty = false;
        let wire_bytes = super::super::parse_wire(first);
        pending.parsed = wire::decode(first, &wire_bytes)
            .map(Arc::new)
            .map(super::super::ParsedDocument::from_single)
            .map(Arc::new);
        pending.parsed_meta = Some(PrefixMeta {
            epoch: 0,
            byte_len: first.len(),
        });
        pending.ticket_meta = None;
        pending.parsed_source = pending.ticket_source.take();

        // Dispatch a second ticket, then extend the stream again while in flight.
        let second = "# Title\n**bold**";
        assert!(pending.begin_revision(2, 0, second, true));
        pending.ticket_meta = Some(TicketMeta {
            epoch: 0,
            full_len: second.len(),
            settled_len: 0,
        });
        pending.ticket_source = Some(Arc::from(second));
        pending.request_dirty = false;

        let third = "# Title\n**bold** tail";
        assert!(!pending.begin_revision(3, 0, third, true));
        assert_eq!(pending.ticket_source.as_deref(), Some(second));
        assert!(pending.request_dirty);
        assert_eq!(
            pending.parsed_for(0, third).map(|(_, len)| len),
            Some(first.len())
        );

        // Same-epoch check is O(1) via (epoch, byte_len) without needing parsed_source.
        pending.parsed_source = None;
        assert_eq!(
            pending.parsed_for(0, third).map(|(_, len)| len),
            Some(first.len())
        );
        // Epoch change without parsed_source fails closed; with parsed_source, falls back to starts_with.
        assert!(pending.parsed_for(1, third).is_none());
        pending.parsed_source = Some(Arc::from(first));
        assert_eq!(
            pending.parsed_for(1, third).map(|(_, len)| len),
            Some(first.len())
        );
        assert!(!pending.begin_revision(4, 1, third, true));
        assert_eq!(
            pending.parsed_meta,
            Some(PrefixMeta {
                epoch: 1,
                byte_len: first.len(),
            })
        );

        // Non-prefix edit with incremented epoch invalidates both the retained prefix and active ticket,
        // even when the replacement text is longer than the previous prefix.
        let replaced = "Completely replaced and much longer than before";
        assert!(pending.begin_revision(5, 2, replaced, true));
        assert!(pending.ticket_source.is_none());
        assert!(pending.ticket_meta.is_none());
        assert!(pending.parsed.is_none());
        assert!(pending.parsed_meta.is_none());
        assert!(pending.parsed_source.is_none());
        assert!(pending.request_dirty);
    }

    #[test]
    fn settled_prefix_dispatches_only_suffix_and_reconciles_full_doc_on_completion()
    -> std::io::Result<()> {
        let mut initial = Pending::default();
        initial.asynchronous_fixture = true;
        let mut harness = Harness::builder().with_size([200.0, 100.0]).build_ui_state(
            |ui,
             (pending, rev, epoch, source, streaming, responder): &mut (
                Pending,
                u64,
                u64,
                String,
                bool,
                Option<_>,
            )| {
                if pending.service.is_none() {
                    *responder = Some(Service::fixture(ui.ctx()));
                    let _ = Service::get_or_init(&mut pending.service, ui.ctx());
                    return;
                }
                let _ = pending.refresh(ui, *rev, *epoch, source, *streaming);
            },
            (
                initial,
                1,
                0,
                "See [ref] here.\n\nActive".to_owned(),
                true,
                None,
            ),
        );
        harness.step();
        harness.step();
        let respond = harness
            .state()
            .5
            .as_ref()
            .ok_or_else(|| std::io::Error::other("missing responder"))?;
        assert_eq!(&*respond()?, "See [ref] here.\n\nActive");
        harness.step();
        assert_eq!(
            harness.state().0.settled_source_len,
            "See [ref] here.\n\n".len()
        );

        // Append into the unsettled tail and bypass coalesce delay deterministically.
        harness.state_mut().0.last_dispatch = Some(Instant::now() - Duration::from_secs(1));
        harness.state_mut().1 = 2;
        harness.state_mut().3.push_str(" tail");
        harness.step();
        let respond = harness
            .state()
            .5
            .as_ref()
            .ok_or_else(|| std::io::Error::other("missing responder"))?;
        assert_eq!(&*respond()?, "Active tail");
        harness.step();
        let full_streaming = harness.state().3.clone();
        let (doc, parsed_len) = harness
            .state()
            .0
            .parsed_for(0, &full_streaming)
            .ok_or_else(|| std::io::Error::other("missing merged doc"))?;
        assert_eq!(parsed_len, full_streaming.len());
        let tail_offset = full_streaming
            .find("tail")
            .ok_or_else(|| std::io::Error::other("missing tail"))?;
        assert!(doc.segments().any(|seg| {
            matches!(seg, wire::Segment::Text(text) if text.source_map.covers_exact(&(tail_offset..tail_offset + 4)))
        }));

        // Appending trailing link definition and ending streaming resets settled_source_len = 0
        // and dispatches one final full-document parse so `[ref]` resolves identically.
        harness.state_mut().1 = 3;
        harness
            .state_mut()
            .3
            .push_str("\n\n[ref]: https://example.com");
        harness.state_mut().4 = false;
        harness.step();
        assert_eq!(harness.state().0.settled_source_len, 0);
        let respond = harness
            .state()
            .5
            .as_ref()
            .ok_or_else(|| std::io::Error::other("missing responder"))?;
        let final_source = harness.state().3.clone();
        assert_eq!(&*respond()?, final_source.as_str());
        harness.step();
        let (final_doc, _) = harness
            .state()
            .0
            .parsed_for(0, &final_source)
            .ok_or_else(|| std::io::Error::other("missing final doc"))?;
        let rendered: String = final_doc
            .segments()
            .filter_map(|seg| match seg {
                wire::Segment::Text(text) => Some(text.text.as_str()),
                wire::Segment::Image(_) => None,
            })
            .collect();
        let expected_full = wire::decode(&final_source, &super::super::parse_wire(&final_source))
            .ok_or_else(|| std::io::Error::other("expected valid full doc"))?;
        let expected_rendered: String = expected_full
            .segments
            .iter()
            .filter_map(|seg| match seg {
                wire::Segment::Text(text) => Some(text.text.as_str()),
                wire::Segment::Image(_) => None,
            })
            .collect();
        assert_eq!(rendered, expected_rendered);
        assert!(rendered.contains("See ref here."));
        assert!(!rendered.contains("[ref]"));
        drop(harness);
        Ok(())
    }

    #[test]
    fn settled_prefix_fails_closed_on_epoch_change_shrink_and_suffix_failure() -> std::io::Result<()>
    {
        // 1. Epoch change and source shrink reset settled_source_len cleanly.
        let mut pending = Pending::default();
        pending.settled_source_len = 16;
        pending.settled_epoch = Some(0);
        assert!(pending.begin_revision(1, 0, "short", true));
        assert_eq!(pending.settled_source_len, 0);

        pending.settled_source_len = 16;
        pending.settled_epoch = Some(0);
        assert!(pending.begin_revision(2, 1, "much longer than 16 bytes", true));
        assert_eq!(pending.settled_source_len, 0);

        // 2. Suffix failure resets settled_source_len = 0 and falls back to full-document dispatch.
        let mut initial = Pending::default();
        initial.asynchronous_fixture = true;
        let mut harness = Harness::builder().with_size([200.0, 100.0]).build_ui_state(
            |ui, (pending, rev, source, stepper): &mut (Pending, u64, String, Option<_>)| {
                if pending.service.is_none() {
                    let (service, step) = Service::custom_responder(ui.ctx(), |src, _| {
                        if src.starts_with("Para 1") {
                            super::super::parse_wire(src)
                        } else {
                            // Empty/corrupt packet on suffix-only dispatch triggers DecodedStatus::Failed
                            // inside the decoder without rejecting the worker session.
                            Vec::new()
                        }
                    });
                    pending.service = Some(service);
                    *stepper = Some(step);
                }
                let _ = pending.refresh(ui, *rev, 0, source, true);
            },
            (initial, 1, "Para 1\n\nPara 2".to_owned(), None),
        );
        harness.step();
        if let Some(step) = harness.state_mut().3.as_mut() {
            assert_eq!(&*step()?, "Para 1\n\nPara 2");
        }
        harness.step();
        assert_eq!(harness.state().0.settled_source_len, "Para 1\n\n".len());

        // Trigger suffix dispatch that fails decoding; resets settled_source_len = 0 and falls back to plain source.
        harness.state_mut().0.last_dispatch = Some(Instant::now() - Duration::from_secs(1));
        harness.state_mut().1 = 2;
        harness.state_mut().2.push_str(" extended");
        harness.step();
        if let Some(step) = harness.state_mut().3.as_mut() {
            assert_eq!(&*step()?, "Para 2 extended");
        }
        harness.step();
        assert_eq!(harness.state().0.settled_source_len, 0);
        assert!(harness.state().0.failed());
        assert!(
            harness
                .state()
                .0
                .parsed_for(0, &harness.state().2)
                .is_none()
        );
        drop(harness);

        // 3. Mismatched in-flight suffix completion resets settled_source_len = 0 and dispatches full-doc.
        let mut initial2 = Pending::default();
        initial2.asynchronous_fixture = true;
        let mut harness2 = Harness::builder().with_size([200.0, 100.0]).build_ui_state(
            |ui,
             (pending, rev, source, streaming, responder): &mut (
                Pending,
                u64,
                String,
                bool,
                Option<_>,
            )| {
                if pending.service.is_none() {
                    *responder = Some(Service::fixture(ui.ctx()));
                    let _ = Service::get_or_init(&mut pending.service, ui.ctx());
                    return;
                }
                let _ = pending.refresh(ui, *rev, 0, source, *streaming);
            },
            (initial2, 1, "Para 1\n\nPara 2".to_owned(), true, None),
        );
        harness2.step();
        harness2.step();
        if let Some(responder) = harness2.state().4.as_ref() {
            assert_eq!(&*responder()?, "Para 1\n\nPara 2");
        }
        harness2.step();
        assert_eq!(harness2.state().0.settled_source_len, "Para 1\n\n".len());
        harness2.state_mut().0.last_dispatch = Some(Instant::now() - Duration::from_secs(1));
        harness2.state_mut().1 = 2;
        harness2.state_mut().2.push_str(" tail");
        harness2.step();
        if let Some(responder) = harness2.state().4.as_ref() {
            assert_eq!(&*responder()?, "Para 2 tail");
        }
        // Corrupt settled_source_len before polling ready to exercise fail-closed fallback.
        harness2.state_mut().0.settled_source_len = 1;
        harness2.step();
        assert_eq!(harness2.state().0.settled_source_len, 0);
        assert!(!harness2.state().0.failed());
        let full = harness2.state().2.clone();
        if let Some(responder) = harness2.state().4.as_ref() {
            assert_eq!(&*responder()?, full.as_str());
        }
        harness2.step();
        assert_eq!(
            harness2.state().0.parsed_for(0, &full).map(|(_, len)| len),
            Some(full.len())
        );
        drop(harness2);
        Ok(())
    }

    #[test]
    fn adaptive_stream_coalesce_window_scales_with_length_and_enforces_paragraph_floor() {
        assert_eq!(stream_coalesce_window(0), Duration::from_millis(80));
        assert_eq!(
            stream_coalesce_window(STREAM_COALESCE_MEDIUM_BYTES - 1),
            Duration::from_millis(80)
        );
        assert_eq!(
            stream_coalesce_window(STREAM_COALESCE_MEDIUM_BYTES),
            Duration::from_millis(160)
        );
        assert_eq!(
            stream_coalesce_window(STREAM_COALESCE_LARGE_BYTES - 1),
            Duration::from_millis(160)
        );
        assert_eq!(
            stream_coalesce_window(STREAM_COALESCE_LARGE_BYTES),
            Duration::from_millis(280)
        );

        let start = Instant::now();
        let small = "abc";
        assert_eq!(
            coalesce_delay(false, Some(start), start, 0, small),
            None,
            "non-streaming must dispatch immediately"
        );
        assert_eq!(
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(30),
                0,
                small
            ),
            Some(Duration::from_millis(50))
        );

        let medium_plain = "x".repeat(STREAM_COALESCE_MEDIUM_BYTES);
        assert_eq!(
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(100),
                0,
                &medium_plain,
            ),
            Some(Duration::from_millis(60))
        );
        assert_eq!(
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(160),
                0,
                &medium_plain,
            ),
            None
        );

        // Paragraph break fast-dispatch still honors the 80 ms floor.
        let mut medium_break = "x".repeat(STREAM_COALESCE_MEDIUM_BYTES);
        medium_break.push_str("\n\nnext");
        assert_eq!(
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(50),
                STREAM_COALESCE_MEDIUM_BYTES,
                &medium_break,
            ),
            Some(Duration::from_millis(30))
        );
        for elapsed_ms in [80, 81, 159] {
            assert_eq!(
                coalesce_delay(
                    true,
                    Some(start),
                    start + Duration::from_millis(elapsed_ms),
                    STREAM_COALESCE_MEDIUM_BYTES,
                    &medium_break,
                ),
                None
            );
        }

        let large_plain = "界".repeat(STREAM_COALESCE_LARGE_BYTES / 3 + 1);
        assert_eq!(
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(200),
                3,
                &large_plain,
            ),
            Some(Duration::from_millis(80))
        );
        assert_eq!(
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(280),
                3,
                &large_plain,
            ),
            None
        );
    }

    #[test]
    fn adaptive_stream_coalesce_detects_only_new_complete_crlf_paragraphs() {
        let start = Instant::now();
        let mut partial = "界".repeat(STREAM_COALESCE_MEDIUM_BYTES.div_ceil(3));
        partial.push_str("\r\n\r");
        let dispatched_len = partial.len();
        let delay = |elapsed_ms, dispatched_len, source: &str| {
            coalesce_delay(
                true,
                Some(start),
                start + Duration::from_millis(elapsed_ms),
                dispatched_len,
                source,
            )
        };
        assert_eq!(
            delay(100, dispatched_len - 1, &partial),
            Some(Duration::from_millis(60))
        );
        partial.push('\n');
        assert_eq!(
            delay(50, dispatched_len, &partial),
            Some(Duration::from_millis(30))
        );
        assert_eq!(delay(100, dispatched_len, &partial), None);

        let dispatched_len = partial.len();
        partial.push_str("新しい本文\r\n次の行");
        assert_eq!(
            delay(100, dispatched_len, &partial),
            Some(Duration::from_millis(60))
        );
    }

    #[test]
    fn adaptive_stream_coalesce_dispatches_space_and_tab_blank_lines() {
        let start = Instant::now();
        let now = start + Duration::from_millis(100);
        let mut source = "界".repeat(STREAM_COALESCE_MEDIUM_BYTES.div_ceil(3));
        source.push_str("\r\n \t");
        let dispatched_len = source.len();
        for (tail, expected) in [
            ("\r", Some(Duration::from_millis(60))),
            ("\r\n次", None),
            ("\n次", None),
            ("本文\r\n", Some(Duration::from_millis(60))),
            ("\u{a0}\r\n", Some(Duration::from_millis(60))),
        ] {
            source.truncate(dispatched_len);
            source.push_str(tail);
            assert_eq!(
                coalesce_delay(true, Some(start), now, dispatched_len, &source),
                expected
            );
        }
    }

    #[test]
    fn markdown_async_configuration_formats_before_model_preparation() -> std::io::Result<()> {
        let source = "# Heading 界\n\nA **bold** answer 🌱.";
        for failed in [false, true] {
            let (request, directory) = startup_tests::fixture_with_broker(true)?;
            let (commands, _incoming) = mpsc::channel();
            let (events, incoming_events) = client::event_channel();
            let mut state = State::pending_startup(commands, incoming_events, request);
            drop(events);
            state.input = "Draft while formatting starts".into();
            state.transcript.push(Role::Assistant, source.to_owned());
            state
                .transcript
                .push(Role::Assistant, "**Offscreen**".into());
            for message in &mut state.transcript.messages {
                message.markdown.asynchronous_fixture = true;
            }
            let mut chat = Harness::builder()
                .with_size([640.0, 80.0])
                .with_context_setup(crate::window::configure_test_context)
                .build_ui_state(
                    |ui, state: &mut State| {
                        egui::ScrollArea::vertical().show_viewport(ui, |ui, viewport| {
                            state.transcript.show(ui, 600.0, viewport, None, false);
                        });
                    },
                    state,
                );
            chat.step();
            chat.step();
            chat.step();
            assert!(!chat.state().transcript.messages[0].markdown.failed());
            assert_eq!(
                chat.state().transcript.messages[0]
                    .cache
                    .as_ref()
                    .and_then(crate::window::transcript::LayoutCache::first_text)
                    .map(|text| text.body.job.text.as_str()),
                Some(source)
            );
            assert!(
                chat.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay
                    > Duration::from_millis(16)
            );
            let respond = Service::fixture(&chat.ctx);
            chat.step();
            let context = chat.ctx.clone();
            chat.state_mut().poll_startup(&context);
            chat.state_mut().drain_events();
            assert!(chat.state().startup_request.is_some());
            assert!(chat.state().startup.is_none() && chat.state().worker.is_none());
            assert!(!chat.state().warning && chat.state().speech.is_none());
            assert_eq!(chat.state().input, "Draft while formatting starts");
            assert!(chat.state().markdown_preparing(&context));
            assert!(
                chat.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay
                    > Duration::from_millis(16)
            );
            if failed {
                Service::get(&context)
                    .ok_or_else(|| std::io::Error::other("Missing parser"))?
                    .reject();
            } else {
                assert_eq!(&*respond()?, source);
                // Receiving a packet is insufficient: apply it and draw a frame.
                assert!(chat.state().markdown_preparing(&context));
            }
            assert!(context.has_requested_repaint());
            chat.step();
            let message = &chat.state().transcript.messages[0];
            assert_eq!(
                message
                    .cache
                    .as_ref()
                    .and_then(crate::window::transcript::LayoutCache::first_text)
                    .map(|text| text.body.job.text.as_str()),
                Some(if failed {
                    source
                } else {
                    "Heading 界\n\nA bold answer 🌱."
                })
            );
            assert_eq!(message.body.as_str(), source);
            assert_eq!(message.markdown.failed(), failed);
            assert!(!chat.state().markdown_preparing(&context));
            if !failed {
                assert!(chat.state().transcript.messages[1].markdown.changed());
                assert_eq!(&*respond()?, "**Offscreen**");
            }
            drop(chat);
            drop(respond);
            drop(context);
            std::fs::remove_dir_all(directory)?;
        }
        Ok(())
    }

    #[test]
    fn pending_admission_handles_invalid_busy_retry_and_unavailable() -> std::io::Result<()> {
        let mut initial = Pending::default();
        initial.asynchronous_fixture = true;
        let mut harness = Harness::builder().with_size([200.0, 100.0]).build_ui_state(
            |ui, (pending, source, responder, enabled): &mut (Pending, String, Option<_>, bool)| {
                if pending.service.is_none() {
                    *responder = Some(Service::fixture(ui.ctx()));
                    let _ = Service::get_or_init(&mut pending.service, ui.ctx());
                    return;
                }
                if *enabled {
                    let _ = pending.refresh(ui, 1, 0, source, false);
                }
            },
            (initial, "retryable markdown".to_owned(), None, false),
        );
        let respond =
            Service::get(&harness.ctx).ok_or_else(|| std::io::Error::other("missing service"))?;

        // Saturate MAX_REQUESTS before enabling refresh so Admission::Busy is hit deterministically.
        let mut fillers = Vec::new();
        while let crate::markdown_service::Admission::Admitted(t) = respond.request(Arc::from("f"))
        {
            fillers.push(t);
        }
        harness.state_mut().3 = true;
        harness.step();
        assert!(!harness.state().0.failed());
        assert!(harness.state().0.ticket.is_none());
        assert!(harness.state().0.request_dirty);
        assert!(harness.ctx.has_requested_repaint());

        // Drain and release one filler slot so Busy transitions into Admitted(ticket) on next step.
        if let Some(responder) = harness.state().2.as_ref() {
            let _ = responder();
        }
        if let Some(first) = fillers.pop() {
            respond.release(first);
        }
        harness.step();
        assert!(!harness.state().0.failed());
        assert!(harness.state().0.ticket.is_some());

        // InvalidInput (source > MAX_SOURCE_BYTES == MAX_MARKDOWN_BYTES) sets failed = true immediately.
        let oversized = "x".repeat(MAX_MARKDOWN_BYTES + 1);
        let mut invalid_init = Pending::default();
        invalid_init.asynchronous_fixture = true;
        invalid_init.service = Some(Arc::clone(&respond));
        invalid_init.revision = Some(9);
        invalid_init.request_dirty = true;
        let mut invalid_harness = Harness::builder().with_size([200.0, 100.0]).build_ui_state(
            move |ui, pending: &mut Pending| {
                let _ = pending.refresh(ui, 9, 0, &oversized, false);
            },
            invalid_init,
        );
        invalid_harness.step();
        assert!(invalid_harness.state().failed());
        assert!(!invalid_harness.state().request_dirty);

        // Unavailable fails permanently without remaining dirty.
        respond.reject();
        harness.state_mut().0.ticket = None;
        harness.state_mut().0.revision = None;
        harness.state_mut().1 = "after reject".to_owned();
        harness.step();
        assert!(harness.state().0.failed());
        assert!(!harness.state().0.request_dirty);
        drop(harness);
        Ok(())
    }

    #[test]
    fn pending_rejects_malformed_worker_packet_off_ui_thread() -> std::io::Result<()> {
        let mut initial = Pending::default();
        initial.asynchronous_fixture = true;
        let mut harness = Harness::builder().with_size([200.0, 100.0]).build_ui_state(
            |ui, (pending, source, stepper): &mut (Pending, String, Option<_>)| {
                if pending.service.is_none() {
                    let (service, step) =
                        Service::custom_responder(ui.ctx(), |_, _| b"BAD".to_vec());
                    pending.service = Some(service);
                    *stepper = Some(step);
                }
                let _ = pending.refresh(ui, 1, 0, source, false);
            },
            (initial, "**valid**".to_owned(), None),
        );
        harness.step();
        let service =
            Service::get(&harness.ctx).ok_or_else(|| std::io::Error::other("missing service"))?;
        assert!(harness.state().0.ticket.is_some());
        if let Some(step) = harness.state_mut().2.as_mut() {
            let _ = step()?;
        }
        assert!(service.unavailable());
        harness.step();
        assert!(harness.state().0.failed());
        assert!(harness.state().0.parsed.is_none());
        assert!(harness.state().0.ticket.is_none());
        drop(harness);
        Ok(())
    }
}
