//! Offline process ownership and bounded transport for untrusted Markdown parsing.
#![forbid(unsafe_code)]
#![cfg_attr(
    test,
    allow(
        dead_code,
        reason = "Headless presentation fixtures use validated parser packets without launching a real MXC process; the transport has separate framing controls."
    )
)]

use crate::isolated_worker::WorkerSlot;
use crate::window::transcript::formatting::wire;
use bonsai_markdown_wire::{MAX_MARKDOWN_BYTES, MAX_SVG_BYTES};
use bonsai_windows_process::OwnedProcess;
use eframe::egui;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

mod ownership;
mod protocol;
mod raster;

pub(crate) use bonsai_markdown_wire::MAX_RASTER_DIMENSION;
pub(crate) use raster::{DecodedRaster, decode_raster};

const MAX_REQUESTS: usize = 32;
const POLL: Duration = Duration::from_millis(25);
const STARTUP_LIMIT: Duration = Duration::from_secs(10);
const REQUEST_LIMIT: Duration = Duration::from_secs(2);
const CLEANUP_LIMIT: Duration = Duration::from_secs(5);
const MAX_WORKER_RESTARTS: usize = 2;
const STORAGE_CHECK_INTERVAL_POLLS: u32 = 10;

static SLOT: WorkerSlot = WorkerSlot::new();

/// Session-local identity for a bounded parse or raster request.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Ticket(u64);

/// Outcome of attempting to admit a bounded parse or raster request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Admission {
    /// Request was queued with a live request identity.
    Admitted(Ticket),
    /// Queue is temporarily full; caller may retry on a later frame.
    Busy,
    /// Input exceeded static size or dimension bounds and must not be retried.
    InvalidInput,
    /// Worker session or sandbox slot is permanently unavailable.
    Unavailable,
}

/// Untrusted transport bytes still require the caller's independent typed validation.
#[derive(Clone)]
pub(crate) enum Status {
    /// Parsing or rasterization has not completed; the UI keeps its current presentation.
    Pending,
    /// A bounded response belonging to the requested revision.
    Ready(Arc<[u8]>),
    /// Admission, transport, worker execution or cleanup failed for this session.
    Failed,
}

/// Parent-validated, off-UI-thread decoded Markdown result for a ticket.
#[derive(Clone)]
pub(crate) enum DecodedStatus<T> {
    /// Parsing and parent validation have not completed yet.
    Pending,
    /// Parent-validated decoded document belonging to the requested revision.
    Ready(Arc<T>),
    /// Admission, transport, parent validation, worker execution, or cleanup failed.
    Failed,
}

#[derive(Clone)]
enum TicketState {
    Pending,
    ReadyBytes(Arc<[u8]>),
    ReadyDecoded(Arc<wire::Document>),
    Failed,
}

enum RequestKind {
    Markdown {
        source: Arc<str>,
        decode: bool,
    },
    Rasterize {
        max_width: u32,
        max_height: u32,
        svg: Arc<str>,
    },
}

struct Request {
    ticket: Ticket,
    kind: RequestKind,
}

#[derive(Default)]
struct State {
    next: u64,
    ready: bool,
    failed: bool,
    results: BTreeMap<Ticket, TicketState>,
}

#[derive(Default)]
struct Shared {
    cancelled: AtomicBool,
    warmup: AtomicBool,
    cleanup_failed: AtomicBool,
    repaint: Mutex<Option<egui::Context>>,
    state: Mutex<State>,
}

impl Shared {
    fn set_repaint(&self, context: egui::Context) {
        *self
            .repaint
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(context);
    }

    fn request_repaint(&self) {
        let context = self
            .repaint
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(context) = context {
            context.request_repaint();
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn ready(&self) {
        self.state().ready = true;
    }

    fn fail(&self) {
        let mut state = self.state();
        state.failed = true;
        for status in state.results.values_mut() {
            if matches!(status, TicketState::Pending) {
                *status = TicketState::Failed;
            }
        }
        drop(state);
        self.request_repaint();
    }

    fn reject(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.fail();
    }

    fn fail_ticket(&self, ticket: Ticket) {
        let mut state = self.state();
        let mut updated = false;
        if let Some(status) = state.results.get_mut(&ticket)
            && matches!(status, TicketState::Pending)
        {
            *status = TicketState::Failed;
            updated = true;
        }
        drop(state);
        if updated {
            self.request_repaint();
        }
    }

    fn pending(&self, ticket: Ticket) -> bool {
        self.state()
            .results
            .get(&ticket)
            .is_some_and(|status| matches!(status, TicketState::Pending))
    }

    fn complete(&self, ticket: Ticket, bytes: Vec<u8>) {
        self.set_ticket_state(ticket, TicketState::ReadyBytes(bytes.into()));
    }

    fn complete_decoded(&self, ticket: Ticket, decoded: Arc<wire::Document>) {
        self.set_ticket_state(ticket, TicketState::ReadyDecoded(decoded));
    }

    fn set_ticket_state(&self, ticket: Ticket, next_state: TicketState) {
        let mut state = self.state();
        if state.failed || self.cancelled.load(Ordering::Acquire) {
            return;
        }
        let mut updated = false;
        if let Some(status) = state.results.get_mut(&ticket) {
            *status = next_state;
            updated = true;
        }
        drop(state);
        if updated {
            self.request_repaint();
        }
    }
}

/// Context-owned single-worker Markdown transport with no parser in the UI.
pub(crate) struct Service {
    shared: Arc<Shared>,
    requests: SyncSender<Request>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Service {
    #[cfg(test)]
    fn inert(context: &egui::Context) -> (Arc<Self>, Receiver<Request>) {
        let (requests, pending) = mpsc::sync_channel(MAX_REQUESTS);
        let shared = Arc::new(Shared::default());
        shared.set_repaint(context.clone());
        let service = Arc::new(Self {
            shared,
            requests,
            worker: Mutex::new(None),
        });
        context.data_mut(|data| {
            data.insert_temp(
                egui::Id::unique("offline-markdown-service"),
                Arc::clone(&service),
            );
        });
        (service, pending)
    }

    #[cfg(test)]
    pub(crate) fn custom_responder<T: FnMut(&str, Option<(u32, u32)>) -> Vec<u8>>(
        context: &egui::Context,
        mut reply: T,
    ) -> (
        Arc<Self>,
        impl FnMut() -> std::io::Result<Arc<str>> + use<T>,
    ) {
        let (service, pending) = Self::inert(context);
        service.shared.ready();
        let responder_service = Arc::clone(&service);
        let step = move || {
            let request = pending.try_recv().map_err(std::io::Error::other)?;
            match request.kind {
                RequestKind::Markdown { source, decode } => {
                    let payload = reply(&source, None);
                    complete_markdown_response(
                        &responder_service,
                        request.ticket,
                        &source,
                        decode,
                        payload,
                    );
                    Ok(source)
                }
                RequestKind::Rasterize {
                    max_width,
                    max_height,
                    svg,
                } => {
                    let payload = reply(&svg, Some((max_width, max_height)));
                    responder_service.shared.complete(request.ticket, payload);
                    Ok(svg)
                }
            }
        };
        (service, step)
    }

    #[cfg(test)]
    pub(crate) fn fixture(
        context: &egui::Context,
    ) -> impl Fn() -> std::io::Result<Arc<str>> + use<> {
        let (service, pending) = Self::inert(context);
        service.shared.ready();
        move || {
            let request = pending.try_recv().map_err(std::io::Error::other)?;
            match request.kind {
                RequestKind::Markdown { source, decode } => {
                    let payload = bonsai_markdown::parse(&source);
                    complete_markdown_response(&service, request.ticket, &source, decode, payload);
                    Ok(source)
                }
                RequestKind::Rasterize {
                    max_width,
                    max_height,
                    svg,
                } => {
                    service.shared.complete(
                        request.ticket,
                        bonsai_markdown::rasterize(&svg, max_width, max_height),
                    );
                    Ok(svg)
                }
            }
        }
    }

    /// Starts the sandbox without a parse request; true means handshake pending.
    /// Terminal formatting failure lets independent model preparation continue.
    pub(crate) fn warm_up(&self) -> bool {
        self.shared.warmup.store(true, Ordering::Release);
        let state = self.shared.state();
        !state.ready
            && !state.failed
            && !self.shared.cancelled.load(Ordering::Acquire)
            && !SLOT.is_closed()
    }

    /// Supplies the verified headless image after native startup prepares it.
    pub(crate) fn configure(context: &egui::Context, image: &Path) {
        context.data_mut(|data| {
            data.insert_temp(egui::Id::unique("offline-markdown-image"), image.to_owned());
        });
    }

    /// Separates a terminal session failure from transient queue backpressure.
    pub(crate) fn unavailable(&self) -> bool {
        let state = self.shared.state();
        let unavailable = state.failed || state.next == u64::MAX;
        drop(state);
        unavailable || self.shared.cancelled.load(Ordering::Acquire) || SLOT.is_closed()
    }
    /// Reuses one service for the native UI context; process setup stays off its thread.
    pub(crate) fn get(context: &egui::Context) -> Option<Arc<Self>> {
        context.data_mut(|data| {
            let identity = egui::Id::unique("offline-markdown-service");
            if let Some(service) = data.get_temp::<Arc<Self>>(identity) {
                return Some(service);
            }
            // Legacy launchers can prepare the broker after the first UI frame.
            // Restored messages wait without poisoning the parser session.
            let image = data.get_temp::<PathBuf>(egui::Id::unique("offline-markdown-image"))?;
            let service = Self::new(image, context.clone());
            data.insert_temp(identity, Arc::clone(&service));
            Some(service)
        })
    }

    /// Borrows a cached service handle or resolves and caches it from `context`.
    pub(crate) fn get_or_init<'a>(
        slot: &'a mut Option<Arc<Self>>,
        context: &egui::Context,
    ) -> Option<&'a Self> {
        // Polonius lets a warm slot lend directly while a cold slot ends the
        // borrow to resolve and cache the context service.
        if let Some(service) = slot.as_deref() {
            return Some(service);
        }
        *slot = Self::get(context);
        slot.as_deref()
    }

    fn new(image: PathBuf, context: egui::Context) -> Arc<Self> {
        let shared = Arc::new(Shared::default());
        shared.set_repaint(context);
        let (requests, pending) = mpsc::sync_channel(MAX_REQUESTS);
        let state = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("bonsai-markdown-supervisor".to_owned())
            .spawn(move || supervise(&state, &pending, &image));
        let worker = worker.map_or_else(
            |_| {
                shared.fail();
                None
            },
            Some,
        );
        Arc::new(Self {
            shared,
            requests,
            worker: Mutex::new(worker),
        })
    }

    /// Admits a bounded Markdown parse request without blocking the event loop.
    #[cfg(test)]
    pub(crate) fn request(&self, source: Arc<str>) -> Admission {
        if source.len() > MAX_MARKDOWN_BYTES {
            return Admission::InvalidInput;
        }
        self.admit(RequestKind::Markdown {
            source,
            decode: false,
        })
    }

    /// Admits a bounded Markdown parse request whose strict parent-side decoding
    /// runs on the supervisor worker thread before notifying the UI.
    pub(crate) fn request_decoded(&self, source: Arc<str>) -> Admission {
        if source.len() > MAX_MARKDOWN_BYTES {
            return Admission::InvalidInput;
        }
        self.admit(RequestKind::Markdown {
            source,
            decode: true,
        })
    }

    /// Admits a bounded offline SVG rasterization request without blocking the event loop.
    pub(crate) fn request_raster(
        &self,
        svg: Arc<str>,
        max_width: u32,
        max_height: u32,
    ) -> Admission {
        if svg.is_empty()
            || svg.len() > MAX_SVG_BYTES
            || !(1..=MAX_RASTER_DIMENSION).contains(&max_width)
            || !(1..=MAX_RASTER_DIMENSION).contains(&max_height)
        {
            return Admission::InvalidInput;
        }
        self.admit(RequestKind::Rasterize {
            max_width,
            max_height,
            svg,
        })
    }

    fn admit(&self, kind: RequestKind) -> Admission {
        if self.shared.cancelled.load(Ordering::Acquire) || SLOT.is_closed() {
            return Admission::Unavailable;
        }
        let mut state = self.shared.state();
        if state.failed {
            return Admission::Unavailable;
        }
        if state.results.len() >= MAX_REQUESTS {
            return Admission::Busy;
        }
        let Some(next) = state.next.checked_add(1) else {
            return Admission::Unavailable;
        };
        state.next = next;
        let ticket = Ticket(next);
        state.results.insert(ticket, TicketState::Pending);
        match self.requests.try_send(Request { ticket, kind }) {
            Ok(()) => {
                drop(state);
                Admission::Admitted(ticket)
            }
            Err(mpsc::TrySendError::Full(_)) => {
                state.results.remove(&ticket);
                Admission::Busy
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                state.results.remove(&ticket);
                drop(state);
                self.shared.fail();
                Admission::Unavailable
            }
        }
    }

    /// Polls a result without waiting; absent or released identities fail closed.
    pub(crate) fn poll(&self, ticket: Ticket) -> Status {
        match self.shared.state().results.get(&ticket).cloned() {
            Some(TicketState::Pending) => Status::Pending,
            Some(TicketState::ReadyBytes(bytes)) => Status::Ready(bytes),
            Some(TicketState::ReadyDecoded(_) | TicketState::Failed) | None => Status::Failed,
        }
    }

    /// Polls a parent-decoded Markdown document without running wire decoding on the UI thread.
    pub(crate) fn poll_decoded(&self, ticket: Ticket) -> DecodedStatus<wire::Document> {
        match self.shared.state().results.get(&ticket).cloned() {
            Some(TicketState::Pending) => DecodedStatus::Pending,
            Some(TicketState::ReadyDecoded(doc)) => DecodedStatus::Ready(doc),
            Some(TicketState::ReadyBytes(_) | TicketState::Failed) | None => DecodedStatus::Failed,
        }
    }

    /// Releases obsolete pending/results; queued obsolete sources are skipped before IPC.
    pub(crate) fn release(&self, ticket: Ticket) {
        let mut state = self.shared.state();
        state.results.remove(&ticket);
    }

    /// Closes the parsing session after independently detecting malformed output.
    pub(crate) fn reject(&self) {
        self.shared.reject();
    }

    /// Reports retained uncertain process/storage cleanup separately from a parse failure.
    pub(crate) fn cleanup_failed(&self) -> bool {
        self.shared.cleanup_failed.load(Ordering::Acquire)
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        self.shared.cancelled.store(true, Ordering::Release);
        if let Some(worker) = self
            .worker
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            let _joined = worker.join();
        }
    }
}

#[cfg(test)]
fn complete_markdown_response(
    service: &Service,
    ticket: Ticket,
    source: &str,
    decode: bool,
    payload: Vec<u8>,
) {
    if decode {
        if let Some(doc) = wire::decode(source, &payload) {
            service.shared.complete_decoded(ticket, Arc::new(doc));
        } else {
            service.shared.fail_ticket(ticket);
            service.reject();
        }
    } else {
        service.shared.complete(ticket, payload);
    }
}

struct SuperviseGuard<'a>(&'a Shared);

impl Drop for SuperviseGuard<'_> {
    fn drop(&mut self) {
        self.0.fail();
    }
}

fn finish_prepared_cleanup(
    mut prepared: ownership::Prepared,
    reader: Option<JoinHandle<()>>,
    need_quarantine: bool,
    shared: &Shared,
) -> bool {
    if need_quarantine {
        ownership::quarantine(prepared, reader);
        shared.cleanup_failed.store(true, Ordering::Release);
        false
    } else {
        if let Some(reader) = reader {
            let _joined = reader.join();
        }
        if prepared.cleanup().is_err() {
            shared.cleanup_failed.store(true, Ordering::Release);
            SLOT.close_admission();
            false
        } else {
            true
        }
    }
}

const fn can_restart_worker(
    protocol_error: bool,
    cleanup_ok: bool,
    cancelled: bool,
    slot_closed: bool,
    restarts: usize,
) -> bool {
    !protocol_error && cleanup_ok && !cancelled && !slot_closed && restarts < MAX_WORKER_RESTARTS
}

fn next_request(
    shared: &Shared,
    requests: &Receiver<Request>,
    allow_warmup: bool,
) -> Option<Request> {
    while !shared.cancelled.load(Ordering::Acquire) {
        if allow_warmup && shared.warmup.load(Ordering::Acquire) {
            return None;
        }
        match requests.recv_timeout(POLL) {
            Ok(request) if shared.pending(request.ticket) => return Some(request),
            Ok(_) | Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
    None
}

fn supervise(shared: &Shared, requests: &Receiver<Request>, image: &Path) {
    let _panic_guard = SuperviseGuard(shared);
    let mut first = next_request(shared, requests, true);
    if shared.cancelled.load(Ordering::Acquire)
        || (first.is_none() && !shared.warmup.load(Ordering::Acquire))
    {
        return;
    }
    let Ok(_active) = SLOT.acquire() else {
        return;
    };
    let mut restarts = 0_usize;
    let mut pending_retry: Option<Request> = None;
    loop {
        let initial = if restarts == 0 {
            first.take()
        } else if let Some(queued) = pending_retry.take() {
            Some(queued)
        } else {
            let Some(next) = next_request(shared, requests, false) else {
                break;
            };
            Some(next)
        };
        if shared.cancelled.load(Ordering::Acquire) {
            break;
        }
        let startup = Instant::now() + STARTUP_LIMIT;
        let Ok(prepared) = ownership::Prepared::new(image) else {
            break;
        };
        let (process, input, output) = match OwnedProcess::start_sandboxed_piped_minimal(
            &prepared.specification,
            &prepared.policy,
        ) {
            Ok(started) => started,
            Err(error) => {
                let _ = finish_prepared_cleanup(
                    prepared,
                    None,
                    bonsai_windows_process::process_start_cleanup_unconfirmed(&error),
                    shared,
                );
                break;
            }
        };
        let (commands, commands_rx) = mpsc::sync_channel(1);
        let (events_tx, events) = mpsc::sync_channel(1);
        let reader = thread::Builder::new()
            .name("bonsai-markdown-pipe".to_owned())
            .spawn(move || protocol::exchange(input, output, &commands_rx, &events_tx));
        let Ok(reader) = reader else {
            let _ = finish_prepared_cleanup(
                prepared,
                None,
                process.stop(CLEANUP_LIMIT).is_err(),
                shared,
            );
            break;
        };
        let startup_event = await_event(shared, &process, &prepared, &events, startup);
        let ready = matches!(startup_event, AwaitOutcome::Event(protocol::Event::Ready));
        let mut protocol_error = matches!(
            startup_event,
            AwaitOutcome::StorageExhausted | AwaitOutcome::Event(_)
        ) && !ready;
        if ready {
            shared.ready();
            let mut request = initial.or_else(|| next_request(shared, requests, false));
            while let Some(current) = request {
                if !shared.cancelled.load(Ordering::Acquire) && shared.pending(current.ticket) {
                    let ticket = current.ticket;
                    if prepared.check_storage_budget(&process).is_err() {
                        protocol_error = true;
                        shared.fail_ticket(ticket);
                        break;
                    }
                    let markdown_request = match &current.kind {
                        RequestKind::Markdown { source, decode } => {
                            Some((Arc::clone(source), *decode))
                        }
                        RequestKind::Rasterize { .. } => None,
                    };
                    if let Err(error) = commands.try_send(current) {
                        let unsent = match error {
                            mpsc::TrySendError::Full(unsent)
                            | mpsc::TrySendError::Disconnected(unsent) => unsent,
                        };
                        if restarts < MAX_WORKER_RESTARTS {
                            pending_retry = Some(unsent);
                        } else {
                            shared.fail_ticket(ticket);
                        }
                        break;
                    }
                    let deadline = Instant::now() + REQUEST_LIMIT;
                    match await_event(shared, &process, &prepared, &events, deadline) {
                        AwaitOutcome::Event(protocol::Event::Response(actual, bytes))
                            if actual == ticket =>
                        {
                            if let Some((source, decode)) = markdown_request {
                                if decode {
                                    if let Some(decoded) = wire::decode(&source, &bytes) {
                                        shared.complete_decoded(ticket, Arc::new(decoded));
                                    } else {
                                        protocol_error = true;
                                        shared.fail_ticket(ticket);
                                        shared.reject();
                                        break;
                                    }
                                } else {
                                    shared.complete(ticket, bytes);
                                }
                            } else {
                                shared.complete(ticket, bytes);
                            }
                        }
                        AwaitOutcome::Event(
                            protocol::Event::Response(_, _) | protocol::Event::Ready,
                        )
                        | AwaitOutcome::StorageExhausted => {
                            protocol_error = true;
                            shared.fail_ticket(ticket);
                            break;
                        }
                        AwaitOutcome::Closed => {
                            shared.fail_ticket(ticket);
                            break;
                        }
                    }
                }
                request = next_request(shared, requests, false);
            }
        } else if let Some(unserved) = initial {
            shared.fail_ticket(unserved.ticket);
        }
        if !protocol_error && prepared.check_storage_budget(&process).is_err() {
            protocol_error = true;
        }
        // Release channel waiters before terminating the exact process: a hostile
        // worker may have stalled either a pipe read or a pipe write.
        drop(commands);
        drop(events);
        let cleanup = Instant::now() + CLEANUP_LIMIT;
        let stopped = process.stop(CLEANUP_LIMIT).is_ok();
        while stopped && !reader.is_finished() && Instant::now() < cleanup {
            thread::sleep(POLL.min(cleanup.saturating_duration_since(Instant::now())));
        }
        let quarantine = !stopped || !reader.is_finished();
        let cleanup_ok = finish_prepared_cleanup(prepared, Some(reader), quarantine, shared);
        if !can_restart_worker(
            protocol_error,
            cleanup_ok,
            shared.cancelled.load(Ordering::Acquire),
            SLOT.is_closed(),
            restarts,
        ) {
            break;
        }
        restarts += 1;
    }
    if let Some(unserved) = pending_retry {
        shared.fail_ticket(unserved.ticket);
    }
}

enum AwaitOutcome {
    Event(protocol::Event),
    StorageExhausted,
    Closed,
}

fn await_event(
    shared: &Shared,
    process: &OwnedProcess,
    prepared: &ownership::Prepared,
    events: &Receiver<protocol::Event>,
    deadline: Instant,
) -> AwaitOutcome {
    let mut poll_tick = 0_u32;
    while !shared.cancelled.load(Ordering::Acquire) && Instant::now() < deadline {
        if poll_tick == 0 && prepared.check_storage_budget(process).is_err() {
            return AwaitOutcome::StorageExhausted;
        }
        match events.recv_timeout(POLL.min(deadline.saturating_duration_since(Instant::now()))) {
            Ok(event) => {
                return if prepared.check_storage_budget(process).is_err() {
                    AwaitOutcome::StorageExhausted
                } else {
                    AwaitOutcome::Event(event)
                };
            }
            Err(RecvTimeoutError::Disconnected) => return AwaitOutcome::Closed,
            Err(RecvTimeoutError::Timeout) => {}
        }
        if !matches!(process.try_wait(), Ok(None)) {
            return AwaitOutcome::Closed;
        }
        poll_tick = (poll_tick + 1) % STORAGE_CHECK_INTERVAL_POLLS;
    }
    AwaitOutcome::Closed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn markdown_warmup_preserves_queued_source_without_a_synthetic_request() -> io::Result<()> {
        let context = egui::Context::default();
        let (service, pending) = Service::inert(&context);
        assert!(service.warm_up());
        assert!(pending.try_recv().is_err());
        let source: Arc<str> = Arc::from("**A restored answer**");
        let Admission::Admitted(ticket) = service.request(Arc::clone(&source)) else {
            return Err(io::Error::other("Expected admitted markdown request"));
        };
        assert!(next_request(&service.shared, &pending, true).is_none());
        let request = next_request(&service.shared, &pending, false)
            .ok_or_else(|| io::Error::other("Warmup consumed the queued source"))?;
        assert_eq!(request.ticket, ticket);
        assert!(matches!(
            request.kind,
            RequestKind::Markdown {
                source: ref queued,
                decode: false,
            } if Arc::ptr_eq(queued, &source)
        ));
        service.shared.ready();
        assert!(!service.warm_up());
        service.reject();
        assert!(!service.warm_up());
        assert!(matches!(service.poll(ticket), Status::Failed));
        Ok(())
    }

    #[test]
    fn markdown_waits_for_prepared_image_and_reuses_one_context_service() -> io::Result<()> {
        let context = egui::Context::default();
        let mut slot = None;
        assert!(Service::get(&context).is_none());
        assert!(Service::get_or_init(&mut slot, &context).is_none());
        Service::configure(&context, Path::new("C:\\prepared\\broker.exe"));
        let first = Service::get(&context).ok_or_else(|| io::Error::other("Missing service"))?;
        let second = Service::get(&context).ok_or_else(|| io::Error::other("Missing service"))?;
        assert!(Arc::ptr_eq(&first, &second));
        let cached = Service::get_or_init(&mut slot, &context)
            .ok_or_else(|| io::Error::other("Missing service from get_or_init"))?;
        assert!(std::ptr::eq(cached, Arc::as_ptr(&first)));
        let reused = Service::get_or_init(&mut slot, &context)
            .ok_or_else(|| io::Error::other("Missing cached service from get_or_init"))?;
        assert!(std::ptr::eq(reused, Arc::as_ptr(&first)));
        assert!(!first.unavailable());
        // No request is admitted here, so the supervisor never launches a child.
        Ok(())
    }

    #[test]
    fn markdown_queue_backpressure_is_temporary_and_rejection_stays_terminal() -> io::Result<()> {
        // Inert channels exercise admission without a supervisor or native child.
        let (requests, pending) = mpsc::sync_channel(MAX_REQUESTS);
        let service = Service {
            shared: Arc::new(Shared::default()),
            requests,
            worker: Mutex::new(None),
        };
        assert_eq!(
            service.request(Arc::from("x".repeat(MAX_MARKDOWN_BYTES + 1))),
            Admission::InvalidInput
        );
        assert!(!service.unavailable());
        for _ in 0..MAX_REQUESTS {
            assert!(matches!(
                service.request(Arc::from("界")),
                Admission::Admitted(_)
            ));
        }
        assert_eq!(service.request(Arc::from("busy")), Admission::Busy);
        assert!(!service.unavailable());
        let released = pending.try_recv().map_err(io::Error::other)?;
        service.release(released.ticket);
        let Admission::Admitted(ticket) = service.request(Arc::from("available")) else {
            return Err(io::Error::other("Expected admitted request after release"));
        };
        service.reject();
        service.shared.complete(ticket, b"late response".to_vec());
        assert!(matches!(service.poll(ticket), Status::Failed));
        assert!(service.unavailable());
        assert_eq!(service.request(Arc::from("closed")), Admission::Unavailable);
        Ok(())
    }

    #[test]
    fn svg_raster_admission_enforces_bounds_and_dispatches_to_queue() -> io::Result<()> {
        let context = egui::Context::default();
        let (service, pending) = Service::inert(&context);
        let svg: Arc<str> = Arc::from(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8" fill="red"/></svg>"#,
        );
        assert_eq!(
            service.request_raster(Arc::from(""), 64, 64),
            Admission::InvalidInput
        );
        assert_eq!(
            service.request_raster(Arc::from("x".repeat(MAX_SVG_BYTES + 1)), 64, 64),
            Admission::InvalidInput
        );
        assert_eq!(
            service.request_raster(Arc::clone(&svg), 0, 64),
            Admission::InvalidInput
        );
        assert_eq!(
            service.request_raster(Arc::clone(&svg), 64, 0),
            Admission::InvalidInput
        );
        assert_eq!(
            service.request_raster(Arc::clone(&svg), MAX_RASTER_DIMENSION + 1, 64),
            Admission::InvalidInput
        );
        assert_eq!(
            service.request_raster(Arc::clone(&svg), 64, MAX_RASTER_DIMENSION + 1),
            Admission::InvalidInput
        );
        let Admission::Admitted(ticket) = service.request_raster(Arc::clone(&svg), 128, 64) else {
            return Err(io::Error::other("Expected admitted SVG raster request"));
        };
        let request = pending.try_recv().map_err(io::Error::other)?;
        assert_eq!(request.ticket, ticket);
        assert!(matches!(
            request.kind,
            RequestKind::Rasterize {
                max_width: 128,
                max_height: 64,
                ref svg,
            } if svg.starts_with("<svg")
        ));
        Ok(())
    }

    #[test]
    fn disconnected_worker_and_supervise_panic_guard_fail_pending_tickets() -> io::Result<()> {
        let context = egui::Context::default();
        let (service, pending) = Service::inert(&context);
        let Admission::Admitted(ticket) = service.request(Arc::from("pending")) else {
            return Err(io::Error::other("Expected admitted request"));
        };
        drop(pending);
        assert_eq!(
            service.request(Arc::from("after disconnect")),
            Admission::Unavailable
        );
        assert!(service.unavailable());
        assert!(matches!(service.poll(ticket), Status::Failed));

        let shared = Arc::new(Shared::default());
        let panic_shared = Arc::clone(&shared);
        let panicking = thread::Builder::new()
            .name("bonsai-markdown-panic-guard-test".to_owned())
            .spawn(move || {
                let _guard = SuperviseGuard(&panic_shared);
                std::panic::resume_unwind(Box::new("simulated supervisor panic"));
            })?;
        assert!(panicking.join().is_err());
        assert!(shared.state().failed);
        Ok(())
    }

    #[test]
    fn single_ticket_failure_and_bounded_restart_policy_keep_healthy_session_alive()
    -> io::Result<()> {
        let context = egui::Context::default();
        let (service, _pending) = Service::inert(&context);
        let Admission::Admitted(first) = service.request(Arc::from("bad")) else {
            return Err(io::Error::other("Expected admitted first request"));
        };
        let Admission::Admitted(second) = service.request(Arc::from("good")) else {
            return Err(io::Error::other("Expected admitted second request"));
        };
        service.shared.fail_ticket(first);
        assert!(matches!(service.poll(first), Status::Failed));
        assert!(matches!(service.poll(second), Status::Pending));
        assert!(!service.unavailable());

        assert!(can_restart_worker(false, true, false, false, 0));
        assert!(can_restart_worker(
            false,
            true,
            false,
            false,
            MAX_WORKER_RESTARTS - 1
        ));
        assert!(!can_restart_worker(
            false,
            true,
            false,
            false,
            MAX_WORKER_RESTARTS
        ));
        assert!(!can_restart_worker(true, true, false, false, 0));
        assert!(!can_restart_worker(false, false, false, false, 0));
        assert!(!can_restart_worker(false, true, true, false, 0));
        assert!(!can_restart_worker(false, true, false, true, 0));
        Ok(())
    }

    #[test]
    fn admission_and_fail_ticket_edge_cases_preserve_ready_results_and_bounds() -> io::Result<()> {
        let context = egui::Context::default();
        let (service, _pending) = Service::inert(&context);
        let Admission::Admitted(done_ticket) = service.request(Arc::from("ready")) else {
            return Err(io::Error::other("Expected admitted ticket"));
        };
        service.shared.complete(done_ticket, b"ok".to_vec());
        service.shared.fail_ticket(done_ticket);
        assert!(matches!(service.poll(done_ticket), Status::Ready(_)));

        // Channel full before MAX_REQUESTS returns Busy and cleans provisional results entry.
        let (full_tx, full_rx) = mpsc::sync_channel(0);
        let bounded = Service {
            shared: Arc::new(Shared::default()),
            requests: full_tx,
            worker: Mutex::new(None),
        };
        assert_eq!(bounded.request(Arc::from("queued")), Admission::Busy);
        assert!(bounded.shared.state().results.is_empty());
        drop(full_rx);

        // Exhausted ticket counter (state.next == u64::MAX) returns Unavailable.
        service.shared.state().next = u64::MAX;
        assert!(service.unavailable());
        assert_eq!(
            service.request(Arc::from("overflow")),
            Admission::Unavailable
        );
        Ok(())
    }

    #[test]
    fn decoded_markdown_rejects_malformed_payload_off_ui_and_delivers_arc() -> io::Result<()> {
        let context = egui::Context::default();
        let (service, mut step) =
            Service::custom_responder(&context, |src, _| wire::test_packet(src));
        let Admission::Admitted(ok_ticket) = service.request_decoded(Arc::from("hello")) else {
            return Err(io::Error::other("Expected admitted decoded request"));
        };
        assert_eq!(&*step()?, "hello");
        assert!(matches!(
            service.poll_decoded(ok_ticket),
            DecodedStatus::Ready(_)
        ));
        assert!(matches!(service.poll(ok_ticket), Status::Failed));
        service.release(ok_ticket);

        let (bad_service, mut bad_step) =
            Service::custom_responder(&context, |_, _| b"corrupt".to_vec());
        let Admission::Admitted(bad_ticket) = bad_service.request_decoded(Arc::from("hello"))
        else {
            return Err(io::Error::other("Expected admitted decoded request"));
        };
        assert_eq!(&*bad_step()?, "hello");
        assert!(matches!(
            bad_service.poll_decoded(bad_ticket),
            DecodedStatus::Failed
        ));
        assert!(bad_service.unavailable());
        Ok(())
    }
}
