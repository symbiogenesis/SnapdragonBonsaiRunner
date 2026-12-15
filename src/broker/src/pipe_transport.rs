//! Parent-side framed HTTP/1.1 stream multiplexer over anonymous child pipes.
//!
//! Used by natively contained broker-pipe inference children running in an
//! offline `AppContainer` without loopback or external network capability.
//! Completes the `SB2PIPE1`/`SB2OKAY1` in-memory bearer handshake, waits for
//! `KIND_SERVER_READY` emitted after worker initialization, and multiplexes
//! sequential logical streams over `(child_stdin, child_stdout)` with isolated
//! `KIND_RESET` cancellation for abandoned generation requests.

use crate::{
    backend::{BackendError, BackendPolicy},
    deadline::RequestDeadline,
    supervisor::BackendConnector,
};
use std::{
    collections::VecDeque,
    fs::File,
    io::{self, Read, Write},
    pin::Pin,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering},
    },
    task::{Context, Poll, Waker},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::{mpsc, watch},
    time::Instant,
};

/// Fixed host-header authority port paired with broker-pipe requests.
pub const BROKER_PIPE_HOST_PORT: u16 = 1024;

const HANDSHAKE_REQUEST_MAGIC: &[u8; 8] = b"SB2PIPE1";
const HANDSHAKE_RESPONSE_MAGIC: &[u8; 8] = b"SB2OKAY1";
const KEY_HEX_BYTES: usize = 64;
const FRAME_HEADER_BYTES: usize = 9;
const MAX_FRAME_PAYLOAD: usize = 16_384;
const PIPE_BUF_CAPACITY: usize = 64 * 1024;
const MAX_FRAME_WIRE_BYTES: usize = FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD;
const MAX_WRITE_FRAMES: usize = PIPE_BUF_CAPACITY.div_ceil(MAX_FRAME_WIRE_BYTES);
const MAX_WRITE_PAYLOAD: usize = PIPE_BUF_CAPACITY - MAX_WRITE_FRAMES * FRAME_HEADER_BYTES;
const FREE_LIST_CAPACITY: usize = 32;
const FREE_LIST_BYTES: usize = FREE_LIST_CAPACITY * MAX_FRAME_PAYLOAD;
const CHANNEL_CAPACITY: usize = 64;
const MAX_TRACKED_RESETS: usize = 16;

struct FreeBuffers {
    buffers: Vec<Vec<u8>>,
    bytes: usize,
}

struct BufferPool(Mutex<FreeBuffers>);

impl BufferPool {
    fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(FreeBuffers {
            buffers: Vec::with_capacity(FREE_LIST_CAPACITY),
            bytes: 0,
        })))
    }

    fn take_raw(&self, capacity: usize) -> Vec<u8> {
        let mut list = lock_unpoisoned(&self.0);
        if let Some(index) = list
            .buffers
            .iter()
            .rposition(|buffer| buffer.capacity() == capacity)
        {
            let buffer = list.buffers.swap_remove(index);
            list.bytes -= buffer.capacity();
            return buffer;
        }
        drop(list);
        Vec::with_capacity(capacity)
    }

    #[cfg(test)]
    fn take_from_slice(&self, bytes: &[u8]) -> Vec<u8> {
        let mut buf = self.take_raw(MAX_FRAME_PAYLOAD);
        buf.extend_from_slice(bytes);
        buf
    }

    fn recycle(&self, mut buf: Vec<u8>) {
        crate::scrub_bytes(&mut buf);
        let capacity = buf.capacity();
        let outgoing = capacity == PIPE_BUF_CAPACITY
            || (capacity.is_multiple_of(MAX_FRAME_WIRE_BYTES)
                && (MAX_FRAME_WIRE_BYTES..PIPE_BUF_CAPACITY).contains(&capacity));
        if capacity != MAX_FRAME_PAYLOAD && !outgoing {
            return;
        }
        buf.clear();
        let mut list = lock_unpoisoned(&self.0);
        if capacity <= FREE_LIST_BYTES - list.bytes {
            list.bytes += capacity;
            list.buffers.push(buf);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        lock_unpoisoned(&self.0).buffers.len()
    }
}

pub(crate) const KIND_OPEN: u8 = 1;
pub(crate) const KIND_DATA: u8 = 2;
pub(crate) const KIND_EOF: u8 = 3;
pub(crate) const KIND_RESET: u8 = 4;
pub(crate) const KIND_SERVER_READY: u8 = 5;

/// Control frame kind carrying one parent-verified read-only section attestation (`stream_id == 0`).
pub const KIND_VERIFIED_SECTION: u8 = 6;

/// Maximum number of verified read-only section attestations sent during pipe startup.
pub const MAX_VERIFIED_SECTIONS: usize = 8;

const VERIFIED_SECTION_PAYLOAD_BYTES: usize = 52;

/// Attestation metadata for one parent-verified read-only file section inherited by the worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifiedSectionAttestation {
    /// Zero-based section slot index matching the inherited handle order.
    pub slot: u32,
    /// Inherited Windows `HANDLE` value valid in the child process.
    pub child_handle: u64,
    /// Nonzero byte length of the verified regular file backed by the section.
    pub bytes: u64,
    /// Expected SHA-256 digest of the verified section contents.
    pub sha256: [u8; 32],
}

/// Encodes one [`VerifiedSectionAttestation`] into its canonical 52-byte little-endian payload.
///
/// Wire layout: `slot (4 LE) || child_handle (8 LE) || bytes (8 LE) || sha256 (32)`.
///
/// # Errors
/// Returns [`BackendError::Configuration`] when `child_handle == 0` or `bytes == 0`.
pub fn encode_verified_section_payload(
    attestation: &VerifiedSectionAttestation,
) -> Result<[u8; VERIFIED_SECTION_PAYLOAD_BYTES], BackendError> {
    if attestation.child_handle == 0 || attestation.bytes == 0 {
        return Err(BackendError::Configuration);
    }
    let mut payload = [0_u8; VERIFIED_SECTION_PAYLOAD_BYTES];
    payload[..4].copy_from_slice(&attestation.slot.to_le_bytes());
    payload[4..12].copy_from_slice(&attestation.child_handle.to_le_bytes());
    payload[12..20].copy_from_slice(&attestation.bytes.to_le_bytes());
    payload[20..52].copy_from_slice(&attestation.sha256);
    Ok(payload)
}

fn encode_verified_sections(
    sections: &[VerifiedSectionAttestation],
) -> Result<Vec<[u8; VERIFIED_SECTION_PAYLOAD_BYTES]>, BackendError> {
    if sections.len() > MAX_VERIFIED_SECTIONS {
        return Err(BackendError::Configuration);
    }
    let mut seen_slots = [0_u32; MAX_VERIFIED_SECTIONS];
    let mut encoded = Vec::with_capacity(sections.len());
    for (index, section) in sections.iter().enumerate() {
        if seen_slots[..index].contains(&section.slot) {
            return Err(BackendError::Configuration);
        }
        seen_slots[index] = section.slot;
        encoded.push(encode_verified_section_payload(section)?);
    }
    Ok(encoded)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ReadyState {
    Pending,
    Ready,
    Failed,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_unpoisoned<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match condvar.wait(guard) {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct ScrubHandshake(Box<[u8; KEY_HEX_BYTES]>);

impl Drop for ScrubHandshake {
    fn drop(&mut self) {
        crate::scrub_bytes(self.0.as_mut_slice());
    }
}

struct OutgoingWrite {
    stream_id: u32,
    kind: u8,
    data_frames: usize,
    wire: Vec<u8>,
}

impl OutgoingWrite {
    fn wire_len(&self) -> usize {
        self.wire.len().max(FRAME_HEADER_BYTES)
    }
}

struct TxState {
    queue: VecDeque<OutgoingWrite>,
    queued_data_frames: usize,
    enqueued_seq: u64,
    flushed_seq: u64,
    ack_received: bool,
    closed: bool,
    failed: bool,
    reset_streams: VecDeque<u32>,
    dropped_reset_data: VecDeque<u32>,
    write_waker: Option<Waker>,
    flush_waker: Option<Waker>,
}

impl TxState {
    const fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            queued_data_frames: 0,
            enqueued_seq: 0,
            flushed_seq: 0,
            ack_received: false,
            closed: false,
            failed: false,
            reset_streams: VecDeque::new(),
            dropped_reset_data: VecDeque::new(),
            write_waker: None,
            flush_waker: None,
        }
    }

    fn push_control(&mut self, stream_id: u32, kind: u8) -> u64 {
        self.push_write(OutgoingWrite {
            stream_id,
            kind,
            data_frames: 0,
            wire: Vec::new(),
        })
    }

    fn push_write(&mut self, write: OutgoingWrite) -> u64 {
        self.enqueued_seq = self.enqueued_seq.saturating_add(1);
        self.queued_data_frames += write.data_frames;
        self.queue.push_back(write);
        self.enqueued_seq
    }

    fn fail_and_drain(&mut self, pool: &BufferPool) {
        self.failed = true;
        for write in self.queue.drain(..) {
            pool.recycle(write.wire);
        }
        self.queued_data_frames = 0;
        self.wake_io();
    }

    fn is_reset(&self, stream_id: u32) -> bool {
        self.reset_streams.contains(&stream_id)
    }

    fn has_dropped_data(&self, stream_id: u32) -> bool {
        self.dropped_reset_data.contains(&stream_id)
    }

    fn record_dropped_data(&mut self, stream_id: u32) {
        push_bounded(&mut self.dropped_reset_data, stream_id);
    }

    fn record_reset(&mut self, stream_id: u32, pool: &BufferPool) {
        push_bounded(&mut self.reset_streams, stream_id);
        let mut removed_data = 0_usize;
        self.queue.retain_mut(|write| {
            if write.stream_id != stream_id || !matches!(write.kind, KIND_DATA | KIND_EOF) {
                return true;
            }
            removed_data += write.data_frames;
            pool.recycle(std::mem::take(&mut write.wire));
            false
        });
        self.queued_data_frames = self.queued_data_frames.saturating_sub(removed_data);
        if removed_data > 0 {
            self.record_dropped_data(stream_id);
        }
    }

    fn wake_io(&mut self) {
        if let Some(waker) = self.write_waker.take() {
            waker.wake();
        }
        if let Some(waker) = self.flush_waker.take() {
            waker.wake();
        }
    }
}

fn push_bounded(queue: &mut VecDeque<u32>, stream_id: u32) {
    if !queue.contains(&stream_id) {
        if queue.len() >= MAX_TRACKED_RESETS {
            let _ = queue.pop_front();
        }
        queue.push_back(stream_id);
    }
}

struct TxShared {
    state: Mutex<TxState>,
    writer_ready: Condvar,
}

impl TxShared {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(TxState::new()),
            writer_ready: Condvar::new(),
        })
    }
}

struct ThreadCompletion {
    exited: Mutex<bool>,
    condvar: Condvar,
}

impl ThreadCompletion {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            exited: Mutex::new(false),
            condvar: Condvar::new(),
        })
    }

    fn mark_exited(&self) {
        let mut exited = lock_unpoisoned(&self.exited);
        *exited = true;
        drop(exited);
        self.condvar.notify_all();
    }

    fn wait_exited(&self, timeout: Duration) -> bool {
        let mut guard = lock_unpoisoned(&self.exited);
        let deadline = std::time::Instant::now() + timeout;
        while !*guard {
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let (next_guard, wait_res) = match self.condvar.wait_timeout(guard, remaining) {
                Ok(pair) => pair,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard = next_guard;
            if wait_res.timed_out() {
                break;
            }
        }
        *guard
    }
}

struct ExitGuard(Arc<ThreadCompletion>);

impl Drop for ExitGuard {
    fn drop(&mut self) {
        self.0.mark_exited();
    }
}

struct WorkerPanicGuard<'a> {
    tx: &'a Arc<TxShared>,
    rx_state: &'a Arc<Mutex<RxState>>,
    ready_tx: &'a watch::Sender<ReadyState>,
    pool: &'a BufferPool,
}

impl Drop for WorkerPanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            fail_transport(self.tx, self.rx_state, self.ready_tx, self.pool);
        }
    }
}

struct PipeThreads {
    tx_handle: Option<std::thread::JoinHandle<()>>,
    tx_done: Arc<ThreadCompletion>,
    rx_handle: Option<std::thread::JoinHandle<()>>,
    rx_done: Arc<ThreadCompletion>,
}

struct TxCloser {
    tx: Arc<TxShared>,
    threads: Mutex<PipeThreads>,
}

impl Drop for TxCloser {
    fn drop(&mut self) {
        {
            let mut state = lock_unpoisoned(&self.tx.state);
            state.closed = true;
            state.wake_io();
        }
        self.tx.writer_ready.notify_one();

        let (tx_handle, tx_done, rx_handle, rx_done) = {
            let mut threads = lock_unpoisoned(&self.threads);
            (
                threads.tx_handle.take(),
                Arc::clone(&threads.tx_done),
                threads.rx_handle.take(),
                Arc::clone(&threads.rx_done),
            )
        };
        const TEARDOWN_JOIN_WAIT: Duration = Duration::from_millis(50);
        if let Some(handle) = tx_handle
            && (handle.is_finished() || tx_done.wait_exited(TEARDOWN_JOIN_WAIT))
        {
            let _ = handle.join();
        }
        if let Some(handle) = rx_handle
            && (handle.is_finished() || rx_done.wait_exited(TEARDOWN_JOIN_WAIT))
        {
            let _ = handle.join();
        }
    }
}

const RX_ERR_NONE: u8 = 0;
const RX_ERR_RESET: u8 = 1;
const RX_ERR_FAILED: u8 = 2;

struct StreamRxStatus {
    eof_received: AtomicBool,
    terminal_error: AtomicU8,
}

impl StreamRxStatus {
    const fn new() -> Self {
        Self {
            eof_received: AtomicBool::new(false),
            terminal_error: AtomicU8::new(RX_ERR_NONE),
        }
    }

    fn terminal_io_error(&self) -> Option<io::Error> {
        match self.terminal_error.load(Ordering::Acquire) {
            RX_ERR_RESET => Some(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "backend reset broker-pipe stream",
            )),
            RX_ERR_FAILED => Some(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker-pipe failed",
            )),
            _ => None,
        }
    }
}

type ActiveRx = (u32, mpsc::Sender<io::Result<Vec<u8>>>, Arc<StreamRxStatus>);

struct RxState {
    active: Option<ActiveRx>,
    failed: bool,
}

impl RxState {
    const fn new() -> Self {
        Self {
            active: None,
            failed: false,
        }
    }

    fn take_if_active(&mut self, stream_id: u32) -> Option<ActiveRx> {
        self.active
            .take_if(|(active_id, _, _)| *active_id == stream_id)
    }
}

/// Parent-side broker pipe connector, carrying HTTP/1.1 requests over anonymous pipes.
pub struct PipeBackend {
    policy: BackendPolicy,
    tx: Arc<TxShared>,
    rx_state: Arc<Mutex<RxState>>,
    ready_rx: watch::Receiver<ReadyState>,
    next_stream_id: AtomicU32,
    closer: Arc<TxCloser>,
    pool: Arc<BufferPool>,
}

/// Keeps the transport's thread teardown owned independently of the backend.
pub(crate) struct PipeTeardown {
    _closer: Arc<TxCloser>,
}

impl PipeBackend {
    /// Retains transport teardown while the owned worker is being stopped.
    pub(crate) fn retain_teardown(&self) -> PipeTeardown {
        PipeTeardown {
            _closer: Arc::clone(&self.closer),
        }
    }

    /// Connects over the child's `(stdin, stdout)` pipe handles and attests inherited sections.
    ///
    /// Validates `sections` eagerly before starting background I/O threads, completes the
    /// `SB2PIPE1`/`SB2OKAY1` bearer handshake, and emits one `KIND_VERIFIED_SECTION` control
    /// frame (`stream_id == 0`, 52-byte payload) per attested section before `KIND_SERVER_READY`.
    ///
    /// # Errors
    /// Returns [`BackendError::Configuration`] for an invalid 64-byte hex credential, more than
    /// [`MAX_VERIFIED_SECTIONS`] attestations, duplicate `slot`, or zero `child_handle`/`bytes`;
    /// returns [`BackendError::Io`] if background pipe threads cannot start.
    pub fn connect_stdio_with_sections(
        child_stdin: File,
        child_stdout: File,
        backend_key: &str,
        sections: &[VerifiedSectionAttestation],
    ) -> Result<Self, BackendError> {
        Self::from_io_with_sections(child_stdout, child_stdin, backend_key, sections)
    }

    /// Connects over arbitrary blocking reader/writer streams using the `SB2PIPE1` protocol.
    ///
    /// # Errors
    /// Returns [`BackendError::Configuration`] for an invalid 64-byte hex credential,
    /// or [`BackendError::Io`] if background pipe threads cannot start.
    pub fn from_io<R, W>(reader: R, writer: W, backend_key: &str) -> Result<Self, BackendError>
    where
        R: Read + Send + 'static,
        W: Write + Send + 'static,
    {
        Self::from_io_with_sections(reader, writer, backend_key, &[])
    }

    /// Connects over blocking reader/writer streams and attests inherited read-only sections.
    ///
    /// Validates `sections` synchronously before spawning background threads, then transmits
    /// one `KIND_VERIFIED_SECTION` control frame (`stream_id == 0`, 52-byte payload) per entry
    /// immediately after `SB2OKAY1` is observed and before `KIND_SERVER_READY` completes.
    ///
    /// # Errors
    /// Returns [`BackendError::Configuration`] for an invalid 64-byte hex credential, more than
    /// [`MAX_VERIFIED_SECTIONS`] attestations, duplicate `slot`, or zero `child_handle`/`bytes`;
    /// returns [`BackendError::Io`] if background pipe threads cannot start.
    pub fn from_io_with_sections<R, W>(
        reader: R,
        writer: W,
        backend_key: &str,
        sections: &[VerifiedSectionAttestation],
    ) -> Result<Self, BackendError>
    where
        R: Read + Send + 'static,
        W: Write + Send + 'static,
    {
        let policy = BackendPolicy::new(BROKER_PIPE_HOST_PORT, backend_key)?;
        let raw_key = backend_key.as_bytes();
        if raw_key.len() != KEY_HEX_BYTES {
            return Err(BackendError::Configuration);
        }
        let pending_sections = encode_verified_sections(sections)?;
        let mut boxed_key = Box::new([0_u8; KEY_HEX_BYTES]);
        boxed_key.copy_from_slice(raw_key);
        let handshake_key = ScrubHandshake(boxed_key);

        let tx = TxShared::new();
        let rx_state = Arc::new(Mutex::new(RxState::new()));
        let tx_done = ThreadCompletion::new();
        let rx_done = ThreadCompletion::new();
        let closer = Arc::new(TxCloser {
            tx: Arc::clone(&tx),
            threads: Mutex::new(PipeThreads {
                tx_handle: None,
                tx_done: Arc::clone(&tx_done),
                rx_handle: None,
                rx_done: Arc::clone(&rx_done),
            }),
        });
        let (ready_tx, ready_rx) = watch::channel(ReadyState::Pending);
        let pool = BufferPool::new();

        let tx_worker = Arc::clone(&tx);
        let rx_fail = Arc::clone(&rx_state);
        let ready_tx_fail = ready_tx.clone();
        let tx_pool = Arc::clone(&pool);
        let tx_handle = std::thread::Builder::new()
            .name("broker-pipe-client-tx".to_owned())
            .spawn(move || {
                let _exit_guard = ExitGuard(tx_done);
                let _panic_guard = WorkerPanicGuard {
                    tx: &tx_worker,
                    rx_state: &rx_fail,
                    ready_tx: &ready_tx_fail,
                    pool: &tx_pool,
                };
                run_writer(
                    writer,
                    handshake_key,
                    pending_sections,
                    &tx_worker,
                    &rx_fail,
                    &ready_tx_fail,
                    &tx_pool,
                );
            })
            .map_err(|_| BackendError::Io)?;
        lock_unpoisoned(&closer.threads).tx_handle = Some(tx_handle);

        let rx_tx = Arc::clone(&tx);
        let rx_worker = Arc::clone(&rx_state);
        let rx_pool = Arc::clone(&pool);
        let rx_handle = std::thread::Builder::new()
            .name("broker-pipe-client-rx".to_owned())
            .spawn(move || {
                let _exit_guard = ExitGuard(rx_done);
                let _panic_guard = WorkerPanicGuard {
                    tx: &rx_tx,
                    rx_state: &rx_worker,
                    ready_tx: &ready_tx,
                    pool: &rx_pool,
                };
                run_reader(reader, &rx_tx, &rx_worker, &ready_tx, &rx_pool);
            })
            .map_err(|_| BackendError::Io)?;
        lock_unpoisoned(&closer.threads).rx_handle = Some(rx_handle);

        Ok(Self {
            policy,
            tx,
            rx_state,
            ready_rx,
            next_stream_id: AtomicU32::new(1),
            closer,
            pool,
        })
    }

    /// Waits for handshake acknowledgement (`SB2OKAY1`) and `KIND_SERVER_READY` before `deadline`.
    ///
    /// # Errors
    /// Returns [`BackendError::Deadline`] on timeout or [`BackendError::Io`] if the pipe has
    /// closed or failed.
    pub async fn wait_server_ready(&self, deadline: Instant) -> Result<(), BackendError> {
        let deadline = RequestDeadline::from(deadline);
        deadline.ensure(BackendError::Deadline)?;
        let mut rx = self.ready_rx.clone();
        let wait = async {
            loop {
                match *rx.borrow_and_update() {
                    ReadyState::Ready => return Ok(()),
                    ReadyState::Failed => return Err(BackendError::Io),
                    ReadyState::Pending => {}
                }
                if rx.changed().await.is_err() {
                    return Err(BackendError::Io);
                }
            }
        };
        let result = deadline.timeout(wait).await;
        deadline.ensure(BackendError::Deadline)?;
        result.map_err(|_| BackendError::Deadline)?
    }
}

impl BackendConnector for PipeBackend {
    type Stream = PipeStream;

    fn policy(&self) -> &BackendPolicy {
        &self.policy
    }

    async fn connect(&self, deadline: Instant) -> Result<Self::Stream, BackendError> {
        if Instant::now() >= deadline {
            return Err(BackendError::Deadline);
        }
        if *self.ready_rx.borrow() != ReadyState::Ready {
            return Err(BackendError::Io);
        }
        let stream_id = self
            .next_stream_id
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| BackendError::Io)?;
        let (chunk_tx, chunk_rx) = mpsc::channel(CHANNEL_CAPACITY);
        let rx_status = Arc::new(StreamRxStatus::new());
        {
            let mut rx = lock_unpoisoned(&self.rx_state);
            if rx.failed || rx.active.is_some() {
                return Err(BackendError::Io);
            }
            rx.active = Some((stream_id, chunk_tx, Arc::clone(&rx_status)));
        }
        {
            let mut state = lock_unpoisoned(&self.tx.state);
            if state.closed || state.failed {
                drop(state);
                let _ = lock_unpoisoned(&self.rx_state).take_if_active(stream_id);
                return Err(BackendError::Io);
            }
            state.push_control(stream_id, KIND_OPEN);
            drop(state);
            self.tx.writer_ready.notify_one();
        }
        Ok(PipeStream {
            stream_id,
            rx: chunk_rx,
            buffered: Vec::new(),
            offset: 0,
            rx_status,
            rx_state: Arc::clone(&self.rx_state),
            tx: Arc::clone(&self.tx),
            _closer: Arc::clone(&self.closer),
            pool: Arc::clone(&self.pool),
            eof_sent: false,
            pending_data_seq: 0,
            pending_eof_seq: 0,
        })
    }
}

/// One sequential HTTP/1.1 logical stream over the parent's broker pipe.
pub struct PipeStream {
    stream_id: u32,
    rx: mpsc::Receiver<io::Result<Vec<u8>>>,
    buffered: Vec<u8>,
    offset: usize,
    rx_status: Arc<StreamRxStatus>,
    rx_state: Arc<Mutex<RxState>>,
    tx: Arc<TxShared>,
    _closer: Arc<TxCloser>,
    pool: Arc<BufferPool>,
    eof_sent: bool,
    pending_data_seq: u64,
    pending_eof_seq: u64,
}

impl Drop for PipeStream {
    fn drop(&mut self) {
        let _ = lock_unpoisoned(&self.rx_state).take_if_active(self.stream_id);
        let leftover = std::mem::take(&mut self.buffered);
        self.pool.recycle(leftover);
        self.rx.close();
        while let Ok(item) = self.rx.try_recv() {
            if let Ok(chunk) = item {
                self.pool.recycle(chunk);
            }
        }
        let rx_done = self.rx_status.eof_received.load(Ordering::Acquire);
        let frame_kind = if !rx_done {
            Some(KIND_RESET)
        } else if !self.eof_sent {
            Some(KIND_EOF)
        } else {
            None
        };
        if let Some(kind) = frame_kind {
            let mut state = lock_unpoisoned(&self.tx.state);
            if !state.closed && !state.failed && !state.is_reset(self.stream_id) {
                if kind == KIND_RESET {
                    state.record_reset(self.stream_id, &self.pool);
                }
                state.push_control(self.stream_id, kind);
                drop(state);
                self.tx.writer_ready.notify_one();
            }
        }
    }
}

impl AsyncRead for PipeStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        while self.offset >= self.buffered.len() {
            if self.buffered.capacity() >= MAX_FRAME_PAYLOAD {
                let finished = std::mem::take(&mut self.buffered);
                self.pool.recycle(finished);
            } else {
                self.buffered.clear();
            }
            self.offset = 0;
            match self.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    return Poll::Ready(self.rx_status.terminal_io_error().map_or(Ok(()), Err));
                }
                Poll::Ready(Some(Err(error))) => return Poll::Ready(Err(error)),
                Poll::Ready(Some(Ok(chunk))) => {
                    if chunk.is_empty() {
                        self.pool.recycle(chunk);
                    } else {
                        self.buffered = chunk;
                    }
                }
            }
        }
        let available = &self.buffered[self.offset..];
        let count = available.len().min(buf.remaining());
        buf.put_slice(&available[..count]);
        self.offset += count;
        if self.offset >= self.buffered.len() {
            let finished = std::mem::take(&mut self.buffered);
            self.pool.recycle(finished);
            self.offset = 0;
        }
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for PipeStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.poll_write_vectored(cx, &[io::IoSlice::new(buf)])
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let total_len: usize = bufs
            .iter()
            .fold(0_usize, |acc, slice| acc.saturating_add(slice.len()));
        if total_len == 0 {
            return Poll::Ready(Ok(0));
        }
        if self.eof_sent {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "write after broker-pipe shutdown",
            )));
        }
        let (count, seq) = {
            let mut state = lock_unpoisoned(&self.tx.state);
            if state.closed || state.failed || state.is_reset(self.stream_id) {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "broker-pipe stream closed",
                )));
            }
            if state.queued_data_frames >= CHANNEL_CAPACITY {
                state.write_waker = Some(cx.waker().clone());
                return Poll::Pending;
            }
            // Frame directly into one owned write per poll. Large canonical
            // payloads cross the pipe for both counting and generation.
            let room = (CHANNEL_CAPACITY - state.queued_data_frames).min(MAX_WRITE_FRAMES);
            // Leave space for every frame header, using a short fourth frame
            // to fill the remaining pipe buffer on a large write.
            let target = total_len
                .min(room * MAX_FRAME_PAYLOAD)
                .min(MAX_WRITE_PAYLOAD);
            let frames = target.div_ceil(MAX_FRAME_PAYLOAD);
            let capacity = (frames * MAX_FRAME_WIRE_BYTES).min(PIPE_BUF_CAPACITY);
            let mut wire = self.pool.take_raw(capacity);
            let mut copied = 0_usize;
            let mut frame_remaining = 0;
            for slice in bufs {
                let mut bytes = &slice[..slice.len().min(target - copied)];
                while !bytes.is_empty() {
                    if frame_remaining == 0 {
                        frame_remaining = (target - copied).min(MAX_FRAME_PAYLOAD);
                        let size = u32::try_from(frame_remaining).map_err(io::Error::other)?;
                        wire.extend_from_slice(&encode_header(self.stream_id, KIND_DATA, size));
                    }
                    let take = bytes.len().min(frame_remaining);
                    let (prefix, tail) = bytes.split_at(take);
                    wire.extend_from_slice(prefix);
                    copied += take;
                    frame_remaining -= take;
                    bytes = tail;
                }
                if copied == target {
                    break;
                }
            }
            let seq = state.push_write(OutgoingWrite {
                stream_id: self.stream_id,
                kind: KIND_DATA,
                data_frames: frames,
                wire,
            });
            drop(state);
            self.tx.writer_ready.notify_one();
            (copied, seq)
        };
        self.pending_data_seq = seq;
        Poll::Ready(Ok(count))
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let mut state = lock_unpoisoned(&self.tx.state);
        if state.failed || state.has_dropped_data(self.stream_id) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker-pipe flush failed",
            )));
        }
        let target_seq = if state.is_reset(self.stream_id) {
            self.pending_data_seq
        } else {
            self.pending_data_seq.max(self.pending_eof_seq)
        };
        if state.flushed_seq >= target_seq {
            return Poll::Ready(Ok(()));
        }
        if state.closed {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker-pipe closed before flush",
            )));
        }
        state.flush_waker = Some(cx.waker().clone());
        Poll::Pending
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if !self.eof_sent {
            let mut state = lock_unpoisoned(&self.tx.state);
            if state.failed || state.closed || state.has_dropped_data(self.stream_id) {
                drop(state);
                self.eof_sent = true;
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "broker-pipe shutdown failed",
                )));
            }
            if state.is_reset(self.stream_id) {
                drop(state);
                self.eof_sent = true;
                return self.poll_flush(cx);
            }
            let seq = state.push_control(self.stream_id, KIND_EOF);
            drop(state);
            self.pending_eof_seq = seq;
            self.eof_sent = true;
            self.tx.writer_ready.notify_one();
        }
        self.poll_flush(cx)
    }
}

fn encode_header(stream_id: u32, kind: u8, payload_len: u32) -> [u8; FRAME_HEADER_BYTES] {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    header[..4].copy_from_slice(&stream_id.to_be_bytes());
    header[4] = kind;
    header[5..9].copy_from_slice(&payload_len.to_be_bytes());
    header
}

fn decode_header(header: [u8; FRAME_HEADER_BYTES]) -> (u32, u8, usize) {
    let stream_id = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let kind = header[4];
    let len = u32::from_be_bytes([header[5], header[6], header[7], header[8]]);
    let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
    (stream_id, kind, len_usize)
}

enum HeaderRead {
    Frame([u8; FRAME_HEADER_BYTES]),
    CleanEof,
}

fn read_header<R: Read + ?Sized>(reader: &mut R) -> io::Result<HeaderRead> {
    let mut header = [0_u8; FRAME_HEADER_BYTES];
    let mut read = 0_usize;
    while read < FRAME_HEADER_BYTES {
        match reader.read(&mut header[read..]) {
            Ok(0) if read == 0 => return Ok(HeaderRead::CleanEof),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated broker-pipe frame header",
                ));
            }
            Ok(count) => read += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(HeaderRead::Frame(header))
}

fn write_raw_frame_into(
    writer: &mut (impl Write + ?Sized),
    stream_id: u32,
    kind: u8,
    payload: &[u8],
    scratch: &mut Vec<u8>,
) -> io::Result<()> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "broker-pipe frame exceeds u32 bound",
        )
    })?;
    let header = encode_header(stream_id, kind, payload_len);
    if payload.is_empty() {
        return writer.write_all(&header);
    }
    scratch.clear();
    scratch.reserve(FRAME_HEADER_BYTES + payload.len());
    scratch.extend_from_slice(&header);
    scratch.extend_from_slice(payload);
    writer.write_all(scratch)
}

fn write_raw_frame(
    writer: &mut (impl Write + ?Sized),
    stream_id: u32,
    kind: u8,
    payload: &[u8],
) -> io::Result<()> {
    let mut scratch = Vec::new();
    write_raw_frame_into(writer, stream_id, kind, payload, &mut scratch)
}

#[cfg(test)]
pub(crate) fn write_test_frame(
    writer: &mut (impl Write + ?Sized),
    stream_id: u32,
    kind: u8,
    payload: &[u8],
) -> io::Result<()> {
    write_raw_frame(writer, stream_id, kind, payload)?;
    writer.flush()
}

#[cfg(test)]
pub(crate) fn read_test_frame_opt(
    reader: &mut (impl Read + ?Sized),
) -> io::Result<Option<(u32, u8, Vec<u8>)>> {
    let HeaderRead::Frame(header) = read_header(reader)? else {
        return Ok(None);
    };
    let (stream_id, kind, len) = decode_header(header);
    let mut payload = vec![0_u8; len];
    if len > 0 {
        reader.read_exact(&mut payload)?;
    }
    Ok(Some((stream_id, kind, payload)))
}

fn fail_transport(
    tx: &Arc<TxShared>,
    rx_state: &Arc<Mutex<RxState>>,
    ready_tx: &watch::Sender<ReadyState>,
    pool: &BufferPool,
) {
    // Revoke admission before waking any in-flight exchange.
    let _ = ready_tx.send(ReadyState::Failed);
    {
        let mut rx = lock_unpoisoned(rx_state);
        rx.failed = true;
        if let Some((_, sender, status)) = rx.active.take() {
            status
                .terminal_error
                .store(RX_ERR_FAILED, Ordering::Release);
            let _ = sender.try_send(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "broker-pipe failed",
            )));
        }
    }
    let mut state = lock_unpoisoned(&tx.state);
    state.fail_and_drain(pool);
    drop(state);
    tx.writer_ready.notify_one();
}

fn handle_reader_frame<R: Read>(
    reader: &mut ScrubBufReader<R>,
    tx: &Arc<TxShared>,
    rx_state: &Arc<Mutex<RxState>>,
    ready_tx: &watch::Sender<ReadyState>,
    pool: &BufferPool,
    header: [u8; FRAME_HEADER_BYTES],
) -> io::Result<()> {
    let (stream_id, kind, len) = decode_header(header);
    match kind {
        KIND_SERVER_READY => {
            // A writer failure may race the first ready frame. Test and set
            // under the same watch lock so Failed can never become Ready.
            if stream_id != 0
                || len != 0
                || !ready_tx.send_if_modified(|state| {
                    if *state != ReadyState::Pending {
                        return false;
                    }
                    *state = ReadyState::Ready;
                    true
                })
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected broker-pipe server ready frame",
                ));
            }
        }
        KIND_DATA => {
            if stream_id == 0 || !(1..=MAX_FRAME_PAYLOAD).contains(&len) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid data frame",
                ));
            }
            let mut payload = pool.take_raw(MAX_FRAME_PAYLOAD);
            if let Err(error) = reader.read_payload(&mut payload, len) {
                pool.recycle(payload);
                return Err(error);
            }
            let sender = {
                let rx = lock_unpoisoned(rx_state);
                rx.active
                    .as_ref()
                    .filter(|(active_id, _, _)| *active_id == stream_id)
                    .map(|(_, sender, _)| sender.clone())
            };
            if let Some(sender) = sender {
                if let Err(mpsc::error::SendError(Ok(returned))) = sender.blocking_send(Ok(payload))
                {
                    pool.recycle(returned);
                }
            } else {
                pool.recycle(payload);
            }
        }
        KIND_EOF => {
            if stream_id == 0 || len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid eof frame",
                ));
            }
            if let Some((_, sender, status)) = lock_unpoisoned(rx_state).take_if_active(stream_id) {
                status.eof_received.store(true, Ordering::Release);
                drop(sender);
            }
        }
        KIND_RESET => {
            if stream_id == 0 || len != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid reset frame",
                ));
            }
            {
                let mut state = lock_unpoisoned(&tx.state);
                state.record_reset(stream_id, pool);
                state.wake_io();
            }
            if let Some((_, sender, status)) = lock_unpoisoned(rx_state).take_if_active(stream_id) {
                status.terminal_error.store(RX_ERR_RESET, Ordering::Release);
                let _ = sender.try_send(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "backend reset broker-pipe stream",
                )));
            }
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid broker-pipe frame kind",
            ));
        }
    }
    Ok(())
}

struct ScrubBufReader<R> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
}

impl<R> Drop for ScrubBufReader<R> {
    fn drop(&mut self) {
        crate::scrub_bytes(&mut self.buf);
    }
}

impl<R: Read> ScrubBufReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buf: vec![0_u8; PIPE_BUF_CAPACITY],
            pos: 0,
            len: 0,
        }
    }

    fn fill_buf_once(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.len {
            self.pos = 0;
            // Perform a single underlying read without looping to fill 64 KiB so
            // streaming SSE tokens incur zero added buffering latency.
            self.len = loop {
                match self.inner.read(&mut self.buf) {
                    Ok(count) => break count,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            };
        }
        Ok(&self.buf[self.pos..self.len])
    }

    // Copy initialized bytes from the pipe scratch directly into the pooled
    // packet. Leave a partial packet available for scrubbing on read failure.
    fn read_payload(&mut self, payload: &mut Vec<u8>, mut remaining: usize) -> io::Result<()> {
        while remaining != 0 {
            let available = self.fill_buf_once()?;
            let count = remaining.min(available.len());
            if count == 0 {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
            }
            payload.extend_from_slice(&available[..count]);
            self.pos += count;
            remaining -= count;
        }
        Ok(())
    }
}

impl<R: Read> Read for ScrubBufReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let available = self.fill_buf_once()?;
        let count = available.len().min(out.len());
        out[..count].copy_from_slice(&available[..count]);
        self.pos += count;
        Ok(count)
    }
}

fn run_reader<R: Read>(
    reader: R,
    tx: &Arc<TxShared>,
    rx_state: &Arc<Mutex<RxState>>,
    ready_tx: &watch::Sender<ReadyState>,
    pool: &BufferPool,
) {
    let mut reader = ScrubBufReader::new(reader);
    let mut ack = [0_u8; HANDSHAKE_RESPONSE_MAGIC.len()];
    if reader.read_exact(&mut ack).is_err() || &ack != HANDSHAKE_RESPONSE_MAGIC {
        fail_transport(tx, rx_state, ready_tx, pool);
        return;
    }
    {
        let mut state = lock_unpoisoned(&tx.state);
        state.ack_received = true;
    }
    tx.writer_ready.notify_one();
    loop {
        let header = match read_header(&mut reader) {
            Ok(HeaderRead::Frame(header)) => header,
            Ok(HeaderRead::CleanEof) | Err(_) => {
                fail_transport(tx, rx_state, ready_tx, pool);
                break;
            }
        };
        if handle_reader_frame(&mut reader, tx, rx_state, ready_tx, pool, header).is_err() {
            fail_transport(tx, rx_state, ready_tx, pool);
            break;
        }
    }
}

fn flush_writer_scratch(
    writer: &mut (impl Write + ?Sized),
    frame_scratch: &mut Vec<u8>,
) -> io::Result<()> {
    let result = writer.write_all(frame_scratch);
    crate::scrub_bytes(frame_scratch);
    frame_scratch.clear();
    result
}

fn write_outgoing(
    writer: &mut (impl Write + ?Sized),
    scratch: &mut Vec<u8>,
    outgoing: &OutgoingWrite,
    next_len: Option<usize>,
) -> io::Result<()> {
    let control_header;
    let wire = if outgoing.wire.is_empty() {
        control_header = encode_header(outgoing.stream_id, outgoing.kind, 0);
        control_header.as_slice()
    } else {
        outgoing.wire.as_slice()
    };
    if scratch.len() + wire.len() > PIPE_BUF_CAPACITY {
        flush_writer_scratch(writer, scratch)?;
    }
    // A packet that cannot share this OS write with a neighbor can go straight
    // to the pipe. Short adjacent packets still share a single write.
    if scratch.is_empty() && next_len.is_none_or(|len| wire.len() + len > PIPE_BUF_CAPACITY) {
        writer.write_all(wire)
    } else {
        scratch.extend_from_slice(wire);
        Ok(())
    }
}

fn run_writer<W: Write>(
    mut writer: W,
    handshake_key: ScrubHandshake,
    pending_sections: Vec<[u8; VERIFIED_SECTION_PAYLOAD_BYTES]>,
    tx: &Arc<TxShared>,
    rx_state: &Arc<Mutex<RxState>>,
    ready_tx: &watch::Sender<ReadyState>,
    pool: &BufferPool,
) {
    let handshake_result = writer
        .write_all(HANDSHAKE_REQUEST_MAGIC)
        .and_then(|()| writer.write_all(handshake_key.0.as_slice()))
        .and_then(|()| writer.flush());
    drop(handshake_key);
    if handshake_result.is_err() {
        fail_transport(tx, rx_state, ready_tx, pool);
        return;
    }

    if !pending_sections.is_empty() {
        let should_emit = {
            let mut state = lock_unpoisoned(&tx.state);
            while !state.ack_received && !state.failed && !state.closed {
                state = wait_unpoisoned(&tx.writer_ready, state);
            }
            state.ack_received && !state.failed && !state.closed
        };
        if !should_emit {
            return;
        }
        let mut emit_result = Ok(());
        for payload in pending_sections {
            if let Err(error) = write_raw_frame(&mut writer, 0, KIND_VERIFIED_SECTION, &payload) {
                emit_result = Err(error);
                break;
            }
        }
        if emit_result.is_ok() {
            emit_result = writer.flush();
        }
        if emit_result.is_err() {
            fail_transport(tx, rx_state, ready_tx, pool);
            return;
        }
    }

    let mut batch = Vec::new();
    let mut frame_scratch = Vec::with_capacity(PIPE_BUF_CAPACITY);
    loop {
        let batch_seq = {
            let mut state = lock_unpoisoned(&tx.state);
            while state.queue.is_empty() && !state.closed && !state.failed {
                state = wait_unpoisoned(&tx.writer_ready, state);
            }
            if state.failed || (state.queue.is_empty() && state.closed) {
                break;
            }
            while let Some(write) = state.queue.pop_front() {
                if matches!(write.kind, KIND_DATA | KIND_EOF) && state.is_reset(write.stream_id) {
                    if write.data_frames > 0 {
                        state.record_dropped_data(write.stream_id);
                    }
                    pool.recycle(write.wire);
                    continue;
                }
                batch.push(write);
            }
            state.queued_data_frames = 0;
            let waker = state.write_waker.take();
            let seq = state.enqueued_seq;
            drop(state);
            if let Some(waker) = waker {
                waker.wake();
            }
            seq
        };

        let mut io_result = Ok(());
        let mut pending = batch.drain(..).peekable();
        while let Some(outgoing) = pending.next() {
            if io_result.is_ok() {
                io_result = write_outgoing(
                    &mut writer,
                    &mut frame_scratch,
                    &outgoing,
                    pending.peek().map(OutgoingWrite::wire_len),
                );
            }
            pool.recycle(outgoing.wire);
        }
        if io_result.is_ok() && !frame_scratch.is_empty() {
            io_result = flush_writer_scratch(&mut writer, &mut frame_scratch);
        } else {
            crate::scrub_bytes(&mut frame_scratch);
            frame_scratch.clear();
        }
        if io_result.is_ok() {
            io_result = writer.flush();
        }

        if io_result.is_err() {
            fail_transport(tx, rx_state, ready_tx, pool);
            break;
        }

        let mut state = lock_unpoisoned(&tx.state);
        state.flushed_seq = state.flushed_seq.max(batch_seq);
        if let Some(waker) = state.flush_waker.take() {
            waker.wake();
        }
    }
    crate::scrub_bytes(&mut frame_scratch);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const VALID_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    struct PipeQueue {
        bytes: VecDeque<u8>,
        closed: bool,
        waiting_readers: usize,
    }

    struct MemoryStream {
        shared: Arc<(Mutex<PipeQueue>, Condvar)>,
    }

    impl MemoryStream {
        fn buffered_bytes(&self) -> usize {
            lock_unpoisoned(&self.shared.0).bytes.len()
        }

        fn wait_for_reader_idle(&self) {
            let mut guard = lock_unpoisoned(&self.shared.0);
            while !guard.closed && (!guard.bytes.is_empty() || guard.waiting_readers == 0) {
                guard = wait_unpoisoned(&self.shared.1, guard);
            }
        }
    }

    fn memory_channel() -> (MemoryStream, MemoryStream) {
        let shared = Arc::new((
            Mutex::new(PipeQueue {
                bytes: VecDeque::new(),
                closed: false,
                waiting_readers: 0,
            }),
            Condvar::new(),
        ));
        (
            MemoryStream {
                shared: Arc::clone(&shared),
            },
            MemoryStream { shared },
        )
    }

    impl Drop for MemoryStream {
        fn drop(&mut self) {
            let mut guard = lock_unpoisoned(&self.shared.0);
            guard.closed = true;
            drop(guard);
            self.shared.1.notify_all();
        }
    }

    impl Read for MemoryStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut guard = lock_unpoisoned(&self.shared.0);
            if guard.bytes.is_empty() && !guard.closed {
                guard.waiting_readers += 1;
                self.shared.1.notify_all();
                while guard.bytes.is_empty() && !guard.closed {
                    guard = wait_unpoisoned(&self.shared.1, guard);
                }
                guard.waiting_readers -= 1;
            }
            let count = guard.bytes.len().min(buf.len());
            for slot in &mut buf[..count] {
                *slot = guard.bytes.pop_front().unwrap_or(0);
            }
            Ok(count)
        }
    }

    impl Write for MemoryStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let mut guard = lock_unpoisoned(&self.shared.0);
            guard.bytes.extend(buf.iter().copied());
            drop(guard);
            self.shared.1.notify_all();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn write_frame(
        writer: &mut (impl Write + ?Sized),
        stream_id: u32,
        kind: u8,
        payload: &[u8],
    ) -> io::Result<()> {
        write_test_frame(writer, stream_id, kind, payload)
    }

    fn read_frame(reader: &mut (impl Read + ?Sized)) -> io::Result<(u32, u8, Vec<u8>)> {
        read_test_frame_opt(reader)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "eof"))
    }

    fn run_async(future: impl Future<Output = io::Result<()>>) -> io::Result<()> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(future)
    }

    fn complete_handshake(
        p_to_c_r: &mut (impl Read + ?Sized),
        c_to_p_w: &mut (impl Write + ?Sized),
    ) -> io::Result<()> {
        let mut handshake = [0_u8; 8 + KEY_HEX_BYTES];
        p_to_c_r.read_exact(&mut handshake)?;
        assert_eq!(&handshake[..8], HANDSHAKE_REQUEST_MAGIC);
        assert_eq!(&handshake[8..], VALID_KEY.as_bytes());
        c_to_p_w.write_all(HANDSHAKE_RESPONSE_MAGIC)?;
        c_to_p_w.flush()
    }

    async fn ready_memory_backend() -> io::Result<(PipeBackend, MemoryStream, MemoryStream)> {
        let (p_to_c_w, mut p_to_c_r) = memory_channel();
        let (mut c_to_p_w, c_to_p_r) = memory_channel();
        let backend = PipeBackend::from_io(c_to_p_r, p_to_c_w, VALID_KEY)
            .map_err(|_| io::Error::other("PipeBackend::from_io failed"))?;
        complete_handshake(&mut p_to_c_r, &mut c_to_p_w)?;
        write_frame(&mut c_to_p_w, 0, KIND_SERVER_READY, &[])?;
        backend
            .wait_server_ready(Instant::now() + Duration::from_secs(2))
            .await
            .map_err(|_| io::Error::other("wait_server_ready failed"))?;
        Ok((backend, p_to_c_r, c_to_p_w))
    }

    #[test]
    fn already_ready_worker_cannot_satisfy_expired_pipe_deadline() -> io::Result<()> {
        run_async(async {
            let (backend, _reader, _writer) = ready_memory_backend().await?;
            assert_eq!(
                backend.wait_server_ready(Instant::now()).await,
                Err(BackendError::Deadline),
            );
            Ok(())
        })
    }

    #[test]
    fn handshake_readiness_large_exchanges_and_drop_reset_work_end_to_end() -> io::Result<()> {
        run_async(async {
            let (p_to_c_w, mut p_to_c_r) = memory_channel();
            let (mut c_to_p_w, c_to_p_r) = memory_channel();

            let backend = PipeBackend::from_io(c_to_p_r, p_to_c_w, VALID_KEY)
                .map_err(|_| io::Error::other("PipeBackend::from_io failed"))?;
            complete_handshake(&mut p_to_c_r, &mut c_to_p_w)?;

            // Calling wait_server_ready concurrently before KIND_SERVER_READY arrives must wait and succeed.
            let (send_ready_tx, send_ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
            let server_ready_sender = std::thread::spawn(move || -> io::Result<MemoryStream> {
                let _ = send_ready_rx.recv();
                write_frame(&mut c_to_p_w, 0, KIND_SERVER_READY, &[])?;
                Ok(c_to_p_w)
            });
            {
                let mut ready = std::pin::pin!(
                    backend.wait_server_ready(Instant::now() + Duration::from_secs(2))
                );
                let mut signaled = false;
                std::future::poll_fn(|cx| {
                    let poll = ready.as_mut().poll(cx);
                    if poll.is_pending() && !signaled {
                        signaled = true;
                        let _ = send_ready_tx.send(());
                    }
                    poll
                })
                .await
                .map_err(|_| io::Error::other("wait_server_ready failed"))?;
            }
            let mut c_to_p_w = server_ready_sender
                .join()
                .map_err(|_| io::Error::other("server ready thread panicked"))??;

            // Calling wait_server_ready again after readiness already arrived returns immediately.
            backend
                .wait_server_ready(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("second wait_server_ready failed"))?;

            // Exchange 1: >16 KiB write + server EOF + drop emits KIND_EOF.
            let payload: Vec<u8> = (0..=255_u8).cycle().take(MAX_FRAME_PAYLOAD + 512).collect();
            let mut s1 = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 1 failed"))?;
            s1.write_all(&payload).await?;
            s1.flush().await?;
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_OPEN, Vec::new()));
            let (id_a, kind_a, data_a) = read_frame(&mut p_to_c_r)?;
            let (id_b, kind_b, data_b) = read_frame(&mut p_to_c_r)?;
            assert_eq!(
                (id_a, kind_a, data_a.len()),
                (1, KIND_DATA, MAX_FRAME_PAYLOAD)
            );
            assert_eq!((id_b, kind_b, data_b.len()), (1, KIND_DATA, 512));
            assert_eq!([data_a, data_b].concat(), payload);

            write_frame(&mut c_to_p_w, 1, KIND_DATA, b"HTTP/1.1 200 OK\r\n\r\n")?;
            write_frame(&mut c_to_p_w, 1, KIND_EOF, &[])?;
            let mut reply = Vec::new();
            s1.read_to_end(&mut reply).await?;
            assert_eq!(reply, b"HTTP/1.1 200 OK\r\n\r\n");
            drop(s1);
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_EOF, Vec::new()));

            // Exchange 2: early drop without server EOF sends KIND_RESET and safely ignores trailing server frames.
            let mut s2 = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 2 failed"))?;
            s2.write_all(b"POST /v1/chat/completions").await?;
            s2.flush().await?;
            assert_eq!(read_frame(&mut p_to_c_r)?, (2, KIND_OPEN, Vec::new()));
            assert_eq!(
                read_frame(&mut p_to_c_r)?,
                (2, KIND_DATA, b"POST /v1/chat/completions".to_vec())
            );
            drop(s2);
            assert_eq!(read_frame(&mut p_to_c_r)?, (2, KIND_RESET, Vec::new()));
            // Trailing server frame on dropped stream 2 must not break subsequent stream 3.
            write_frame(&mut c_to_p_w, 2, KIND_EOF, &[])?;

            let mut s3 = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 3 failed"))?;
            assert_eq!(read_frame(&mut p_to_c_r)?, (3, KIND_OPEN, Vec::new()));
            write_frame(&mut c_to_p_w, 3, KIND_DATA, b"ok")?;
            write_frame(&mut c_to_p_w, 3, KIND_EOF, &[])?;
            let mut s3_reply = Vec::new();
            s3.read_to_end(&mut s3_reply).await?;
            assert_eq!(s3_reply, b"ok");
            Ok(())
        })
    }

    #[test]
    fn buffer_pool_reuses_empty_packets_within_byte_budget() {
        let pool = BufferPool::new();
        assert_eq!(pool.len(), 0);

        let first = pool.take_from_slice(b"secret-payload");
        assert!(first.capacity() >= MAX_FRAME_PAYLOAD);
        let first_ptr = first.as_ptr();
        pool.recycle(first);
        assert_eq!(pool.len(), 1);

        // The reader can append directly to the same allocation.
        let second = pool.take_raw(MAX_FRAME_PAYLOAD);
        assert_eq!(pool.len(), 0);
        assert_eq!(second.as_ptr(), first_ptr);
        assert!(second.is_empty());
        pool.recycle(second);

        // Undersized and oversized buffers are never retained in the free-list.
        pool.recycle(Vec::with_capacity(64));
        pool.recycle(Vec::with_capacity(MAX_FRAME_PAYLOAD * 3));
        assert_eq!(pool.len(), 1);

        // The free-list enforces FREE_LIST_CAPACITY.
        let mut held = Vec::with_capacity(FREE_LIST_CAPACITY + 4);
        for _ in 0..(FREE_LIST_CAPACITY + 4) {
            held.push(pool.take_raw(MAX_FRAME_PAYLOAD));
        }
        for buf in held {
            pool.recycle(buf);
        }
        assert_eq!(pool.len(), FREE_LIST_CAPACITY);

        let held: Vec<_> = (0..4).map(|_| pool.take_raw(MAX_FRAME_PAYLOAD)).collect();
        let capacity = PIPE_BUF_CAPACITY;
        let mut outgoing = pool.take_raw(capacity);
        outgoing.extend_from_slice(b"sent bytes");
        let outgoing_ptr = outgoing.as_ptr();
        pool.recycle(outgoing);
        let outgoing = pool.take_raw(capacity);
        assert_eq!(outgoing.as_ptr(), outgoing_ptr);
        assert!(outgoing.is_empty());
        pool.recycle(outgoing);
        for buf in held {
            pool.recycle(buf);
        }
        let free = lock_unpoisoned(&pool.0);
        assert!(free.bytes <= FREE_LIST_BYTES);
        assert_eq!(
            free.bytes,
            free.buffers.iter().map(Vec::capacity).sum::<usize>()
        );
    }

    #[test]
    fn pipe_transport_recycles_buffers_across_frames_and_resets() -> io::Result<()> {
        run_async(async {
            let (backend, mut p_to_c_r, mut c_to_p_w) = ready_memory_backend().await?;

            // Stream 1 writes and reads multiple frames, then consumes until EOF.
            let mut s1 = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 1 failed"))?;
            let outbound = vec![0xab_u8; MAX_FRAME_PAYLOAD + 128];
            s1.write_all(&outbound).await?;
            s1.flush().await?;
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_OPEN, Vec::new()));
            let (_, _, f1) = read_frame(&mut p_to_c_r)?;
            let (_, _, f2) = read_frame(&mut p_to_c_r)?;
            assert_eq!([f1, f2].concat(), outbound);

            let inbound = vec![0xcd_u8; MAX_FRAME_PAYLOAD];
            write_frame(&mut c_to_p_w, 1, KIND_DATA, &inbound)?;
            write_frame(&mut c_to_p_w, 1, KIND_DATA, b"tail")?;
            write_frame(&mut c_to_p_w, 1, KIND_EOF, &[])?;
            let mut reply = Vec::new();
            s1.read_to_end(&mut reply).await?;
            assert_eq!(&reply[..MAX_FRAME_PAYLOAD], inbound.as_slice());
            assert_eq!(&reply[MAX_FRAME_PAYLOAD..], b"tail");
            drop(s1);
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_EOF, Vec::new()));
            assert!(backend.pool.len() >= 1);

            // Stream 2 writes a queued data frame then resets early; unread RX frame is also recycled.
            let mut s2 = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 2 failed"))?;
            s2.write_all(b"aborted").await?;
            write_frame(&mut c_to_p_w, 2, KIND_DATA, b"unread-rx")?;
            // Let reader enqueue the RX chunk before dropping s2.
            c_to_p_w.wait_for_reader_idle();
            drop(s2);
            assert!(backend.pool.len() >= 1);
            assert!(backend.pool.len() <= FREE_LIST_CAPACITY);
            Ok(())
        })
    }

    fn sample_attestation(slot: u32, child_handle: u64, bytes: u64) -> VerifiedSectionAttestation {
        let mut sha256 = [0_u8; 32];
        for (index, byte) in sha256.iter_mut().enumerate() {
            *byte = u8::try_from(index).unwrap_or(0) ^ u8::try_from(slot & 0xff).unwrap_or(0);
        }
        VerifiedSectionAttestation {
            slot,
            child_handle,
            bytes,
            sha256,
        }
    }

    #[test]
    fn verified_section_payload_encodes_52_le_bytes_and_rejects_invalid_bounds()
    -> Result<(), BackendError> {
        let attestation = sample_attestation(3, 0x0123_4567_89ab_cdef, 0x1020_3040_5060_7080);
        let payload = encode_verified_section_payload(&attestation)?;
        assert_eq!(payload.len(), 52);
        assert_eq!(&payload[0..4], &3_u32.to_le_bytes());
        assert_eq!(&payload[4..12], &0x0123_4567_89ab_cdef_u64.to_le_bytes());
        assert_eq!(&payload[12..20], &0x1020_3040_5060_7080_u64.to_le_bytes());
        assert_eq!(&payload[20..52], &attestation.sha256);

        assert_eq!(
            encode_verified_section_payload(&VerifiedSectionAttestation {
                child_handle: 0,
                ..attestation
            }),
            Err(BackendError::Configuration)
        );
        assert_eq!(
            encode_verified_section_payload(&VerifiedSectionAttestation {
                bytes: 0,
                ..attestation
            }),
            Err(BackendError::Configuration)
        );

        let exact_max: Vec<VerifiedSectionAttestation> = (0..8_u32)
            .map(|slot| sample_attestation(slot, u64::from(slot) + 100, u64::from(slot) + 4096))
            .collect();
        assert_eq!(
            encode_verified_sections(&exact_max).map(|encoded| encoded.len()),
            Ok(MAX_VERIFIED_SECTIONS)
        );

        let mut too_many = exact_max;
        too_many.push(sample_attestation(8, 200, 4096));
        assert_eq!(
            encode_verified_sections(&too_many),
            Err(BackendError::Configuration)
        );

        assert_eq!(
            encode_verified_sections(&[
                sample_attestation(2, 100, 512),
                sample_attestation(2, 104, 1024),
            ]),
            Err(BackendError::Configuration)
        );
        Ok(())
    }

    #[test]
    fn from_io_with_sections_rejects_invalid_attestations_before_spawning_threads() {
        let invalid_cases = [
            (0..=u32::try_from(MAX_VERIFIED_SECTIONS).unwrap_or(8))
                .map(|slot| sample_attestation(slot, u64::from(slot) + 10, 64))
                .collect::<Vec<_>>(),
            vec![
                sample_attestation(1, 0x10, 64),
                sample_attestation(1, 0x20, 128),
            ],
            vec![sample_attestation(0, 0, 64)],
            vec![sample_attestation(0, 0x10, 0)],
        ];
        for sections in invalid_cases {
            let (p_to_c_w, mut p_to_c_r) = memory_channel();
            let (_c_to_p_w, c_to_p_r) = memory_channel();
            assert!(matches!(
                PipeBackend::from_io_with_sections(c_to_p_r, p_to_c_w, VALID_KEY, &sections),
                Err(BackendError::Configuration)
            ));
            let mut drained = Vec::new();
            assert!(p_to_c_r.read_to_end(&mut drained).is_ok());
            assert!(drained.is_empty());
        }
    }

    fn assert_verified_section(
        reader: &mut (impl Read + ?Sized),
        expected: &VerifiedSectionAttestation,
    ) -> io::Result<()> {
        let (stream_id, kind, payload) = read_frame(reader)?;
        assert_eq!(stream_id, 0);
        assert_eq!(kind, KIND_VERIFIED_SECTION);
        let expected_payload = encode_verified_section_payload(expected)
            .map_err(|_| io::Error::other("encode_verified_section_payload failed"))?;
        assert_eq!(payload, expected_payload.as_slice());
        Ok(())
    }

    #[test]
    fn from_io_with_sections_emits_frames_after_sb2okay1_and_before_server_ready() -> io::Result<()>
    {
        run_async(async {
            let sections = [
                sample_attestation(0, 0x110, 8192),
                sample_attestation(3, 0x220, 16384),
            ];
            let (p_to_c_w, mut p_to_c_r) = memory_channel();
            let (mut c_to_p_w, c_to_p_r) = memory_channel();

            let backend =
                PipeBackend::from_io_with_sections(c_to_p_r, p_to_c_w, VALID_KEY, &sections)
                    .map_err(|_| io::Error::other("from_io_with_sections failed"))?;

            let mut handshake = [0_u8; 8 + KEY_HEX_BYTES];
            p_to_c_r.read_exact(&mut handshake)?;
            assert_eq!(&handshake[..8], HANDSHAKE_REQUEST_MAGIC);
            assert_eq!(&handshake[8..], VALID_KEY.as_bytes());

            // No KIND_VERIFIED_SECTION frame may be emitted before SB2OKAY1 arrives.
            c_to_p_w.wait_for_reader_idle();
            assert_eq!(p_to_c_r.buffered_bytes(), 0);

            c_to_p_w.write_all(HANDSHAKE_RESPONSE_MAGIC)?;
            c_to_p_w.flush()?;

            for expected in &sections {
                assert_verified_section(&mut p_to_c_r, expected)?;
            }

            // wait_server_ready stays pending until KIND_SERVER_READY is sent after attestation.
            assert!(
                matches!(
                    backend.wait_server_ready(Instant::now()).await,
                    Err(BackendError::Deadline)
                ),
                "wait_server_ready completed before KIND_SERVER_READY"
            );

            write_frame(&mut c_to_p_w, 0, KIND_SERVER_READY, &[])?;
            backend
                .wait_server_ready(Instant::now() + Duration::from_secs(2))
                .await
                .map_err(|_| io::Error::other("wait_server_ready failed"))?;

            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect after verified sections failed"))?;
            stream.write_all(b"GET /v1/models HTTP/1.1\r\n\r\n").await?;
            stream.flush().await?;
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_OPEN, Vec::new()));
            assert_eq!(
                read_frame(&mut p_to_c_r)?,
                (1, KIND_DATA, b"GET /v1/models HTTP/1.1\r\n\r\n".to_vec())
            );
            write_frame(&mut c_to_p_w, 1, KIND_DATA, b"HTTP/1.1 200 OK\r\n\r\n")?;
            write_frame(&mut c_to_p_w, 1, KIND_EOF, &[])?;
            let mut reply = Vec::new();
            stream.read_to_end(&mut reply).await?;
            assert_eq!(reply, b"HTTP/1.1 200 OK\r\n\r\n");
            drop(stream);
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_EOF, Vec::new()));
            Ok(())
        })
    }

    #[test]
    fn from_io_with_sections_suppresses_attestations_when_ack_fails() -> io::Result<()> {
        run_async(async {
            let sections = [sample_attestation(0, 0x330, 4096)];
            let (p_to_c_w, mut p_to_c_r) = memory_channel();
            let (mut c_to_p_w, c_to_p_r) = memory_channel();

            let backend =
                PipeBackend::from_io_with_sections(c_to_p_r, p_to_c_w, VALID_KEY, &sections)
                    .map_err(|_| io::Error::other("from_io_with_sections failed"))?;

            let mut handshake = [0_u8; 8 + KEY_HEX_BYTES];
            p_to_c_r.read_exact(&mut handshake)?;
            c_to_p_w.write_all(b"BADACK01")?;
            c_to_p_w.flush()?;

            assert!(matches!(
                backend
                    .wait_server_ready(Instant::now() + Duration::from_secs(2))
                    .await,
                Err(BackendError::Io)
            ));
            let mut trailing = Vec::new();
            p_to_c_r.read_to_end(&mut trailing)?;
            assert!(trailing.is_empty());
            Ok(())
        })
    }

    #[test]
    fn connect_stdio_with_sections_exchanges_attestations_over_os_pipes() -> io::Result<()> {
        use std::os::windows::io::OwnedHandle;

        run_async(async {
            let (mut p_to_c_r, p_to_c_w) = io::pipe()?;
            let (c_to_p_r, mut c_to_p_w) = io::pipe()?;
            let sections = [sample_attestation(0, 0x440, 12_288)];

            let backend = PipeBackend::connect_stdio_with_sections(
                File::from(OwnedHandle::from(p_to_c_w)),
                File::from(OwnedHandle::from(c_to_p_r)),
                VALID_KEY,
                &sections,
            )
            .map_err(|_| io::Error::other("connect_stdio_with_sections failed"))?;

            complete_handshake(&mut p_to_c_r, &mut c_to_p_w)?;
            assert_verified_section(&mut p_to_c_r, &sections[0])?;

            write_frame(&mut c_to_p_w, 0, KIND_SERVER_READY, &[])?;
            backend
                .wait_server_ready(Instant::now() + Duration::from_secs(2))
                .await
                .map_err(|_| io::Error::other("wait_server_ready failed"))?;
            Ok(())
        })
    }

    #[test]
    fn write_raw_frame_coalesces_header_and_payload_into_single_write() -> io::Result<()> {
        struct CountingWriter {
            bytes: Vec<u8>,
            write_calls: usize,
        }
        impl Write for CountingWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.write_calls += 1;
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut writer = CountingWriter {
            bytes: Vec::new(),
            write_calls: 0,
        };
        let payload = b"HTTP/1.1 200 OK\r\n\r\n";
        write_raw_frame(&mut writer, 7, KIND_DATA, payload)?;
        assert_eq!(writer.write_calls, 1);
        let mut cursor = io::Cursor::new(writer.bytes);
        assert_eq!(
            read_test_frame_opt(&mut cursor)?,
            Some((7, KIND_DATA, payload.to_vec()))
        );
        Ok(())
    }

    #[test]
    fn pipe_stream_write_vectored_all_packs_twelve_slices_into_single_data_frame() -> io::Result<()>
    {
        run_async(async {
            let (backend, mut p_to_c_r, _c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect failed"))?;
            assert!(stream.is_write_vectored());

            let parts: [&[u8]; 12] = [
                b"POST /v1/chat/completions HTTP/1.1\r\n",
                b"Host: 127.0.0.1:1024\r\n",
                b"Authorization: Bearer ",
                b"0123456789abcdef",
                b"\r\n",
                b"Content-Type: application/json\r\n",
                b"Connection: close\r\n",
                b"Content-Length: ",
                b"29",
                b"\r\n\r\n",
                b"{\"messages\":[{\"role\":\"user\",",
                b"\"content\":\"hi\"}]}",
            ];
            let expected: Vec<u8> = parts
                .iter()
                .flat_map(|slice| slice.iter().copied())
                .collect();
            assert!(expected.len() < MAX_FRAME_PAYLOAD);

            let mut slices: [io::IoSlice<'_>; 12] = parts.map(io::IoSlice::new);
            crate::wire::write_vectored_all(&mut stream, &mut slices).await?;

            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_OPEN, Vec::new()));
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_DATA, expected));
            assert_eq!(p_to_c_r.buffered_bytes(), 0);
            Ok(())
        })
    }

    #[test]
    fn pipe_stream_vectored_write_fills_pipe_buffer_and_preserves_the_tail() -> io::Result<()> {
        run_async(async {
            let (backend, mut p_to_c_r, _c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect failed"))?;
            let batch_bytes = MAX_WRITE_PAYLOAD;
            let payload: Vec<u8> = (0..=250_u8).cycle().take(batch_bytes + 47).collect();
            let parts = [
                &payload[..57],
                &[],
                &payload[57..MAX_FRAME_PAYLOAD + 23],
                &payload[MAX_FRAME_PAYLOAD + 23..],
            ];
            let mut slices = parts.map(io::IoSlice::new);
            let mut remaining = slices.as_mut_slice();

            let written = stream.write_vectored(remaining).await?;
            assert_eq!(written, batch_bytes);
            io::IoSlice::advance_slices(&mut remaining, written);
            crate::wire::write_vectored_all(&mut stream, remaining).await?;

            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_OPEN, Vec::new()));
            let mut wire_bytes = 0;
            let mut frame_count = 0;
            for expected in payload[..batch_bytes].chunks(MAX_FRAME_PAYLOAD) {
                let (stream_id, kind, data) = read_frame(&mut p_to_c_r)?;
                assert_eq!((stream_id, kind, data.as_slice()), (1, KIND_DATA, expected));
                wire_bytes += FRAME_HEADER_BYTES + data.len();
                frame_count += 1;
            }
            assert_eq!(wire_bytes, PIPE_BUF_CAPACITY);
            assert_eq!(frame_count, MAX_WRITE_FRAMES);
            let (stream_id, kind, data) = read_frame(&mut p_to_c_r)?;
            assert_eq!(
                (stream_id, kind, data.as_slice()),
                (1, KIND_DATA, &payload[batch_bytes..])
            );
            assert_eq!(p_to_c_r.buffered_bytes(), 0);
            Ok(())
        })
    }

    #[test]
    fn writer_uses_owned_wire_storage_for_standalone_data_and_groups_small_neighbors()
    -> io::Result<()> {
        struct FirstWrite<'a> {
            expected: &'a [u8],
            calls: usize,
        }

        impl Write for FirstWrite<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.calls += 1;
                assert_eq!(bytes.as_ptr(), self.expected.as_ptr());
                assert_eq!(bytes, self.expected);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut wire = Vec::new();
        write_test_frame(&mut wire, 5, KIND_DATA, b"body")?;
        let data = OutgoingWrite {
            stream_id: 5,
            kind: KIND_DATA,
            data_frames: 1,
            wire,
        };
        let mut writer = FirstWrite {
            expected: &data.wire,
            calls: 0,
        };
        let mut scratch = Vec::with_capacity(PIPE_BUF_CAPACITY);
        write_outgoing(&mut writer, &mut scratch, &data, None)?;
        assert_eq!(writer.calls, 1);
        assert!(scratch.is_empty());

        let open = OutgoingWrite {
            stream_id: 5,
            kind: KIND_OPEN,
            data_frames: 0,
            wire: Vec::new(),
        };
        write_outgoing(&mut writer, &mut scratch, &open, Some(data.wire_len()))?;
        write_outgoing(&mut writer, &mut scratch, &data, None)?;
        assert_eq!(writer.calls, 1);
        let mut combined = Vec::new();
        flush_writer_scratch(&mut combined, &mut scratch)?;
        let mut frames = combined.as_slice();
        assert_eq!(read_frame(&mut frames)?, (5, KIND_OPEN, Vec::new()));
        assert_eq!(read_frame(&mut frames)?, (5, KIND_DATA, b"body".to_vec()));
        assert!(frames.is_empty());
        Ok(())
    }

    #[test]
    fn scrub_buf_reader_decodes_back_to_back_frames_without_blocking() -> io::Result<()> {
        struct CountingSingleRead {
            chunks: VecDeque<Vec<u8>>,
            read_calls: usize,
        }
        impl Read for CountingSingleRead {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.read_calls += 1;
                let Some(mut front) = self.chunks.pop_front() else {
                    return Ok(0);
                };
                let count = front.len().min(buf.len());
                buf[..count].copy_from_slice(&front[..count]);
                if count < front.len() {
                    self.chunks.push_front(front.split_off(count));
                }
                Ok(count)
            }
        }

        let mut wire = Vec::new();
        for (stream_id, kind, payload) in [
            (0_u32, KIND_SERVER_READY, b"".as_slice()),
            (1, KIND_DATA, b"data: {\"delta\":\"a\"}\n\n"),
            (1, KIND_DATA, b"data: [DONE]\n\n"),
            (1, KIND_EOF, b""),
        ] {
            write_test_frame(&mut wire, stream_id, kind, payload)?;
        }
        assert!(wire.len() < PIPE_BUF_CAPACITY);

        let mut reader = ScrubBufReader::new(CountingSingleRead {
            chunks: VecDeque::from([wire]),
            read_calls: 0,
        });
        assert_eq!(
            read_test_frame_opt(&mut reader)?,
            Some((0, KIND_SERVER_READY, Vec::new()))
        );
        assert_eq!(
            read_test_frame_opt(&mut reader)?,
            Some((1, KIND_DATA, b"data: {\"delta\":\"a\"}\n\n".to_vec()))
        );
        assert_eq!(
            read_test_frame_opt(&mut reader)?,
            Some((1, KIND_DATA, b"data: [DONE]\n\n".to_vec()))
        );
        assert_eq!(
            read_test_frame_opt(&mut reader)?,
            Some((1, KIND_EOF, Vec::new()))
        );
        assert_eq!(reader.inner.read_calls, 1);
        assert_eq!(read_test_frame_opt(&mut reader)?, None);
        Ok(())
    }

    #[test]
    fn pooled_read_payload_keeps_frame_bounds_and_truncated_prefix() -> io::Result<()> {
        let pool = BufferPool::new();
        let mut payload = pool.take_raw(MAX_FRAME_PAYLOAD);
        let input = Read::chain(b"first".as_slice(), b"-tailnext".as_slice());
        let mut reader = ScrubBufReader::new(input);
        reader.read_payload(&mut payload, 10)?;
        assert_eq!(payload, b"first-tail");
        pool.recycle(payload);

        let mut payload = pool.take_raw(MAX_FRAME_PAYLOAD);
        assert!(matches!(
            reader.read_payload(&mut payload, 5),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof
        ));
        assert_eq!(payload, b"next");
        pool.recycle(payload);
        assert!(pool.take_raw(MAX_FRAME_PAYLOAD).is_empty());
        Ok(())
    }

    #[test]
    fn clean_eof_wakes_writer_and_allows_teardown_join() -> io::Result<()> {
        run_async(async {
            let (backend, mut p_to_c_r, c_to_p_w) = ready_memory_backend().await?;
            drop(c_to_p_w);
            let mut trailing = Vec::new();
            p_to_c_r.read_to_end(&mut trailing)?;
            assert!(trailing.is_empty());
            drop(backend);
            Ok(())
        })
    }

    #[test]
    fn full_rx_channel_surfaces_broken_pipe_on_reset_and_failure() -> io::Result<()> {
        run_async(async {
            // 1. KIND_RESET with full 64-entry RX channel.
            let (backend, _p_to_c_r, mut c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 1 failed"))?;
            for _ in 0..CHANNEL_CAPACITY {
                write_frame(&mut c_to_p_w, 1, KIND_DATA, b"x")?;
            }
            c_to_p_w.wait_for_reader_idle();
            write_frame(&mut c_to_p_w, 1, KIND_RESET, &[])?;
            c_to_p_w.wait_for_reader_idle();
            let mut out = Vec::new();
            let err =
                stream.read_to_end(&mut out).await.err().ok_or_else(|| {
                    io::Error::other("expected BrokenPipe after full-RX KIND_RESET")
                })?;
            assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            drop(stream);
            drop(backend);

            // 2. fail_transport with full 64-entry RX channel.
            let (backend, _p_to_c_r, mut c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 2 failed"))?;
            for _ in 0..CHANNEL_CAPACITY {
                write_frame(&mut c_to_p_w, 1, KIND_DATA, b"y")?;
            }
            c_to_p_w.wait_for_reader_idle();
            // Invalid frame kind triggers fail_transport.
            write_frame(&mut c_to_p_w, 0, 255, &[])?;
            let mut out = Vec::new();
            let err = stream.read_to_end(&mut out).await.err().ok_or_else(|| {
                io::Error::other("expected BrokenPipe after full-RX fail_transport")
            })?;
            assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            Ok(())
        })
    }

    #[test]
    fn connect_rejects_expired_deadline() -> io::Result<()> {
        run_async(async {
            let (backend, _p_to_c_r, _c_to_p_w) = ready_memory_backend().await?;
            let expired = Instant::now() - Duration::from_millis(1);
            assert!(matches!(
                backend.connect(expired).await,
                Err(BackendError::Deadline)
            ));
            Ok(())
        })
    }

    #[test]
    fn full_rx_channel_surfaces_broken_pipe_on_clean_eof_and_succeeds_on_kind_eof() -> io::Result<()>
    {
        run_async(async {
            // 1. CleanEof with active stream and full 64-entry RX channel surfaces BrokenPipe.
            let (backend, _p_to_c_r, mut c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 1 failed"))?;
            for _ in 0..CHANNEL_CAPACITY {
                write_frame(&mut c_to_p_w, 1, KIND_DATA, b"x")?;
            }
            c_to_p_w.wait_for_reader_idle();
            drop(c_to_p_w);
            let mut out = Vec::new();
            let err =
                stream.read_to_end(&mut out).await.err().ok_or_else(|| {
                    io::Error::other("expected BrokenPipe after full-RX CleanEof")
                })?;
            assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            drop(stream);
            drop(backend);

            // 2. Normal KIND_EOF with full 64-entry RX channel succeeds without error.
            let (backend, _p_to_c_r, mut c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect 2 failed"))?;
            for _ in 0..CHANNEL_CAPACITY {
                write_frame(&mut c_to_p_w, 1, KIND_DATA, b"z")?;
            }
            c_to_p_w.wait_for_reader_idle();
            write_frame(&mut c_to_p_w, 1, KIND_EOF, &[])?;
            c_to_p_w.wait_for_reader_idle();
            let mut out = Vec::new();
            let n = stream.read_to_end(&mut out).await?;
            assert_eq!(n, CHANNEL_CAPACITY);
            assert_eq!(out, vec![b'z'; CHANNEL_CAPACITY]);
            Ok(())
        })
    }

    #[test]
    fn duplicate_server_ready_revokes_open_stream_and_blocks_new_connections() -> io::Result<()> {
        run_async(async {
            let (backend, _reader, mut writer) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(2))
                .await
                .map_err(|_| io::Error::other("connect failed"))?;
            let receiver_done = Arc::clone(&lock_unpoisoned(&backend.closer.threads).rx_done);
            write_frame(&mut writer, 0, KIND_SERVER_READY, &[])?;
            assert!(receiver_done.wait_exited(Duration::from_secs(2)));
            assert_eq!(
                stream.read(&mut [0]).await.err().map(|e| e.kind()),
                Some(io::ErrorKind::BrokenPipe)
            );
            drop(stream);
            let deadline = Instant::now() + Duration::from_secs(2);
            assert_eq!(
                backend.wait_server_ready(deadline).await,
                Err(BackendError::Io)
            );
            assert!(matches!(
                backend.connect(deadline).await,
                Err(BackendError::Io)
            ));
            Ok(())
        })
    }

    #[test]
    fn late_server_ready_cannot_restore_failed_writer() -> io::Result<()> {
        run_async(async {
            let (mut writer, reader) = memory_channel();
            // A fixed, empty output slice fails the writer's first handshake write.
            let backend = PipeBackend::from_io(reader, io::Cursor::new([0_u8; 0]), VALID_KEY)
                .map_err(|_| io::Error::other("from_io failed"))?;
            let receiver_done = Arc::clone(&lock_unpoisoned(&backend.closer.threads).rx_done);
            assert_eq!(
                backend
                    .wait_server_ready(Instant::now() + Duration::from_secs(2))
                    .await,
                Err(BackendError::Io)
            );
            writer.write_all(HANDSHAKE_RESPONSE_MAGIC)?;
            write_frame(&mut writer, 0, KIND_SERVER_READY, &[])?;
            assert!(receiver_done.wait_exited(Duration::from_secs(2)));
            assert_eq!(
                backend
                    .wait_server_ready(Instant::now() + Duration::from_secs(2))
                    .await,
                Err(BackendError::Io)
            );
            Ok(())
        })
    }

    #[test]
    fn clean_eof_before_ready_marks_backend_failed_and_joins_teardown() -> io::Result<()> {
        run_async(async {
            let (p_to_c_w, mut p_to_c_r) = memory_channel();
            let (mut c_to_p_w, c_to_p_r) = memory_channel();
            let backend = PipeBackend::from_io(c_to_p_r, p_to_c_w, VALID_KEY)
                .map_err(|_| io::Error::other("PipeBackend::from_io failed"))?;
            complete_handshake(&mut p_to_c_r, &mut c_to_p_w)?;
            // Close writer BEFORE sending KIND_SERVER_READY.
            drop(c_to_p_w);
            let ready_res = backend
                .wait_server_ready(Instant::now() + Duration::from_secs(2))
                .await;
            assert!(ready_res.is_err());
            drop(backend);
            Ok(())
        })
    }

    #[test]
    fn clean_eof_after_ready_revokes_pipe_readiness() -> io::Result<()> {
        run_async(async {
            let (backend, _reader, writer) = ready_memory_backend().await?;
            let receiver_done = Arc::clone(&lock_unpoisoned(&backend.closer.threads).rx_done);
            drop(writer);
            assert!(receiver_done.wait_exited(Duration::from_secs(2)));
            assert_eq!(
                backend
                    .wait_server_ready(Instant::now() + Duration::from_secs(1))
                    .await,
                Err(BackendError::Io),
            );
            Ok(())
        })
    }

    #[test]
    fn thread_completion_wait_exited_times_out_cleanly_and_wakes_on_exit_guard_drop() {
        let completion = ThreadCompletion::new();
        assert!(!completion.wait_exited(Duration::from_millis(1)));
        let wake_completion = Arc::clone(&completion);
        let started = Arc::new(std::sync::Barrier::new(2));
        let worker_started = Arc::clone(&started);
        let handle = std::thread::spawn(move || {
            let _guard = ExitGuard(wake_completion);
            worker_started.wait();
            std::thread::sleep(Duration::from_millis(1));
        });
        started.wait();
        assert!(completion.wait_exited(Duration::from_secs(2)));
        let _ = handle.join();
    }

    #[test]
    fn shutdown_followed_by_early_drop_still_emits_reset() -> io::Result<()> {
        run_async(async {
            let (backend, mut p_to_c_r, c_to_p_w) = ready_memory_backend().await?;
            let mut stream = backend
                .connect(Instant::now() + Duration::from_secs(1))
                .await
                .map_err(|_| io::Error::other("connect failed"))?;
            stream.write_all(b"GET / HTTP/1.1\r\n\r\n").await?;
            stream.shutdown().await?;
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_OPEN, Vec::new()));
            assert_eq!(
                read_frame(&mut p_to_c_r)?,
                (1, KIND_DATA, b"GET / HTTP/1.1\r\n\r\n".to_vec())
            );
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_EOF, Vec::new()));
            drop(stream);
            assert_eq!(read_frame(&mut p_to_c_r)?, (1, KIND_RESET, Vec::new()));
            drop(c_to_p_w);
            drop(backend);
            Ok(())
        })
    }

    #[test]
    fn worker_panic_marks_transport_failed_and_unblocks_wait_server_ready() -> io::Result<()> {
        struct PanickingReader;
        impl Read for PanickingReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                std::panic::resume_unwind(Box::new("simulated reader panic"));
            }
        }
        struct PanickingWriter;
        impl Write for PanickingWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                std::panic::resume_unwind(Box::new("simulated writer panic"));
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        run_async(async {
            let (p_to_c_w, _p_to_c_r) = memory_channel();
            let backend_rx_panic = PipeBackend::from_io(PanickingReader, p_to_c_w, VALID_KEY)
                .map_err(|_| io::Error::other("from_io rx panic failed"))?;
            let err = backend_rx_panic
                .wait_server_ready(Instant::now() + Duration::from_secs(2))
                .await
                .err()
                .ok_or_else(|| io::Error::other("expected wait_server_ready failure"))?;
            assert!(matches!(err, BackendError::Io));
            drop(backend_rx_panic);

            let (_c_to_p_w, c_to_p_r) = memory_channel();
            let backend_tx_panic = PipeBackend::from_io(c_to_p_r, PanickingWriter, VALID_KEY)
                .map_err(|_| io::Error::other("from_io tx panic failed"))?;
            let err = backend_tx_panic
                .wait_server_ready(Instant::now() + Duration::from_secs(2))
                .await
                .err()
                .ok_or_else(|| io::Error::other("expected wait_server_ready failure"))?;
            assert!(matches!(err, BackendError::Io));
            drop(backend_tx_panic);
            Ok(())
        })
    }

    #[test]
    fn tx_closer_waits_and_joins_rx_thread_even_when_rx_not_yet_closed() -> io::Result<()> {
        struct DelayCloseWriter(Option<std::sync::mpsc::Sender<()>>);
        impl Write for DelayCloseWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Drop for DelayCloseWriter {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        struct DelayedEofReader {
            tx_dropped: std::sync::mpsc::Receiver<()>,
            rx_exited: Arc<AtomicBool>,
        }
        impl Read for DelayedEofReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                // Wait for TxCloser::drop to close the writer before reporting EOF.
                let _ = self.tx_dropped.recv_timeout(Duration::from_secs(2));
                std::thread::sleep(Duration::from_millis(20));
                self.rx_exited.store(true, Ordering::Release);
                Ok(0)
            }
        }

        let (tx_dropped_tx, tx_dropped_rx) = std::sync::mpsc::channel();
        let rx_exited = Arc::new(AtomicBool::new(false));
        let reader = DelayedEofReader {
            tx_dropped: tx_dropped_rx,
            rx_exited: Arc::clone(&rx_exited),
        };
        let writer = DelayCloseWriter(Some(tx_dropped_tx));
        let backend = PipeBackend::from_io(reader, writer, VALID_KEY)
            .map_err(|_| io::Error::other("from_io failed"))?;
        assert!(!rx_exited.load(Ordering::Acquire));
        drop(backend);
        assert!(
            rx_exited.load(Ordering::Acquire),
            "TxCloser::drop must wait for rx_done and join a receiver that has not seen EOF"
        );
        Ok(())
    }

    fn write_pipe_http_response(
        writer: &mut (impl Write + ?Sized),
        stream_id: u32,
        content_type: &str,
        body: &[u8],
    ) -> io::Result<()> {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let mut wire_body = head.into_bytes();
        wire_body.extend_from_slice(body);
        for chunk in wire_body.chunks(MAX_FRAME_PAYLOAD) {
            write_frame(writer, stream_id, KIND_DATA, chunk)?;
        }
        write_frame(writer, stream_id, KIND_EOF, &[])
    }

    fn read_pipe_http_exchange(
        reader: &mut (impl Read + ?Sized),
        writer: &mut (impl Write + ?Sized),
        content_type: &str,
        response_body: &[u8],
        allow_reset_close: bool,
    ) -> io::Result<(String, Vec<u8>)> {
        let (stream_id, open_kind, open_payload) = read_frame(reader)?;
        assert_eq!(open_kind, KIND_OPEN);
        assert!(open_payload.is_empty());

        let mut raw = Vec::new();
        let (head_end, content_length) = loop {
            let (id, kind, chunk) = read_frame(reader)?;
            assert_eq!(id, stream_id);
            assert_eq!(kind, KIND_DATA);
            raw.extend_from_slice(&chunk);
            if let Some(pos) = raw.array_windows().position(|window| window == b"\r\n\r\n") {
                let end = pos + 4;
                let head_str = std::str::from_utf8(&raw[..end])
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-utf8 head"))?;
                let length = head_str
                    .split("\r\n")
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.trim()
                            .eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "missing content-length")
                    })?;
                if raw.len() >= end + length {
                    assert_eq!(raw.len(), end + length);
                    break (end, length);
                }
            }
        };

        let head = String::from_utf8(raw[..head_end].to_vec())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-utf8 head"))?;
        let body = raw[head_end..head_end + content_length].to_vec();
        write_pipe_http_response(writer, stream_id, content_type, response_body)?;

        let (close_id, close_kind, close_payload) = read_frame(reader)?;
        assert_eq!(close_id, stream_id);
        assert!(close_payload.is_empty());
        if allow_reset_close {
            assert!(matches!(close_kind, KIND_EOF | KIND_RESET));
        } else {
            assert_eq!(close_kind, KIND_EOF);
        }
        Ok((head, body))
    }

    #[test]
    fn canonical_pipe_round_trip_matches_across_compact_escaped_and_padded_prompts()
    -> io::Result<()> {
        const CLIENT_KEY: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const COUNT_REPLY: &[u8] = br#"{"input_tokens":100,"object":"response.input_tokens"}"#;
        const GEN_REPLY_JSON: &[u8] = br#"{"choices":[]}"#;
        const GEN_REPLY_SSE: &[u8] = b"data: [DONE]\n\n";

        let policy = crate::RequestPolicy::new(8080, CLIENT_KEY)
            .map_err(|err| io::Error::other(format!("RequestPolicy::new failed: {err:?}")))?;
        let prepare = |raw_body: &[u8]| -> io::Result<crate::PendingChat> {
            let head = crate::RequestHead::post("/v1/chat/completions")
                .with_header("host", "127.0.0.1:8080")
                .with_header("authorization", format!("Bearer {CLIENT_KEY}"))
                .with_header("content-type", "application/json")
                .with_header("content-length", raw_body.len().to_string());
            policy
                .check_head(&head)
                .and_then(|authorized| authorized.prepare(raw_body))
                .map_err(|err| io::Error::other(format!("request preparation failed: {err:?}")))
        };

        let compact = r#"{"messages":[{"role":"user","content":"A scene.\nKeep rain & snow ☃."}],"max_completion_tokens":128,"stream":false}"#
            .as_bytes()
            .to_vec();
        let escaped = br#"{"messages":[{"role":"user","content":"A scene.\u000aKeep \u0072ain \u0026 snow \u2603."}],"max_completion_tokens":128,"stream":false}"#.to_vec();
        let padded = format!(
            "{{{}{}",
            " ".repeat(128 * 1024),
            r#""messages":[{"role":"user","content":"A scene.\nKeep rain & snow ☃."}],"max_completion_tokens":128,"stream":false}"#
        )
        .into_bytes();
        let large_escaped_sse = format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_completion_tokens":128,"stream":true}}"#,
            r"\n".repeat(40 * 1024)
        )
        .into_bytes();

        let cases = [
            ("compact", compact, false),
            ("escaped", escaped, false),
            ("padded", padded, false),
            ("large-escaped-sse", large_escaped_sse, true),
        ];

        run_async(async {
            let (backend, mut p_to_c_r, mut c_to_p_w) = ready_memory_backend().await?;
            let case_streams: Vec<bool> =
                cases.iter().map(|(_, _, streaming)| *streaming).collect();
            let worker = std::thread::spawn(
                move || -> io::Result<Vec<(String, Vec<u8>, String, Vec<u8>)>> {
                    let mut observed = Vec::with_capacity(case_streams.len());
                    for streaming in case_streams {
                        let (count_head, count_body) = read_pipe_http_exchange(
                            &mut p_to_c_r,
                            &mut c_to_p_w,
                            "application/json",
                            COUNT_REPLY,
                            true,
                        )?;
                        let (gen_content_type, gen_reply) = if streaming {
                            ("text/event-stream", GEN_REPLY_SSE)
                        } else {
                            ("application/json", GEN_REPLY_JSON)
                        };
                        let (gen_head, gen_body) = read_pipe_http_exchange(
                            &mut p_to_c_r,
                            &mut c_to_p_w,
                            gen_content_type,
                            gen_reply,
                            false,
                        )?;
                        observed.push((count_head, count_body, gen_head, gen_body));
                    }
                    Ok(observed)
                },
            );

            let mut expected_bodies = Vec::with_capacity(cases.len());
            for (label, raw_body, streaming) in &cases {
                let pending = prepare(raw_body)?;
                let deadline = Instant::now() + Duration::from_secs(5);
                let count_stream = backend
                    .connect(deadline)
                    .await
                    .map_err(|err| io::Error::other(format!("{label} count connect: {err:?}")))?;
                let admitted = crate::backend::count_and_admit(
                    count_stream,
                    pending,
                    backend.policy(),
                    deadline,
                )
                .await
                .map_err(|err| io::Error::other(format!("{label} count: {err:?}")))?;
                let canonical = admitted.backend_body().to_vec();

                let gen_stream = backend
                    .connect(deadline)
                    .await
                    .map_err(|err| io::Error::other(format!("{label} gen connect: {err:?}")))?;
                let response =
                    crate::backend::request_chat(gen_stream, &admitted, backend.policy(), deadline)
                        .await
                        .map_err(|err| io::Error::other(format!("{label} gen: {err:?}")))?;
                let mut reply = Vec::new();
                response.into_body().read_to_end(&mut reply).await?;
                if *streaming {
                    assert_eq!(reply, GEN_REPLY_SSE);
                } else {
                    assert_eq!(reply, GEN_REPLY_JSON);
                }
                expected_bodies.push(canonical);
            }

            let observed = worker
                .join()
                .map_err(|_| io::Error::other("pipe worker thread panicked"))??;
            assert_eq!(observed.len(), expected_bodies.len());

            for ((label, _, _), ((count_head, count_body, gen_head, gen_body), expected_body)) in
                cases
                    .iter()
                    .zip(observed.iter().zip(expected_bodies.iter()))
            {
                assert!(
                    count_head.starts_with("POST /v1/chat/completions/input_tokens HTTP/1.1\r\n"),
                    "{label} unexpected count head"
                );
                assert!(
                    gen_head.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
                    "{label} unexpected generation head"
                );
                for head in [count_head, gen_head] {
                    assert!(head.contains(&format!("Host: 127.0.0.1:{BROKER_PIPE_HOST_PORT}\r\n")));
                    assert!(head.contains(&format!("Authorization: Bearer {VALID_KEY}\r\n")));
                    assert!(!head.contains(CLIENT_KEY));
                }
                assert_eq!(count_body, expected_body, "{label} count body mismatch");
                assert_eq!(count_body, gen_body, "{label} count vs generation mismatch");
            }

            // Compact, escaped, and whitespace-padded forms share identical canonical wire bytes.
            assert_eq!(observed[0].1, observed[1].1);
            assert_eq!(observed[1].1, observed[2].1);
            assert!(observed[3].1.len() > MAX_WRITE_PAYLOAD);
            Ok(())
        })
    }
}
