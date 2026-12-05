//! Explicit development-only listener integration. Nothing starts automatically.
//!
//! This module is not a launcher or qualified daily inference boundary. Backend
//! process identity, bypass prevention, OS memory/filesystem/egress restrictions,
//! and real-model behavior must be qualified before exposing daily chat.

use crate::{
    RequestPolicy,
    backend::{BackendError, BackendPolicy},
    deadline::RequestDeadline,
    response::ResponseError,
    scheduler::{GateError, RequestGate, Reservation},
    supervisor::{BackendConnector, ServeError, serve_chat_with_budget},
    transport::LoopbackBackend,
};
use std::{
    future::poll_fn,
    io,
    net::{Ipv4Addr, SocketAddrV4},
    pin::{Pin, pin},
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll},
    time::Duration,
};
use subtle::ConstantTimeEq;
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpSocket, TcpStream},
    time::{Instant, timeout_at},
};

/// Maximum time an accepted socket may wait for the single active request slot.
pub const QUEUE_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum time allowed for backend settlement and `POST /reset` after client cancellation.
pub const RESET_TIMEOUT: Duration = Duration::from_secs(15);

mod burst;
pub(crate) use burst::BurstBudget;

/// Reserve numeric IPv4 loopback with exclusive Windows address ownership.
pub(crate) fn bound_loopback_socket(port: u16) -> io::Result<TcpSocket> {
    let socket = TcpSocket::new_v4()?;
    // Windows requires this option before bind. Disabling SO_REUSEADDR alone
    // does not request exclusive ownership of the transport address.
    #[cfg(windows)]
    bonsai_windows_process::require_exclusive_address(&socket)?;
    socket.bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port).into())?;
    Ok(socket)
}

/// Value-free service configuration, admission, transport or request error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceError {
    /// Ports or credentials are invalid, shared, or unsuitable for loopback use.
    Configuration,
    /// Binding or accepting the numeric loopback listener failed.
    Io,
    /// No reservation is available, the queue expired, or shutdown was requested.
    Gate(GateError),
    /// The admitted request failed; the connection may contain a partial response.
    Request(ServeError),
}

/// Active backend stream over loopback TCP or the offline anonymous pipe.
enum BackendStream {
    Loopback(TcpStream),
    #[cfg(windows)]
    Pipe(crate::pipe_transport::PipeStream),
}

impl AsyncRead for BackendStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Loopback(stream) => Pin::new(stream).poll_read(cx, buf),
            #[cfg(windows)]
            Self::Pipe(stream) => Pin::new(stream).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for BackendStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Loopback(stream) => Pin::new(stream).poll_write(cx, buf),
            #[cfg(windows)]
            Self::Pipe(stream) => Pin::new(stream).poll_write(cx, buf),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Loopback(stream) => Pin::new(stream).poll_write_vectored(cx, bufs),
            #[cfg(windows)]
            Self::Pipe(stream) => Pin::new(stream).poll_write_vectored(cx, bufs),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            Self::Loopback(stream) => stream.is_write_vectored(),
            #[cfg(windows)]
            Self::Pipe(stream) => stream.is_write_vectored(),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Loopback(stream) => Pin::new(stream).poll_flush(cx),
            #[cfg(windows)]
            Self::Pipe(stream) => Pin::new(stream).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Loopback(stream) => Pin::new(stream).poll_shutdown(cx),
            #[cfg(windows)]
            Self::Pipe(stream) => Pin::new(stream).poll_shutdown(cx),
        }
    }
}

enum BackendEndpoint {
    Loopback(LoopbackBackend),
    #[cfg(windows)]
    Pipe(crate::pipe_transport::PipeBackend),
}

impl BackendEndpoint {
    fn policy(&self) -> &BackendPolicy {
        match self {
            Self::Loopback(backend) => backend.policy(),
            #[cfg(windows)]
            Self::Pipe(backend) => backend.policy(),
        }
    }

    async fn connect(&self, deadline: Instant) -> Result<BackendStream, BackendError> {
        match self {
            Self::Loopback(backend) => backend.connect(deadline).await.map(BackendStream::Loopback),
            #[cfg(windows)]
            Self::Pipe(backend) => backend.connect(deadline).await.map(BackendStream::Pipe),
        }
    }

    #[cfg(windows)]
    const fn require_process(&mut self, process_id: u32) {
        if let Self::Loopback(backend) = self {
            backend.require_process(process_id);
        }
    }
}

/// Numeric-loopback or offline-pipe service listener, immutable backend and bounded admission gate.
///
/// Bind is explicit and requires a Tokio runtime with I/O and time enabled.
/// No task, process, key file, UI, retry or restart is created. The application
/// must poll accepted requests concurrently to use the bounded waiting capacity.
pub struct LocalChatService {
    listener: TcpListener,
    policy: RequestPolicy,
    backend: BackendEndpoint,
    gate: RequestGate,
    port: u16,
    capacity: usize,
    burst: BurstBudget,
    reset_on_cancel: bool,
    residual_projection_is_v2: bool,
    compacted_ffn_active: bool,
}

impl LocalChatService {
    /// Bind only `127.0.0.1`, using distinct frontend/backend ports and keys.
    ///
    /// Port zero requests an OS-assigned frontend port; other frontend ports
    /// and the backend port must be unprivileged. Keys are never generated or
    /// logged here. The caller supplies an already running development backend.
    ///
    /// # Errors
    /// Returns a value-free [`ServiceError`] for invalid policy or bind failure.
    #[expect(
        clippy::unused_async,
        clippy::unused_async_trait_impl,
        reason = "Preserve the existing asynchronous service-binding API."
    )]
    pub async fn bind(
        port: u16,
        frontend_key: &str,
        backend_port: u16,
        backend_key: &str,
        max_waiting: usize,
    ) -> Result<Self, ServiceError> {
        Self::bind_with_socket(
            port,
            None,
            frontend_key,
            backend_port,
            backend_key,
            max_waiting,
        )
    }

    pub(crate) fn bind_with_socket(
        port: u16,
        reserved_socket: Option<TcpSocket>,
        frontend_key: &str,
        backend_port: u16,
        backend_key: &str,
        max_waiting: usize,
    ) -> Result<Self, ServiceError> {
        let backend = LoopbackBackend::new(backend_port, backend_key)
            .map_err(|_| ServiceError::Configuration)?;
        Self::bind_endpoint(
            port,
            reserved_socket,
            frontend_key,
            Some(backend_port),
            backend_key,
            BackendEndpoint::Loopback(backend),
            max_waiting,
        )
    }

    /// Bind only `127.0.0.1` for the frontend while reaching an offline worker over pipes.
    ///
    /// Port zero requests an OS-assigned frontend port; other frontend ports
    /// must be unprivileged. Keys are never generated or logged here. The
    /// caller supplies an already authenticated offline `PipeBackend`.
    ///
    /// # Errors
    /// Returns a value-free [`ServiceError`] for invalid policy or bind failure.
    #[cfg(windows)]
    #[expect(
        clippy::unused_async,
        reason = "Preserve the existing asynchronous service-binding API."
    )]
    pub async fn bind_pipe(
        port: u16,
        frontend_key: &str,
        backend_key: &str,
        backend: crate::pipe_transport::PipeBackend,
        max_waiting: usize,
    ) -> Result<Self, ServiceError> {
        Self::bind_pipe_with_socket(port, None, frontend_key, backend_key, backend, max_waiting)
    }

    #[cfg(windows)]
    pub(crate) fn bind_pipe_with_socket(
        port: u16,
        reserved_socket: Option<TcpSocket>,
        frontend_key: &str,
        backend_key: &str,
        backend: crate::pipe_transport::PipeBackend,
        max_waiting: usize,
    ) -> Result<Self, ServiceError> {
        LoopbackBackend::new(crate::pipe_transport::BROKER_PIPE_HOST_PORT, backend_key)
            .map_err(|_| ServiceError::Configuration)?;
        Self::bind_endpoint(
            port,
            reserved_socket,
            frontend_key,
            None,
            backend_key,
            BackendEndpoint::Pipe(backend),
            max_waiting,
        )
    }

    fn bind_endpoint(
        port: u16,
        reserved_socket: Option<TcpSocket>,
        frontend_key: &str,
        forbidden_port: Option<u16>,
        backend_key: &str,
        backend: BackendEndpoint,
        max_waiting: usize,
    ) -> Result<Self, ServiceError> {
        if (port != 0 && port < 1024)
            || forbidden_port == Some(port)
            || bool::from(frontend_key.as_bytes().ct_eq(backend_key.as_bytes()))
        {
            return Err(ServiceError::Configuration);
        }
        // Validate every non-I/O input before binding a socket.
        if !crate::configuration::is_valid_bearer_key(frontend_key.as_bytes()) {
            return Err(ServiceError::Configuration);
        }
        let gate = RequestGate::new(max_waiting).map_err(ServiceError::Gate)?;
        let socket = match reserved_socket {
            Some(socket) => socket,
            None => bound_loopback_socket(port).map_err(|_| ServiceError::Io)?,
        };
        let listener = socket.listen(1024).map_err(|_| ServiceError::Io)?;
        let port = listener.local_addr().map_err(|_| ServiceError::Io)?.port();
        if port < 1024 || forbidden_port == Some(port) {
            return Err(ServiceError::Configuration);
        }
        Ok(Self {
            listener,
            policy: RequestPolicy::new(port, frontend_key)
                .map_err(|_| ServiceError::Configuration)?,
            backend,
            gate,
            port,
            capacity: max_waiting + 1,
            burst: BurstBudget::new(Instant::now()),
            reset_on_cancel: false,
            residual_projection_is_v2: false,
            compacted_ffn_active: false,
        })
    }

    /// Numeric frontend port, including an OS-assigned port after binding zero.
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// Actual prompt, completion and template budget of this service's model.
    pub const fn context_tokens(&self) -> usize {
        self.policy.context_tokens
    }

    /// Whether this service admits bounded multimodal image parts alongside text.
    #[must_use]
    pub const fn vision_enabled(&self) -> bool {
        self.policy.vision
    }

    /// Whether the stackable DaisyRose multi-rank `LoRA` adapter is loaded on this service.
    #[must_use]
    pub const fn daisyrose_enabled(&self) -> bool {
        self.policy.daisyrose_lora
    }

    /// Default DaisyRose `LoRA` scale expressed in tenths (`0..=20`), or `0` when unavailable.
    #[must_use]
    pub const fn daisyrose_default_scale_tenths(&self) -> u8 {
        if self.policy.daisyrose_lora {
            self.policy.daisyrose_default_scale_tenths
        } else {
            0
        }
    }

    /// Whether the Orca residual output-projection direction is loaded on this service.
    #[must_use]
    pub const fn residual_projection_enabled(&self) -> bool {
        self.policy.residual_projection.is_some()
    }

    /// Whether non-zero Orca residual projection defaults to active on omitted request config.
    #[must_use]
    pub const fn residual_projection_default_enabled(&self) -> bool {
        match self.policy.residual_projection {
            Some(policy) => policy.default_enabled,
            None => false,
        }
    }

    /// Default Orca residual projection scale in tenths (`0..=20`), or `0` when unavailable.
    #[must_use]
    pub const fn residual_projection_default_scale_tenths(&self) -> u8 {
        match self.policy.residual_projection {
            Some(policy) => policy.default_scale_tenths,
            None => 0,
        }
    }

    /// Whether Orca residual projection defaults to exact L2 norm preservation.
    #[must_use]
    pub const fn residual_projection_default_norm_preserving(&self) -> bool {
        match self.policy.residual_projection {
            Some(policy) => policy.default_norm_preserving,
            None => false,
        }
    }

    /// Whether the loaded residual steering artifact is an `SB2STR02` v2 bundle.
    #[must_use]
    pub const fn residual_projection_is_v2(&self) -> bool {
        self.residual_projection_is_v2
    }

    /// Whether the active runtime supports v2 residual steering `threshold` (`>= v0.1.49`).
    #[must_use]
    pub const fn residual_projection_threshold_supported(&self) -> bool {
        match self.policy.residual_projection {
            Some(policy) => policy.threshold_supported,
            None => false,
        }
    }

    /// Whether compacted FFN pruning is active on the running worker.
    #[must_use]
    pub const fn compacted_ffn_active(&self) -> bool {
        self.compacted_ffn_active
    }

    /// Number of active extra stacked LoRA slots (`0..=3`, IDs `1..=count`).
    #[must_use]
    pub const fn extra_lora_slots(&self) -> u8 {
        self.policy.extra_lora_slots
    }

    /// Enable bounded multimodal image parts on this service's frontend policy.
    pub const fn enable_vision(&mut self) {
        self.policy.vision = true;
    }

    /// Whether per-request cognitive, sampling, DRY, budget, and logprob controls are enabled.
    #[must_use]
    pub const fn cognitive_controls_enabled(&self) -> bool {
        matches!(
            self.policy.cognitive_controls,
            crate::CognitiveControls::Full
        )
    }

    /// Enable per-request cognitive, sampling, DRY, budget, and logprob controls.
    pub const fn enable_cognitive_controls(&mut self) {
        self.set_cognitive_controls(crate::CognitiveControls::Full);
    }

    pub(crate) const fn set_cognitive_controls(&mut self, controls: crate::CognitiveControls) {
        self.policy.cognitive_controls = controls;
    }

    /// Called by the owned launcher after verifying the suffix-capable child and its reserves.
    #[cfg(windows)]
    pub(crate) const fn enable_suffix_speculation_requests(&mut self) {
        self.policy.suffix_speculation = true;
    }

    /// The owned launcher binds admission to the same context used by the child.
    #[cfg(windows)]
    pub(crate) fn select_context_tokens(
        &mut self,
        context_tokens: usize,
    ) -> Result<(), ServiceError> {
        if !(1..=bonsai_cpu_policy::context::MODEL_CONTEXT_TOKENS).contains(&context_tokens) {
            return Err(ServiceError::Configuration);
        }
        self.policy.context_tokens = context_tokens;
        Ok(())
    }

    /// Immutable total reservation bound, including the one active request.
    ///
    /// Pending accepts and accepted handles share this bound. This is not a
    /// count of currently available slots and does not change after shutdown.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(windows)]
    pub(crate) const fn require_backend_process(&mut self, process_id: u32) {
        self.backend.require_process(process_id);
    }

    /// Only the owned launcher can enable the already verified stackable DaisyRose adapter.
    ///
    /// # Errors
    /// Rejects default scales outside `0..=20` tenths (`0.0..=2.0`).
    #[cfg(windows)]
    pub(crate) fn enable_daisyrose_lora(
        &mut self,
        default_scale_tenths: u8,
    ) -> Result<(), ServiceError> {
        if default_scale_tenths > 20 {
            return Err(ServiceError::Configuration);
        }
        self.policy.daisyrose_lora = true;
        self.policy.daisyrose_default_scale_tenths = default_scale_tenths;
        Ok(())
    }

    #[cfg(windows)]
    pub(crate) fn enable_extra_loras(&mut self, slot_count: u8) -> Result<(), ServiceError> {
        if usize::from(slot_count) > bonsai_cpu_policy::chat_startup::MAX_EXTRA_LORAS {
            return Err(ServiceError::Configuration);
        }
        self.policy.extra_lora_slots = slot_count;
        Ok(())
    }

    #[cfg(windows)]
    pub(crate) const fn enable_compacted_ffn(&mut self) {
        self.compacted_ffn_active = true;
    }

    #[cfg(all(windows, test))]
    pub(crate) const fn residual_projection_threshold_supported_for(
        runtime_v2_supported: bool,
        is_v2: bool,
        is_vulkan: bool,
    ) -> bool {
        Self::residual_projection_threshold_supported_with_vulkan(
            runtime_v2_supported,
            is_v2,
            is_vulkan,
            false,
        )
    }

    #[cfg(windows)]
    pub(crate) const fn residual_projection_threshold_supported_with_vulkan(
        runtime_v2_supported: bool,
        is_v2: bool,
        is_vulkan: bool,
        vulkan_threshold_supported: bool,
    ) -> bool {
        runtime_v2_supported && !is_v2 && (!is_vulkan || vulkan_threshold_supported)
    }

    /// Only the owned launcher can enable the already verified Orca residual projection direction.
    ///
    /// # Errors
    /// Rejects default scales outside `0..=20` tenths (`0.0..=2.0`).
    #[cfg(windows)]
    pub(crate) fn enable_residual_projection(
        &mut self,
        default_enabled: bool,
        default_scale_tenths: u8,
        default_norm_preserving: bool,
        is_v2: bool,
        is_vulkan: bool,
    ) -> Result<(), ServiceError> {
        if default_scale_tenths > 20 {
            return Err(ServiceError::Configuration);
        }
        self.residual_projection_is_v2 = is_v2;
        self.policy.residual_projection = Some(crate::ResidualProjectionPolicy {
            default_enabled,
            default_scale_tenths,
            default_norm_preserving,
            threshold_supported: Self::residual_projection_threshold_supported_with_vulkan(
                crate::inference::supports_residual_steering_v2(),
                is_v2,
                is_vulkan,
                crate::inference::supports_v0_1_50_features(),
            ),
            is_v2,
        });
        Ok(())
    }

    /// Enable in-place `POST /reset` recovery when delivery to a client fails during generation.
    ///
    /// By default (`false`), any interrupted generation attempt permanently closes
    /// admission. Callers may enable this only when the owned backend implements
    /// bounded cancellation settlement and authenticated `POST /reset`.
    pub const fn enable_reset_on_cancel(&mut self) {
        self.reset_on_cancel = true;
    }

    async fn reset_backend(&self) -> Result<(), BackendError> {
        let deadline = Instant::now() + RESET_TIMEOUT;
        race_gate_close(
            &self.gate,
            async {
                let stream = self.backend.connect(deadline).await?;
                crate::backend::reset_backend(stream, self.backend.policy(), deadline.into()).await
            },
            || BackendError::Io,
        )
        .await
    }

    /// Stop admission and wake queued, accepting and active operations.
    ///
    /// Polling operations observe closure and drop their owned streams. No
    /// backend-process cancellation acknowledgement or termination is implied.
    /// The listener remains bound until this service is dropped.
    pub fn close(&self) {
        self.gate.close();
    }

    /// Reserve capacity before accepting a socket or allocating request buffers.
    ///
    /// At most one active plus the configured waiting count may be reserved,
    /// including pending accept calls and returned but unpolled requests. Kernel
    /// TCP backlog is separate. A full gate returns immediately; the caller must
    /// avoid a busy retry loop. Dropping this future releases its reservation.
    ///
    /// # Errors
    /// Returns [`ServiceError`] for capacity, shutdown or fatal socket failure.
    pub async fn accept(&self) -> Result<AcceptedChat<'_>, ServiceError> {
        let reservation = self.gate.reserve().map_err(ServiceError::Gate)?;
        loop {
            let accept_result = race_gate_close(
                &self.gate,
                async {
                    match self.listener.accept().await {
                        Ok(pair) => Ok(Ok(pair)),
                        Err(err) if is_transient_accept_error(&err) => Ok(Err(err)),
                        Err(_) => Err(ServiceError::Io),
                    }
                },
                || ServiceError::Gate(GateError::Closed),
            )
            .await?;
            let (stream, peer) = match accept_result {
                Ok(pair) => pair,
                Err(err) => {
                    if matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) {
                        tokio::task::yield_now().await;
                    }
                    continue;
                }
            };
            if !peer.ip().is_loopback() || !peer.is_ipv4() {
                drop(stream);
                continue;
            }
            if stream.set_nodelay(true).is_err() {
                drop(stream);
                continue;
            }
            let accepted = Instant::now();
            return Ok(AcceptedChat {
                stream,
                reservation,
                service: self,
                accepted,
            });
        }
    }
}

fn is_transient_accept_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::Interrupted
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::WouldBlock
            | io::ErrorKind::TimedOut
    )
}

/// One reserved, owned socket. Drop closes it and releases capacity.
/// No Debug implementation: peer streams and policy are intentionally private.
pub struct AcceptedChat<'a> {
    stream: TcpStream,
    reservation: Reservation<'a>,
    service: &'a LocalChatService,
    accepted: Instant,
}

impl AcceptedChat<'_> {
    /// Wait fairly for the single active slot, then serve one owned request.
    ///
    /// Queue expiry and shutdown drop this socket without reading a body.
    /// Active generation has no total elapsed-time cap; errors never append a second
    /// HTTP response. Client half-close is treated as abandonment by the
    /// supervisor, and disconnecting closes the backend transport. Once a
    /// generation connection is attempted, any failure or caller cancellation
    /// closes the entire admission gate unless [`LocalChatService::enable_reset_on_cancel`]
    /// is enabled and an authenticated backend `POST /reset` succeeds after a
    /// disconnect or failed client write while still holding the active slot. Recreating
    /// a closed service requires a stopped or freshly owned backend first.
    ///
    /// # Errors
    /// Returns [`ServiceError`] for queue/deadline/shutdown or request failure.
    pub async fn serve(self) -> Result<(), ServiceError> {
        let Self {
            stream,
            reservation,
            service,
            accepted,
        } = self;
        let queue_deadline = accepted + QUEUE_TIMEOUT;
        if Instant::now() >= queue_deadline {
            return Err(ServiceError::Gate(GateError::Deadline));
        }
        let active = {
            let mut shutdown = pin!(service.gate.closed());
            let mut entering = pin!(reservation.enter(queue_deadline));
            let mut peek_enabled = true;
            let mut peek_buf = [0_u8; 1];
            timeout_at(
                queue_deadline,
                poll_fn(|cx| {
                    if shutdown.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Err(ServiceError::Gate(GateError::Closed)));
                    }
                    if peek_enabled {
                        let mut read_buf = ReadBuf::new(&mut peek_buf);
                        match stream.poll_peek(cx, &mut read_buf) {
                            Poll::Ready(Ok(0) | Err(_)) => {
                                return Poll::Ready(Err(ServiceError::Request(
                                    ServeError::ClientAbandoned,
                                )));
                            }
                            Poll::Ready(Ok(_)) => {
                                // Request bytes are already queued; stop peeking so we do not
                                // busy-poll while continuing to await gate admission or closure.
                                peek_enabled = false;
                            }
                            Poll::Pending => {}
                        }
                    }
                    entering
                        .as_mut()
                        .poll(cx)
                        .map(|result| result.map_err(ServiceError::Gate))
                }),
            )
            .await
            .map_err(|_| ServiceError::Gate(GateError::Deadline))??
        };
        if Instant::now() >= queue_deadline {
            return Err(ServiceError::Gate(GateError::Deadline));
        }
        active.check().map_err(ServiceError::Gate)?;
        let result = {
            let backend = GenerationAttempt {
                backend: &service.backend,
                gate: &service.gate,
                counted: AtomicBool::new(false),
                generation: AtomicBool::new(false),
                completed: AtomicBool::new(false),
            };
            let result = race_gate_close(
                &service.gate,
                async {
                    serve_chat_with_budget(
                        stream,
                        &service.policy,
                        &backend,
                        RequestDeadline::NONE,
                        &service.burst,
                    )
                    .await
                    .map_err(ServiceError::Request)
                },
                || ServiceError::Gate(GateError::Closed),
            )
            .await;
            let client_delivery_failed = matches!(
                result,
                Err(ServiceError::Request(
                    ServeError::ClientAbandoned
                        | ServeError::Response(
                            ResponseError::ClientIo | ResponseError::ClientWriteTimeout
                        )
                ))
            );
            if result.is_ok()
                || (service.reset_on_cancel
                    && client_delivery_failed
                    && !service.gate.is_closed()
                    && backend.generation.load(Ordering::Relaxed)
                    && service.reset_backend().await.is_ok()
                    && !service.gate.is_closed())
            {
                backend.completed.store(true, Ordering::Relaxed);
            }
            if service.gate.is_closed() {
                Err(ServiceError::Gate(GateError::Closed))
            } else {
                result
            }
        };
        // Retain both permits through stream closure and cancellation latching.
        // The admission deadline must not expire active generation.
        drop(active);
        result
    }
}

async fn race_gate_close<T, E>(
    gate: &RequestGate,
    op: impl Future<Output = Result<T, E>>,
    closed_err: impl FnOnce() -> E,
) -> Result<T, E> {
    let mut shutdown = pin!(gate.closed());
    let mut op = pin!(op);
    let mut closed_err = Some(closed_err);
    poll_fn(|cx| {
        if shutdown.as_mut().poll(cx).is_ready()
            && let Some(make_err) = closed_err.take()
        {
            return Poll::Ready(Err(make_err()));
        }
        op.as_mut().poll(cx)
    })
    .await
}

// The supervisor makes exactly one count connection, then one generation
// connection. Mark before the second attempt, including cancellation of connect.
// Drop runs even when the caller cancels AcceptedChat::serve externally.
struct GenerationAttempt<'a> {
    backend: &'a BackendEndpoint,
    gate: &'a RequestGate,
    counted: AtomicBool,
    generation: AtomicBool,
    completed: AtomicBool,
}

impl BackendConnector for GenerationAttempt<'_> {
    type Stream = BackendStream;

    fn policy(&self) -> &BackendPolicy {
        self.backend.policy()
    }

    async fn connect(&self, deadline: Instant) -> Result<BackendStream, BackendError> {
        if self.counted.swap(true, Ordering::Relaxed) {
            self.generation.store(true, Ordering::Relaxed);
        }
        self.backend.connect(deadline).await
    }
}

impl Drop for GenerationAttempt<'_> {
    fn drop(&mut self) {
        if self.generation.load(Ordering::Relaxed) && !self.completed.load(Ordering::Relaxed) {
            self.gate.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const FRONTEND_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const BACKEND_KEY: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    async fn read_http_head(stream: &mut TcpStream) -> io::Result<String> {
        let mut raw = Vec::new();
        let mut chunk = [0_u8; 512];
        let head_end = loop {
            if let Some(pos) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                break pos + 4;
            }
            let count = stream.read(&mut chunk).await?;
            if count == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "incomplete HTTP head",
                ));
            }
            raw.extend_from_slice(&chunk[..count]);
        };
        let head = String::from_utf8(raw[..head_end].to_vec()).map_err(io::Error::other)?;
        let content_length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        let already = raw.len() - head_end;
        if already < content_length {
            let mut body = vec![0_u8; content_length - already];
            stream.read_exact(&mut body).await?;
        }
        Ok(head)
    }

    fn client_request(port: u16) -> String {
        let body = r#"{"model":"bonsai","messages":[{"role":"user","content":"hi"}],"stream":true,"max_completion_tokens":32}"#;
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {FRONTEND_KEY}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    #[test]
    fn reset_on_cancel_recovers_in_place_and_default_still_closes_gate() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()?;
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), async {
            // 1. Default service closes gate when active generation is abandoned.
            let backend_listener = bound_loopback_socket(0)?.listen(16)?;
            let backend_port = backend_listener.local_addr()?.port();
            let service =
                LocalChatService::bind(0, FRONTEND_KEY, backend_port, BACKEND_KEY, 1)
                    .await
                    .map_err(|_| io::Error::other("bind"))?;
            let frontend_port = service.port();
            async fn send_json(conn: &mut TcpStream, body: &str) -> io::Result<()> {
                conn.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
            }

            async fn send_sse(
                conn: &mut TcpStream,
                chunk: &str,
                terminate: bool,
            ) -> io::Result<()> {
                let tail = if terminate { "0\r\n\r\n" } else { "" };
                conn.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{chunk}\r\n{tail}",
                        chunk.len()
                    )
                    .as_bytes(),
                )
                .await?;
                conn.flush().await
            }

            const COUNT_BODY: &str = r#"{"object":"response.input_tokens","input_tokens":8}"#;
            const HEL_SSE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n";

            let backend_task = tokio::spawn(async move {
                let (mut count_conn, _) = backend_listener.accept().await?;
                let _ = read_http_head(&mut count_conn).await?;
                send_json(&mut count_conn, COUNT_BODY).await?;
                drop(count_conn);

                let (mut gen_conn, _) = backend_listener.accept().await?;
                let _ = read_http_head(&mut gen_conn).await?;
                send_sse(&mut gen_conn, HEL_SSE, false).await?;
                let mut eof = [0_u8; 16];
                let _ = gen_conn.read(&mut eof).await?;
                Ok::<(), io::Error>(())
            });
            let client_task = tokio::spawn(async move {
                let mut client =
                    TcpStream::connect((Ipv4Addr::LOCALHOST, frontend_port)).await?;
                client
                    .write_all(client_request(frontend_port).as_bytes())
                    .await?;
                let mut buf = [0_u8; 256];
                let _ = client.read(&mut buf).await?;
                drop(client);
                Ok::<(), io::Error>(())
            });
            let accepted = service.accept().await.map_err(|_| io::Error::other("accept"))?;
            assert!(accepted.serve().await.is_err());
            client_task.await.map_err(io::Error::other)??;
            backend_task.await.map_err(io::Error::other)??;
            assert!(matches!(
                service.accept().await,
                Err(ServiceError::Gate(GateError::Closed))
            ));

            // 2. Opt-in reset_on_cancel resets the backend before admitting a queued turn.
            let backend_listener = bound_loopback_socket(0)?.listen(16)?;
            let backend_port = backend_listener.local_addr()?.port();
            let mut service =
                LocalChatService::bind(0, FRONTEND_KEY, backend_port, BACKEND_KEY, 1)
                    .await
                    .map_err(|_| io::Error::other("bind"))?;
            service.enable_reset_on_cancel();
            let frontend_port = service.port();
            let (first_streaming_tx, first_streaming_rx) = tokio::sync::oneshot::channel();
            let backend_task = tokio::spawn(async move {
                // First request count + abandoned generation.
                let (mut count_conn, _) = backend_listener.accept().await?;
                let head = read_http_head(&mut count_conn).await?;
                assert!(head.starts_with("POST /v1/chat/completions/input_tokens "));
                send_json(&mut count_conn, COUNT_BODY).await?;
                drop(count_conn);

                let (mut gen_conn, _) = backend_listener.accept().await?;
                let head = read_http_head(&mut gen_conn).await?;
                assert!(head.starts_with("POST /v1/chat/completions "));
                send_sse(&mut gen_conn, HEL_SSE, false).await?;
                let _ = first_streaming_tx.send(());
                let mut eof = [0_u8; 16];
                assert_eq!(gen_conn.read(&mut eof).await?, 0);
                drop(gen_conn);

                // Reset must arrive BEFORE the queued second request's count!
                let (mut reset_conn, _) = backend_listener.accept().await?;
                let reset_head = read_http_head(&mut reset_conn).await?;
                assert!(reset_head.starts_with("POST /reset HTTP/1.1\r\n"));
                assert!(!reset_head.to_ascii_lowercase().contains("content-type:"));
                send_json(&mut reset_conn, r#"{"status":"ok"}"#).await?;
                drop(reset_conn);

                // Queued second request count + complete generation.
                let (mut count2, _) = backend_listener.accept().await?;
                let head2 = read_http_head(&mut count2).await?;
                assert!(head2.starts_with("POST /v1/chat/completions/input_tokens "));
                send_json(&mut count2, COUNT_BODY).await?;
                drop(count2);

                let (mut gen2, _) = backend_listener.accept().await?;
                let head2 = read_http_head(&mut gen2).await?;
                assert!(head2.starts_with("POST /v1/chat/completions "));
                let done = "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                send_sse(&mut gen2, done, true).await?;
                drop(gen2);
                Ok::<(), io::Error>(())
            });

            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
            let clients = tokio::spawn(async move {
                let mut client1 =
                    TcpStream::connect((Ipv4Addr::LOCALHOST, frontend_port)).await?;
                client1
                    .write_all(client_request(frontend_port).as_bytes())
                    .await?;
                let _ = first_streaming_rx.await;
                let mut partial = [0_u8; 256];
                let _ = client1.read(&mut partial).await?;

                let mut client2 =
                    TcpStream::connect((Ipv4Addr::LOCALHOST, frontend_port)).await?;
                client2
                    .write_all(client_request(frontend_port).as_bytes())
                    .await?;
                // Abandon client1 while client2 is waiting in the broker queue.
                drop(client1);

                let mut full = Vec::new();
                client2.read_to_end(&mut full).await?;
                let text = String::from_utf8(full).map_err(io::Error::other)?;
                assert!(text.contains("HTTP/1.1 200 OK"));
                assert!(text.contains("[DONE]"));
                let _ = shutdown_tx.send(());
                Ok::<(), io::Error>(())
            });

            let report = crate::runtime::run(&service, async move {
                let _ = shutdown_rx.await;
                Ok(())
            })
            .await;
            clients.await.map_err(io::Error::other)??;
            backend_task.await.map_err(io::Error::other)??;
            assert_eq!(report.exit, crate::runtime::RunExit::Shutdown);
            assert_eq!(report.completed, 1);
            assert_eq!(report.failed, 1);
            Ok::<(), io::Error>(())
            })
            .await
            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "service test timed out"))?
        })
    }

    #[test]
    fn service_shares_bounded_image_digest_cache_across_turns() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let backend_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
            let backend_port = backend_listener.local_addr()?.port();
            let mut service = LocalChatService::bind(0, &"a".repeat(64), backend_port, &"b".repeat(64), 1)
                .await
                .map_err(|error| io::Error::other(format!("bind failed: {error:?}")))?;
            service.enable_vision();
            let body = br#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAAA"}}]}]}"#;
            let head = crate::RequestHead::post("/v1/chat/completions")
                .with_header("host", format!("127.0.0.1:{}", service.port()))
                .with_header("authorization", format!("Bearer {}", "a".repeat(64)))
                .with_header("content-type", "application/json")
                .with_header("content-length", body.len().to_string());
            service
                .policy
                .check_head(&head)
                .and_then(|authorized| authorized.prepare(body))
                .map_err(|error| io::Error::other(format!("turn 1 failed: {error:?}")))?;
            service
                .policy
                .check_head(&head)
                .and_then(|authorized| authorized.prepare(body))
                .map_err(|error| io::Error::other(format!("turn 2 failed: {error:?}")))?;
            #[cfg(windows)]
            assert_eq!(service.policy.validated_image_cache_len(), 1);
            Ok(())
        })
    }

    #[test]
    fn transient_accept_errors_are_classified_without_killing_service() {
        for kind in [
            io::ErrorKind::Interrupted,
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::WouldBlock,
            io::ErrorKind::TimedOut,
        ] {
            assert!(is_transient_accept_error(&io::Error::new(
                kind,
                "transient"
            )));
        }
        for kind in [
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::InvalidInput,
            io::ErrorKind::AddrInUse,
        ] {
            assert!(!is_transient_accept_error(&io::Error::new(kind, "fatal")));
        }
    }

    #[test]
    fn accept_survives_aborted_loopback_peer_and_serves_subsequent_client() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let dummy_backend = bound_loopback_socket(0)?.listen(4)?;
            let backend_port = dummy_backend.local_addr()?.port();
            let service = LocalChatService::bind(0, FRONTEND_KEY, backend_port, BACKEND_KEY, 1)
                .await
                .map_err(|_| io::Error::other("bind failed"))?;
            let port = service.port();

            // Connect and immediately drop/reset a peer, then connect a healthy loopback client.
            let aborted = std::net::TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
            drop(aborted);
            let mut healthy = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).await?;
            healthy.write_all(b"GET /health HTTP/1.1\r\n").await?;

            // Either both sockets accept or set_nodelay skips the dead one; the accept loop
            // must never die and must accept the healthy socket.
            let deadline = Instant::now() + Duration::from_secs(3);
            let mut got_health = false;
            while Instant::now() < deadline {
                let first = tokio::time::timeout(Duration::from_secs(2), service.accept())
                    .await
                    .map_err(|_| io::Error::other("accept timed out"))?
                    .map_err(|err| io::Error::other(format!("accept failed: {err:?}")))?;
                let mut stream = first.stream;
                let mut buf = [0_u8; 32];
                match tokio::time::timeout(Duration::from_millis(200), stream.read(&mut buf)).await
                {
                    Ok(Ok(n)) if buf[..n].starts_with(b"GET /health") => {
                        got_health = true;
                        break;
                    }
                    _ => continue,
                }
            }
            assert!(got_health);
            Ok::<(), io::Error>(())
        })
    }

    #[test]
    fn bind_with_socket_uses_reserved_loopback_port_exclusively() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let backend_listener = bound_loopback_socket(0)?.listen(4)?;
            let backend_port = backend_listener.local_addr()?.port();
            let reserved = bound_loopback_socket(0)?;
            let reserved_port = reserved.local_addr()?.port();
            assert!(
                std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, reserved_port)).is_err(),
                "reserved socket must hold port exclusively before listen"
            );

            let service = LocalChatService::bind_with_socket(
                reserved_port,
                Some(reserved),
                FRONTEND_KEY,
                backend_port,
                BACKEND_KEY,
                1,
            )
            .map_err(|error| io::Error::other(format!("bind_with_socket failed: {error:?}")))?;
            assert_eq!(service.port(), reserved_port);
            let client = TcpStream::connect((Ipv4Addr::LOCALHOST, reserved_port)).await?;
            drop(client);
            drop(service);
            Ok::<(), io::Error>(())
        })
    }

    #[cfg(windows)]
    #[test]
    fn bind_pipe_with_socket_uses_reserved_loopback_port() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let reserved = bound_loopback_socket(0)?;
            let reserved_port = reserved.local_addr()?.port();
            let pipe_backend =
                crate::pipe_transport::PipeBackend::from_io(io::empty(), io::sink(), BACKEND_KEY)
                    .map_err(|_| io::Error::other("PipeBackend::from_io failed"))?;
            let service = LocalChatService::bind_pipe_with_socket(
                reserved_port,
                Some(reserved),
                FRONTEND_KEY,
                BACKEND_KEY,
                pipe_backend,
                1,
            )
            .map_err(|error| {
                io::Error::other(format!("bind_pipe_with_socket failed: {error:?}"))
            })?;
            assert_eq!(service.port(), reserved_port);
            let client = TcpStream::connect((Ipv4Addr::LOCALHOST, reserved_port)).await?;
            drop(client);
            drop(service);
            Ok::<(), io::Error>(())
        })
    }

    #[cfg(windows)]
    #[test]
    fn residual_projection_threshold_supported_gates_v2_and_vulkan() -> io::Result<()> {
        // Pure gating truth table: only runtime>=v0.1.49 AND !is_v2 AND !is_vulkan admits global threshold.
        assert!(LocalChatService::residual_projection_threshold_supported_for(true, false, false));
        assert!(
            !LocalChatService::residual_projection_threshold_supported_for(false, false, false)
        );
        assert!(!LocalChatService::residual_projection_threshold_supported_for(true, true, false));
        assert!(!LocalChatService::residual_projection_threshold_supported_for(true, false, true));
        assert!(!LocalChatService::residual_projection_threshold_supported_for(true, true, true));

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let backend_listener = bound_loopback_socket(0)?.listen(4)?;
            let backend_port = backend_listener.local_addr()?.port();
            let mut service = LocalChatService::bind(0, FRONTEND_KEY, backend_port, BACKEND_KEY, 1)
                .await
                .map_err(|error| io::Error::other(format!("bind failed: {error:?}")))?;
            assert!(!service.residual_projection_is_v2());
            assert!(!service.residual_projection_threshold_supported());

            service
                .enable_residual_projection(false, 10, true, true, false)
                .map_err(|error| io::Error::other(format!("enable failed: {error:?}")))?;
            assert!(service.residual_projection_enabled());
            assert!(service.residual_projection_is_v2());
            assert!(!service.residual_projection_threshold_supported());

            service
                .enable_residual_projection(true, 10, false, false, true)
                .map_err(|error| io::Error::other(format!("enable failed: {error:?}")))?;
            assert!(!service.residual_projection_is_v2());
            assert_eq!(
                service.residual_projection_threshold_supported(),
                crate::inference::supports_v0_1_50_features()
            );
            Ok::<(), io::Error>(())
        })
    }
}
