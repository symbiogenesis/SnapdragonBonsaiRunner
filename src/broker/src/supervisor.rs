//! One-request orchestration over owned client and private backend streams.
//!
//! No listener, process, task, retry or connection reuse is created here. The
//! caller must bound concurrency and enforce immutable backend ownership and
//! bypass prevention before this adapter is suitable for daily use.

use crate::{
    PendingChat, Rejection, RequestPolicy,
    backend::{BackendError, BackendPolicy, count_and_admit, request_chat_owned},
    deadline::RequestDeadline,
    reception::{
        BudgetedChat, INTAKE_TIMEOUT, ReceiveError, ReceivedChat, discard_rate_body,
        receive_chat_with_budget,
    },
    response::{
        ErrorReply, ResponseError, send_buffered_chat_response_mode, send_error_reply,
        send_rate_rejection,
    },
    service::BurstBudget,
    trace::{TraceId, TraceScope},
    transport::CONNECT_TIMEOUT,
};
use std::{future::poll_fn, pin::pin, task::Poll};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, split},
    net::TcpStream,
    time::Instant,
};

/// A connector preserving one fixed private backend endpoint and HTTP policy.
///
/// Both calls for one request must use the same endpoint and separate protected
/// credential. The launcher must additionally establish model/runtime/template
/// identity and prevent backend replacement and bypass; fixed TCP metadata and
/// this trait cannot establish those properties or process isolation.
pub trait BackendConnector {
    /// Owned connection whose Drop closes the backend stream.
    type Stream: AsyncRead + AsyncWrite + Unpin;

    /// Fixed private backend HTTP metadata, shared by counting and generation.
    fn policy(&self) -> &BackendPolicy;

    /// Connect once before the supplied absolute deadline, without retries.
    ///
    /// Dropping the returned future must close any partially established stream
    /// and cancel pending connection work. No detached task may outlive it.
    fn connect(
        &self,
        deadline: Instant,
    ) -> impl Future<Output = Result<Self::Stream, BackendError>>;
}

/// Value-free lifecycle errors; no prompts, credentials or I/O messages escape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeError {
    /// The explicitly supplied absolute deadline has expired.
    Deadline,
    /// The complete client request could not be received and authorized.
    Receive(ReceiveError),
    /// The private connection, count, admission or generation exchange failed.
    Backend(BackendError),
    /// The bounded response could not be forwarded completely.
    Response(ResponseError),
    /// A post-request read returned EOF, an error or any surplus input byte.
    ClientAbandoned,
}

/// Receive, count, admit and serve exactly one client request.
///
/// Requires a Tokio time driver. The caller supplies owned streams whose Drop
/// closes their connections. An optional caller deadline bounds the complete
/// request. Pass [`RequestDeadline::NONE`] for ordinary chat without a total
/// elapsed-time cap; intake, connection and write operations remain bounded.
///
/// After the complete body arrives, an actual read races the entire backend
/// pipeline. EOF, read failure and any surplus byte cancel the pipeline and drop
/// both endpoints. A client TCP write-half-close is deliberately treated as
/// abandonment: clients must keep their sending side open until the response
/// finishes. Pipelining and additional requests on this connection are rejected.
///
/// Counting and generation use the same canonical allocation and connector.
/// Generation is never connected until exact-count admission succeeds. Failure
/// or cancellation drops all owned streams immediately, including cancellation
/// while connecting or waiting for backend data. Backend generation/slot release
/// after connection closure must be qualified separately. No response is retried; writes
/// may already be partial. Exact context-limit admission rejection sends a fixed
/// 413 JSON error before generation. Fully received authenticated request rejections
/// and backend failures before response forwarding receive fixed JSON error codes.
/// No error response is appended after response forwarding begins.
///
/// # Errors
/// Returns [`ServeError`] for request rejection, backend/response failure,
/// deadline expiry or client abandonment.
pub async fn serve_chat<C>(
    client: C,
    policy: &RequestPolicy,
    backend: &(impl BackendConnector + ?Sized),
    deadline: impl Into<RequestDeadline>,
) -> Result<(), ServeError>
where
    C: AsyncRead + AsyncWrite + Unpin,
{
    let deadline = deadline.into();
    serve_chat_inner(
        client,
        policy,
        deadline,
        None,
        |client, pending, trace| async move {
            let (input, output) = split(client);
            serve_admitted(input, output, pending, backend, deadline, trace).await
        },
    )
    .await
}

pub(crate) async fn serve_chat_with_budget(
    client: TcpStream,
    policy: &RequestPolicy,
    backend: &(impl BackendConnector + ?Sized),
    deadline: RequestDeadline,
    budget: &BurstBudget,
) -> Result<(), ServeError> {
    serve_chat_inner(
        client,
        policy,
        deadline,
        Some(budget),
        |mut client, pending, trace| async move {
            // Borrow the socket halves so polling abandonment and writing the
            // response do not acquire the mutex of Tokio's generic split adapter.
            let (input, output) = client.split();
            serve_admitted(input, output, pending, backend, deadline, trace).await
        },
    )
    .await
}

async fn serve_chat_inner<C, F>(
    client: C,
    policy: &RequestPolicy,
    deadline: RequestDeadline,
    budget: Option<&BurstBudget>,
    serve: impl FnOnce(C, PendingChat, TraceId) -> F,
) -> Result<(), ServeError>
where
    C: AsyncRead + AsyncWrite + Unpin,
    F: Future<Output = Result<(), ServeError>>,
{
    let mut trace = TraceScope::new("request");
    let result = serve_chat_traced(client, policy, deadline, budget, trace.id(), serve).await;
    trace.finish(result.is_ok());
    result
}

async fn serve_chat_traced<C, F>(
    client: C,
    policy: &RequestPolicy,
    deadline: RequestDeadline,
    budget: Option<&BurstBudget>,
    trace: TraceId,
    serve: impl FnOnce(C, PendingChat, TraceId) -> F,
) -> Result<(), ServeError>
where
    C: AsyncRead + AsyncWrite + Unpin,
    F: Future<Output = Result<(), ServeError>>,
{
    deadline.ensure(ServeError::Deadline)?;
    // AcceptedChat::serve wraps the complete serve_chat_with_budget future—including
    // receive_admitted—in service.gate.closed(), and receive_admitted reads client so
    // peer disconnect yields ReceiveError::Incomplete without blocking.
    let Some(received) = receive_admitted(client, policy, deadline, budget).await? else {
        trace.mark("request-intake", "rate-rejected");
        return Ok(());
    };
    trace.mark("request-intake", "admitted");
    let (client, pending) = received.into_parts();
    serve(client, pending, trace).await
}

async fn serve_admitted(
    mut input: impl AsyncRead + Unpin,
    output: impl AsyncWrite + Unpin,
    pending: PendingChat,
    backend: &(impl BackendConnector + ?Sized),
    deadline: RequestDeadline,
    trace: TraceId,
) -> Result<(), ServeError> {
    let mut surplus = [0u8; 1];
    let mut abandoned = pin!(input.read(&mut surplus));
    let mut pipeline = Box::pin(async move {
        let count_started = Instant::now();
        trace.mark("token-count", "start");
        let counted = async {
            let counter = backend
                .connect(deadline.limit(Instant::now() + CONNECT_TIMEOUT))
                .await?;
            count_and_admit(counter, pending, backend.policy(), deadline).await
        }
        .await;
        let chat = match counted {
            Ok(chat) => {
                trace.mark("token-count", "complete");
                chat
            }
            Err(error) => {
                trace.mark("token-count", "failed");
                let reply = if error == BackendError::Admission(Rejection::ContextLimit) {
                    ErrorReply::ContextLimit
                } else {
                    note_backend_failure("token-count", error, count_started);
                    ErrorReply::BackendTokenCountFailed
                };
                send_error_reply(output, reply, deadline)
                    .await
                    .map_err(ServeError::Response)?;
                return Err(ServeError::Backend(error));
            }
        };
        let streaming = chat.streams_response();
        let generation_started = Instant::now();
        trace.mark("generation-exchange", "start");
        let generated = async {
            let generation = backend
                .connect(deadline.limit(Instant::now() + CONNECT_TIMEOUT))
                .await?;
            request_chat_owned(generation, chat, backend.policy(), deadline).await
        }
        .await;
        let response = match generated {
            Ok(response) => {
                trace.mark("generation-exchange", "headers");
                response
            }
            Err(error) => {
                trace.mark("generation-exchange", "failed");
                note_backend_failure("generation", error, generation_started);
                send_error_reply(output, ErrorReply::BackendGenerationFailed, deadline)
                    .await
                    .map_err(ServeError::Response)?;
                return Err(ServeError::Backend(error));
            }
        };
        let forwarded =
            send_buffered_chat_response_mode(output, response, streaming, deadline, trace).await;
        if forwarded.is_ok() {
            trace.mark("response-framing", "complete");
        }
        forwarded.map_err(ServeError::Response)
    });
    let mut timer = pin!(deadline.wait());
    let result = poll_fn(|cx| {
        // Explicit time checks prevent immediately-ready futures from winning
        // after expiry. Abandonment wins ties over successful pipeline progress.
        if deadline.expired() || timer.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(ServeError::Deadline));
        }
        if abandoned.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(ServeError::ClientAbandoned));
        }
        pipeline.as_mut().poll(cx)
    })
    .await;
    deadline.ensure(ServeError::Deadline)?;
    result
}

fn write_backend_failure(
    writer: &mut (impl std::io::Write + ?Sized),
    stage: &str,
    error: BackendError,
    started: Instant,
) {
    let _recorded = writeln!(
        writer,
        "Local model request failed: stage={stage}, error={error:?}, elapsed_ms={}.",
        started.elapsed().as_millis()
    );
}

std::thread_local! {
    static FAILURE_CAPTURE: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

/// Captures redacted backend failure diagnostics emitted on the current thread during `work`.
pub fn capture_backend_failures<R>(work: impl FnOnce() -> R) -> (R, String) {
    struct Restore(Option<Vec<u8>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FAILURE_CAPTURE.with_borrow_mut(|slot| {
                *slot = self.0.take();
            });
        }
    }

    let prior = FAILURE_CAPTURE.with_borrow_mut(|slot| slot.replace(Vec::new()));
    let _restore = Restore(prior);
    let output = work();
    let captured = FAILURE_CAPTURE.with_borrow_mut(|slot| slot.take().unwrap_or_default());
    let text = String::from_utf8_lossy(&captured).into_owned();
    (output, text)
}

// Retain the failure category before a client write or teardown can obscure it.
// BackendError contains only fixed classifications, never upstream bytes,
// prompts, credentials or native I/O messages. Expected context rejection is
// handled above without recording a model failure.
fn note_backend_failure(stage: &str, error: BackendError, started: Instant) {
    let handled = FAILURE_CAPTURE.with_borrow_mut(|slot| {
        if let Some(buffer) = slot.as_mut() {
            write_backend_failure(buffer, stage, error, started);
            true
        } else {
            false
        }
    });
    if !handled {
        write_backend_failure(&mut std::io::stderr().lock(), stage, error, started);
    }
}

async fn receive_admitted<C>(
    client: C,
    policy: &RequestPolicy,
    deadline: RequestDeadline,
    budget: Option<&BurstBudget>,
) -> Result<Option<ReceivedChat<C>>, ServeError>
where
    C: AsyncRead + AsyncWrite + Unpin,
{
    match receive_chat_with_budget(
        client,
        policy,
        deadline.limit(Instant::now() + INTAKE_TIMEOUT),
        budget,
    )
    .await
    .map_err(ServeError::Receive)?
    {
        BudgetedChat::Ready(received) => Ok(Some(received)),
        BudgetedChat::RateLimited {
            mut stream,
            remaining,
            intake_deadline,
        } => {
            send_rate_rejection(&mut stream, intake_deadline.into())
                .await
                .map_err(ServeError::Response)?;
            discard_rate_body(&mut stream, remaining, intake_deadline)
                .await
                .map_err(ServeError::Receive)?;
            Ok(None)
        }
        BudgetedChat::Rejected(client, rejection) => {
            let reply = match rejection {
                Rejection::ChatControlTokens => ErrorReply::ControlTokens,
                Rejection::BodySize => ErrorReply::RequestBodyTooLarge,
                Rejection::ChatSchema | Rejection::CompletionLimit => {
                    ErrorReply::InvalidChatRequest
                }
                _ => return Err(ServeError::Receive(ReceiveError::Policy(rejection))),
            };
            send_error_reply(client, reply, deadline)
                .await
                .map_err(ServeError::Response)?;
            if rejection == Rejection::ChatControlTokens {
                return Ok(None);
            }
            Err(ServeError::Receive(ReceiveError::Policy(rejection)))
        }
    }
}
