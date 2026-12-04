//! Bounded responses from an already HTTP-decoded backend body.
//!
//! The backend module provides a compatible supplied-stream HTTP decoder. Other
//! callers must bound upstream headers, validate framing, and supply a reader that reports
//! truncated Content-Length/chunked bodies as errors, never clean EOF. Raw socket
//! readers are unsuitable. No upstream headers are forwarded to the client.

use crate::{
    AdmittedChat, Object,
    deadline::RequestDeadline,
    trace::{DeliveryTrace, TraceId},
};
use serde::de::IgnoredAny;
use std::{
    fmt::NumBuffer,
    future::poll_fn,
    io::IoSlice,
    pin::{Pin, pin},
    task::Poll,
    time::Duration,
};
use tokio::{
    io::{
        AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf,
    },
    time::Instant,
};

/// Largest accepted decoded backend response body in bytes.
pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
/// Fixed payload buffer size for bounded JSON reads and SSE frames.
pub const RESPONSE_BUFFER_BYTES: usize = 8 * 1024;
/// Maximum elapsed time for writing and flushing one group of response bytes.
pub const CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const CHUNK_PREFIX_BYTES: usize = 2 * size_of::<usize>() + 2;
const MAX_SSE_READS_PER_GROUP: usize = 32;
// Three decimal digits per byte cover every usize; include the final CRLF pair.
const CONTENT_LENGTH_SPACE: usize = 3 * size_of::<usize>() + 4;

// Keep one literal for compile-time response head assembly.
macro_rules! common_headers {
    () => {
        "Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
    };
}
const SSE_HEAD: &str = concat!(
    "HTTP/1.1 200 OK\r\n",
    common_headers!(),
    "Content-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
);

/// Value-free errors: no upstream header, body, prompt or I/O diagnostic escapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseError {
    /// The supplied supervisor deadline has expired.
    Deadline,
    /// The backend status, encoding or content type is unsupported.
    BackendMetadata,
    /// The supplied decoded backend body failed while being read.
    BackendIo,
    /// The client stream failed while writing, flushing or shutting down.
    ClientIo,
    /// The client did not accept a complete write operation within its time limit.
    ClientWriteTimeout,
    /// The decoded backend body exceeds the fixed response cap.
    BodyLimit,
    /// A nonstreaming response is not a UTF-8 JSON object.
    JsonSyntax,
}

/// Fixed, value-free failures selected before response forwarding begins.
pub(crate) enum ErrorReply {
    ContextLimit,
    ControlTokens,
    RequestBodyTooLarge,
    InvalidChatRequest,
    BackendTokenCountFailed,
    BackendGenerationFailed,
}

/// Report a known failure without forwarding any private input or diagnostics.
/// The caller must not have written any response bytes.
pub(crate) async fn send_error_reply<W: AsyncWrite + Unpin>(
    mut client: W,
    reply: ErrorReply,
    supervisor_deadline: RequestDeadline,
) -> Result<(), ResponseError> {
    const LARGE_HEAD: &str = concat!(
        "HTTP/1.1 413 Content Too Large\r\n",
        common_headers!(),
        "Content-Type: application/json\r\nContent-Length: "
    );
    const BAD_HEAD: &str = concat!(
        "HTTP/1.1 400 Bad Request\r\n",
        common_headers!(),
        "Content-Type: application/json\r\nContent-Length: "
    );
    const BACKEND_HEAD: &str = concat!(
        "HTTP/1.1 502 Bad Gateway\r\n",
        common_headers!(),
        "Content-Type: application/json\r\nContent-Length: "
    );
    let (prefix, body): (&str, &[u8]) = match reply {
        ErrorReply::ContextLimit => (
            LARGE_HEAD,
            br#"{"error":{"code":"context_length_exceeded"}}"#,
        ),
        ErrorReply::ControlTokens => (
            BAD_HEAD,
            br#"{"error":{"code":"input_control_tokens_rejected"}}"#,
        ),
        ErrorReply::RequestBodyTooLarge => (
            LARGE_HEAD,
            br#"{"error":{"code":"request_body_too_large"}}"#,
        ),
        ErrorReply::InvalidChatRequest => {
            (BAD_HEAD, br#"{"error":{"code":"invalid_chat_request"}}"#)
        }
        ErrorReply::BackendTokenCountFailed => (
            BACKEND_HEAD,
            br#"{"error":{"code":"backend_token_count_failed"}}"#,
        ),
        ErrorReply::BackendGenerationFailed => (
            BACKEND_HEAD,
            br#"{"error":{"code":"backend_generation_failed"}}"#,
        ),
    };
    let mut head = [0; LARGE_HEAD.len() + CONTENT_LENGTH_SPACE];
    let head = rejection_head(&mut head, prefix.as_bytes(), body.len());
    write_group(&mut client, &[head, body], supervisor_deadline, true).await
}

/// Send one fixed authenticated burst denial before counting or generation.
/// The fixed one-token-per-second budget needs at most one second to refill.
pub(crate) async fn send_rate_rejection<W: AsyncWrite + Unpin>(
    mut client: W,
    supervisor_deadline: RequestDeadline,
) -> Result<(), ResponseError> {
    const BODY: &[u8] = br#"{"error":{"code":"rate_limit_exceeded"}}"#;
    const HEAD: &str = concat!(
        "HTTP/1.1 429 Too Many Requests\r\n",
        common_headers!(),
        "Retry-After: 1\r\nContent-Type: application/json\r\nContent-Length: "
    );
    let mut head = [0; HEAD.len() + CONTENT_LENGTH_SPACE];
    let head = rejection_head(&mut head, HEAD.as_bytes(), BODY.len());
    write_group(&mut client, &[head, BODY], supervisor_deadline, true).await
}

// Callers reserve prefix.len() + CONTENT_LENGTH_SPACE on their own stacks.
// Keep headers contiguous so rejection still writes only a head and a body.
fn rejection_head<'a>(storage: &'a mut [u8], prefix: &[u8], length: usize) -> &'a [u8] {
    let mut digits = NumBuffer::new();
    let digits = length.format_into(&mut digits).as_bytes();
    let end = prefix.len() + digits.len();
    storage[..prefix.len()].copy_from_slice(prefix);
    storage[prefix.len()..end].copy_from_slice(digits);
    storage[end..end + 4].copy_from_slice(b"\r\n\r\n");
    &storage[..end + 4]
}

/// Bounded backend response metadata and decoded body reader.
pub struct BackendResponse<R> {
    status: u16,
    headers: Vec<(String, Vec<u8>)>,
    body: R,
}

impl<R> BackendResponse<R> {
    /// Construct a backend response with an HTTP status code and decoded body reader.
    #[must_use]
    pub fn new(status: u16, body: R) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body,
        }
    }

    /// Append a header entry and return `self` for builder-style setup.
    #[must_use]
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<Vec<u8>>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Return the HTTP status code.
    #[must_use]
    pub const fn status(&self) -> u16 {
        self.status
    }

    /// Update the HTTP status code.
    pub fn set_status(&mut self, status: u16) {
        self.status = status;
    }

    /// Return the ordered header name/value pairs.
    #[must_use]
    pub fn headers(&self) -> &[(String, Vec<u8>)] {
        &self.headers
    }

    /// Replace all headers matching `name` ASCII-case-insensitively with one entry.
    pub fn set_header(&mut self, name: impl Into<String>, value: impl Into<Vec<u8>>) {
        let name = name.into();
        self.headers
            .retain(|(existing, _)| !existing.eq_ignore_ascii_case(&name));
        self.headers.push((name, value.into()));
    }

    /// Append a header entry without removing existing entries of the same name.
    pub fn append_header(&mut self, name: impl Into<String>, value: impl Into<Vec<u8>>) {
        self.headers.push((name.into(), value.into()));
    }

    /// Remove all headers matching `name` ASCII-case-insensitively.
    pub fn remove_header(&mut self, name: &str) {
        self.headers
            .retain(|(existing, _)| !existing.eq_ignore_ascii_case(name));
    }

    /// Consume the response metadata and return the inner decoded body reader.
    #[must_use]
    pub fn into_body(self) -> R {
        self.body
    }
}

/// Send one HTTP/1.1 response, then drop both owned endpoints.
///
/// Requires a Tokio time driver and endpoints whose Drop closes their connection.
/// The lifetime bounds discourage borrowed endpoints but cannot prove Drop
/// behavior. The backend body MUST already be HTTP-decoded with truncated framing
/// reported as an error. Status must be 200 and the singleton Content-Type must
/// match the admitted request's stream setting. Content-Encoding is unsupported.
///
/// JSON is buffered within a fixed cap and checked for object syntax before any
/// write. SSE bytes are streamed unchanged with chunked HTTP framing; clean EOF
/// finishes the HTTP body but does not prove successful generation or valid SSE.
/// No `[DONE]` event is invented. Model text still requires safe client rendering.
///
/// All errors/cancellation drop both endpoints without graceful shutdown. Never
/// retry or append another response after an error: writes may be partial. The
/// future supervisor must monitor real client disconnects and cancel this future
/// while it awaits backend data; [`AsyncWrite`] alone cannot detect that disconnect.
///
/// # Errors
/// Returns [`ResponseError`] for an expired deadline, invalid response metadata,
/// body limit, JSON syntax failure or backend/client I/O failure. Client writes
/// may already be partial; callers must close the endpoints without retrying.
pub async fn send_chat_response<W, R>(
    client: W,
    backend: BackendResponse<R>,
    chat: &AdmittedChat,
    supervisor_deadline: impl Into<RequestDeadline>,
) -> Result<(), ResponseError>
where
    W: AsyncWrite + Unpin,
    R: AsyncRead + Unpin,
{
    send_chat_response_mode(
        client,
        backend,
        chat.streams_response(),
        supervisor_deadline.into(),
    )
    .await
}

pub(crate) async fn send_chat_response_mode<W, R>(
    mut client: W,
    backend: BackendResponse<R>,
    streaming: bool,
    supervisor_deadline: RequestDeadline,
) -> Result<(), ResponseError>
where
    W: AsyncWrite + Unpin,
    R: AsyncRead + Unpin,
{
    supervisor_deadline.ensure(ResponseError::Deadline)?;
    validate_metadata(&backend, streaming)?;
    let mut body = backend.into_body();
    let mut trace = DeliveryTrace::default();
    if streaming {
        write_sse_response(&mut client, &mut body, supervisor_deadline, &mut trace).await
    } else {
        write_json_response(&mut client, &mut body, supervisor_deadline, &mut trace).await
    }
}

// The owned backend decoder has already validated response metadata and can
// lend payloads. Keep the public AsyncRead adapter for supplied readers while
// production can use vectored writes for full spans.
pub(crate) async fn send_buffered_chat_response_mode<W, R>(
    mut client: W,
    mut body: R,
    streaming: bool,
    supervisor_deadline: RequestDeadline,
    trace: TraceId,
) -> Result<(), ResponseError>
where
    W: AsyncWrite + Unpin,
    R: AsyncBufRead + Unpin,
{
    supervisor_deadline.ensure(ResponseError::Deadline)?;
    let mut trace = DeliveryTrace::new(trace);
    if streaming && client.is_write_vectored() {
        write_buffered_sse_response(&mut client, &mut body, supervisor_deadline, &mut trace).await
    } else if streaming {
        write_sse_response(&mut client, &mut body, supervisor_deadline, &mut trace).await
    } else {
        write_json_response(&mut client, &mut body, supervisor_deadline, &mut trace).await
    }
}

async fn forward_sse_chunk<W: AsyncWrite + Unpin + ?Sized, R: AsyncRead + Unpin + ?Sized>(
    client: &mut W,
    body: &mut R,
    buffer: &mut [u8; CHUNK_PREFIX_BYTES + RESPONSE_BUFFER_BYTES + 2],
    sent: &mut usize,
    pending_head: &mut Option<&[u8]>,
    deadline: RequestDeadline,
    trace: &mut DeliveryTrace,
) -> Result<bool, ResponseError> {
    // Send the last admitted bytes before probing at the cap. Reading the
    // surplus byte in the same group could discard an otherwise usable prefix.
    let remaining = MAX_RESPONSE_BYTES - *sent;
    let bound = RESPONSE_BUFFER_BYTES.min(remaining.max(1));
    let payload = &mut buffer[CHUNK_PREFIX_BYTES..CHUNK_PREFIX_BYTES + bound];
    let count = read_before(body, payload, deadline).await?;
    if count == 0 {
        return Ok(false);
    }
    if count > remaining {
        return Err(ResponseError::BodyLimit);
    }
    let (count, status) = extend_sse_group(body, payload, count, deadline).await?;
    write_sse_chunk(
        client,
        sse_frame(buffer, count),
        pending_head,
        deadline,
        trace,
    )
    .await?;
    *sent += count;
    status.more()
}

async fn write_sse_chunk<W: AsyncWrite + Unpin + ?Sized>(
    client: &mut W,
    chunk: &[u8],
    pending_head: &mut Option<&[u8]>,
    deadline: RequestDeadline,
    trace: &mut DeliveryTrace,
) -> Result<(), ResponseError> {
    trace.ready();
    if let Some(head) = pending_head.take() {
        write_vectored_group(
            client,
            &mut [IoSlice::new(head), IoSlice::new(chunk)],
            deadline,
            false,
        )
        .await?;
    } else {
        write_group(client, &[chunk], deadline, false).await?;
    }
    trace.delivered();
    Ok(())
}

async fn write_sse_response<W: AsyncWrite + Unpin + ?Sized, R: AsyncRead + Unpin + ?Sized>(
    client: &mut W,
    body: &mut R,
    supervisor_deadline: RequestDeadline,
    trace: &mut DeliveryTrace,
) -> Result<(), ResponseError> {
    write_group(client, &[SSE_HEAD.as_bytes()], supervisor_deadline, false).await?;
    // Read into the final wire frame: no per-chunk String allocation or
    // separate writes for the size, payload and CRLF.
    let mut buffer = [0u8; CHUNK_PREFIX_BYTES + RESPONSE_BUFFER_BYTES + 2];
    let mut sent = 0;
    let mut no_head = None;
    while forward_sse_chunk(
        client,
        body,
        &mut buffer,
        &mut sent,
        &mut no_head,
        supervisor_deadline,
        trace,
    )
    .await?
    {}
    // Never emit the terminator on backend error, byte limit or deadline.
    write_group(client, &[b"0\r\n\r\n"], supervisor_deadline, true).await
}

fn chunk_prefix(buffer: &mut [u8], mut size: usize) -> &[u8] {
    let mut first = buffer.len() - 2;
    buffer[first..].copy_from_slice(b"\r\n");
    loop {
        first -= 1;
        buffer[first] = b"0123456789ABCDEF"[size & 0xf];
        size >>= 4;
        if size == 0 {
            return &buffer[first..];
        }
    }
}

fn sse_frame(
    buffer: &mut [u8; CHUNK_PREFIX_BYTES + RESPONSE_BUFFER_BYTES + 2],
    count: usize,
) -> &[u8] {
    let (prefix, _) = buffer.split_at_mut(CHUNK_PREFIX_BYTES);
    let first = CHUNK_PREFIX_BYTES - chunk_prefix(prefix, count).len();
    let end = CHUNK_PREFIX_BYTES + count;
    buffer[end..end + 2].copy_from_slice(b"\r\n");
    &buffer[first..end + 2]
}

async fn write_buffered_sse_response<
    W: AsyncWrite + Unpin + ?Sized,
    R: AsyncBufRead + Unpin + ?Sized,
>(
    client: &mut W,
    body: &mut R,
    deadline: RequestDeadline,
    trace: &mut DeliveryTrace,
) -> Result<(), ResponseError> {
    let mut pending_head = Some(SSE_HEAD.as_bytes());
    let mut frame = [0; CHUNK_PREFIX_BYTES + RESPONSE_BUFFER_BYTES + 2];
    let mut sent = 0;
    loop {
        deadline.ensure(ResponseError::Deadline)?;
        let available = {
            let mut fill = pin!(body.fill_buf());
            // Coalesce the head with an immediately ready first chunk. If
            // the backend needs to wait, send the head before resuming the read.
            let first_poll = if pending_head.is_some() {
                match poll_fn(|cx| Poll::Ready(fill.as_mut().poll(cx))).await {
                    Poll::Ready(result) => Some(result),
                    Poll::Pending => {
                        write_group(client, &[SSE_HEAD.as_bytes()], deadline, false).await?;
                        pending_head = None;
                        None
                    }
                }
            } else {
                None
            };
            match first_poll {
                Some(result) => result,
                None => deadline
                    .timeout(fill)
                    .await
                    .map_err(|_| ResponseError::Deadline)?,
            }
            .map_err(|_| ResponseError::BackendIo)?
        };
        deadline.ensure(ResponseError::Deadline)?;
        if available.is_empty() {
            break;
        }
        let bound = RESPONSE_BUFFER_BYTES.min(MAX_RESPONSE_BYTES - sent);
        if bound == 0 {
            return Err(ResponseError::BodyLimit);
        }
        if available.len() >= RESPONSE_BUFFER_BYTES && bound == RESPONSE_BUFFER_BYTES {
            // A full ready span needs neither a payload copy nor a staging
            // read. Vectored output retains one socket write on the common path.
            trace.ready();
            let mut prefix = [0; CHUNK_PREFIX_BYTES];
            let prefix = chunk_prefix(&mut prefix, RESPONSE_BUFFER_BYTES);
            if let Some(head) = pending_head.take() {
                write_vectored_group(
                    client,
                    &mut [
                        IoSlice::new(head),
                        IoSlice::new(prefix),
                        IoSlice::new(&available[..RESPONSE_BUFFER_BYTES]),
                        IoSlice::new(b"\r\n"),
                    ],
                    deadline,
                    false,
                )
                .await?;
            } else {
                write_vectored_group(
                    client,
                    &mut [
                        IoSlice::new(prefix),
                        IoSlice::new(&available[..RESPONSE_BUFFER_BYTES]),
                        IoSlice::new(b"\r\n"),
                    ],
                    deadline,
                    false,
                )
                .await?;
            }
            trace.delivered();
            body.consume(RESPONSE_BUFFER_BYTES);
            sent += RESPONSE_BUFFER_BYTES;
            continue;
        }
        // Start small groups with the bytes already borrowed from the body.
        // Additional immediately ready bytes still share the same wire frame.
        let payload = &mut frame[CHUNK_PREFIX_BYTES..CHUNK_PREFIX_BYTES + bound];
        let count = available.len().min(bound);
        payload[..count].copy_from_slice(&available[..count]);
        body.consume(count);
        let (count, status) = extend_sse_group(body, payload, count, deadline).await?;
        write_sse_chunk(
            client,
            sse_frame(&mut frame, count),
            &mut pending_head,
            deadline,
            trace,
        )
        .await?;
        sent += count;
        if !status.more()? {
            break;
        }
    }
    if let Some(head) = pending_head.take() {
        write_vectored_group(
            client,
            &mut [IoSlice::new(head), IoSlice::new(b"0\r\n\r\n")],
            deadline,
            true,
        )
        .await
    } else {
        write_group(client, &[b"0\r\n\r\n"], deadline, true).await
    }
}

async fn run_client_write<F>(
    supervisor_deadline: RequestDeadline,
    op: F,
) -> Result<(), ResponseError>
where
    F: Future<Output = std::io::Result<()>>,
{
    let deadline = supervisor_deadline.earlier(Instant::now() + CLIENT_WRITE_TIMEOUT);
    supervisor_deadline.ensure(ResponseError::Deadline)?;
    deadline.ensure(ResponseError::ClientWriteTimeout)?;
    let result = deadline.timeout(op).await;
    // timeout_at allows an immediately ready operation to win after expiry.
    supervisor_deadline.ensure(ResponseError::Deadline)?;
    deadline.ensure(ResponseError::ClientWriteTimeout)?;
    result
        .map_err(|_| ResponseError::ClientWriteTimeout)?
        .map_err(|_| ResponseError::ClientIo)
}

async fn write_vectored_group<W: AsyncWrite + Unpin + ?Sized>(
    client: &mut W,
    slices: &mut [IoSlice<'_>],
    supervisor_deadline: RequestDeadline,
    shutdown: bool,
) -> Result<(), ResponseError> {
    run_client_write(supervisor_deadline, async {
        crate::wire::write_vectored_all(client, slices).await?;
        if shutdown {
            client.shutdown().await?;
        }
        Ok(())
    })
    .await
}

enum SseReadStatus {
    Open,
    Complete,
    Failed,
}

impl SseReadStatus {
    fn more(self) -> Result<bool, ResponseError> {
        match self {
            Self::Open => Ok(true),
            Self::Complete => Ok(false),
            Self::Failed => Err(ResponseError::BackendIo),
        }
    }
}

// Coalesce immediately-ready reads after the first payload, with a finite poll
// count and no delay timer.
// If read-ahead discovers an error, deliver the valid prefix before reporting it;
// the caller must omit successful terminal framing and close both endpoints.
async fn extend_sse_group<R: AsyncRead + Unpin + ?Sized>(
    body: &mut R,
    buffer: &mut [u8],
    mut count: usize,
    deadline: RequestDeadline,
) -> Result<(usize, SseReadStatus), ResponseError> {
    for _ in 1..MAX_SSE_READS_PER_GROUP {
        if count == buffer.len() {
            break;
        }
        deadline.ensure(ResponseError::Deadline)?;
        let ready = poll_fn(|cx| {
            let mut output = ReadBuf::new(&mut buffer[count..]);
            Poll::Ready(match Pin::new(&mut *body).poll_read(cx, &mut output) {
                Poll::Pending => None,
                Poll::Ready(result) => Some(result.map(|()| output.filled().len())),
            })
        })
        .await;
        deadline.ensure(ResponseError::Deadline)?;
        match ready {
            None => break,
            Some(Ok(0)) => return Ok((count, SseReadStatus::Complete)),
            Some(Ok(read)) => count += read,
            Some(Err(_)) => return Ok((count, SseReadStatus::Failed)),
        }
    }
    Ok((count, SseReadStatus::Open))
}

async fn write_json_response<W: AsyncWrite + Unpin + ?Sized, R: AsyncRead + Unpin + ?Sized>(
    client: &mut W,
    body: &mut R,
    supervisor_deadline: RequestDeadline,
    trace: &mut DeliveryTrace,
) -> Result<(), ResponseError> {
    const OK_HEAD: &str = concat!(
        "HTTP/1.1 200 OK\r\n",
        common_headers!(),
        "Content-Type: application/json\r\nContent-Length: "
    );
    let bytes = collect_json(body, supervisor_deadline).await?;
    trace.ready();
    let mut digits = NumBuffer::new();
    let length = bytes.len().format_into(&mut digits).as_bytes();
    write_vectored_group(
        client,
        &mut [
            IoSlice::new(OK_HEAD.as_bytes()),
            IoSlice::new(length),
            IoSlice::new(b"\r\n\r\n"),
            IoSlice::new(&bytes),
        ],
        supervisor_deadline,
        true,
    )
    .await?;
    trace.delivered();
    Ok(())
}

fn validate_metadata<R>(
    backend: &BackendResponse<R>,
    streaming: bool,
) -> Result<(), ResponseError> {
    if backend.status() != 200
        || backend
            .headers()
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("content-encoding"))
    {
        return Err(ResponseError::BackendMetadata);
    }
    let mut content_types = backend
        .headers()
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("content-type"))
        .map(|(_, value)| value.as_slice());
    let content_type = content_types.next().ok_or(ResponseError::BackendMetadata)?;
    if content_types.next().is_some() || !valid_content_type(content_type, streaming) {
        return Err(ResponseError::BackendMetadata);
    }
    Ok(())
}

pub(crate) fn valid_content_type(content_type: &[u8], streaming: bool) -> bool {
    let expected: &[u8] = if streaming {
        b"text/event-stream"
    } else {
        b"application/json"
    };
    let Some(media) = content_type.get(..expected.len()) else {
        return false;
    };
    let parameters = &content_type[expected.len()..];
    media.eq_ignore_ascii_case(expected)
        && (parameters.is_empty() || parameters.eq_ignore_ascii_case(b"; charset=utf-8"))
}

async fn collect_json<R: AsyncRead + Unpin + ?Sized>(
    body: &mut R,
    deadline: RequestDeadline,
) -> Result<Vec<u8>, ResponseError> {
    // Read into the final allocation's spare capacity without staging a copy or
    // initializing bytes that the reader will immediately overwrite. Reserve
    // explicitly so read_buf never supplies Vec's unbounded growth policy.
    let mut bytes = Vec::new();
    loop {
        if bytes.len() == MAX_RESPONSE_BYTES {
            // Keep the exact-limit overflow probe outside the accepted storage.
            if read_before(body, &mut [0u8; 1], deadline).await? != 0 {
                return Err(ResponseError::BodyLimit);
            }
            break;
        }
        deadline.ensure(ResponseError::Deadline)?;
        if bytes.len() == bytes.capacity() {
            let target = bytes
                .capacity()
                .saturating_mul(2)
                .clamp(RESPONSE_BUFFER_BYTES, MAX_RESPONSE_BYTES);
            bytes
                .try_reserve_exact(target - bytes.len())
                .map_err(|_| ResponseError::BodyLimit)?;
        }
        let bound = RESPONSE_BUFFER_BYTES.min(MAX_RESPONSE_BYTES - bytes.len());
        let limit = u64::try_from(bound).map_err(|_| ResponseError::BodyLimit)?;
        let mut bounded = (&mut *body).take(limit);
        let count = deadline
            .timeout(bounded.read_buf(&mut bytes))
            .await
            .map_err(|_| ResponseError::Deadline)?
            .map_err(|_| ResponseError::BackendIo)?;
        deadline.ensure(ResponseError::Deadline)?;
        if count == 0 {
            break;
        }
    }
    // Check UTF-8 explicitly: IgnoredAny need not materialize string values.
    std::str::from_utf8(&bytes).map_err(|_| ResponseError::JsonSyntax)?;
    serde_json::from_slice::<Object<IgnoredAny>>(&bytes).map_err(|_| ResponseError::JsonSyntax)?;
    // Parsing is bounded synchronous work, not a preemptive CPU deadline.
    deadline.ensure(ResponseError::Deadline)?;
    Ok(bytes)
}

async fn read_before<R: AsyncRead + Unpin + ?Sized>(
    body: &mut R,
    buffer: &mut [u8],
    deadline: RequestDeadline,
) -> Result<usize, ResponseError> {
    deadline.ensure(ResponseError::Deadline)?;
    let count = deadline
        .timeout(body.read(buffer))
        .await
        .map_err(|_| ResponseError::Deadline)?
        .map_err(|_| ResponseError::BackendIo)?;
    deadline.ensure(ResponseError::Deadline)?;
    Ok(count)
}

async fn write_group<W: AsyncWrite + Unpin + ?Sized>(
    client: &mut W,
    pieces: &[&[u8]],
    supervisor_deadline: RequestDeadline,
    shutdown: bool,
) -> Result<(), ResponseError> {
    // One deadline covers the whole group, including all partial writes, flush
    // and (on success only) shutdown. No helper restarts it between pieces.
    run_client_write(supervisor_deadline, async {
        for piece in pieces {
            client.write_all(piece).await?;
        }
        client.flush().await?;
        if shutdown {
            client.shutdown().await?;
        }
        Ok(())
    })
    .await
}

#[cfg(test)]
mod memory_tests;
