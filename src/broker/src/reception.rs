//! One-request HTTP/1.1 reception, without binding a socket or sending a response.
//!
//! The supervisor must bound accepted connections before calling this adapter,
//! supply its total request deadline, and use an owned stream whose Drop closes
//! the connection. No background task or borrowed stream is retained here.

use crate::{
    AuthorizedHead, MAX_HEADER_BYTES, MAX_HEADERS, PendingChat, Rejection, RequestPolicy,
    service::BurstBudget, wire,
};
use std::{io, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    time::{Instant, timeout_at},
};

/// Maximum elapsed time for receiving and authorizing the request headers.
pub const HEADER_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum elapsed time for receiving and validating the complete request.
pub const INTAKE_TIMEOUT: Duration = Duration::from_secs(30);
const CHAT_ROUTE: &str = "/v1/chat/completions";

/// Value-free errors: no raw headers, credential, body or I/O diagnostic escapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiveError {
    /// The header, intake or supervisor deadline has expired.
    Deadline,
    /// The supplied stream failed during reception.
    Io,
    /// Storage for a bounded request could not be reserved.
    Storage,
    /// The stream ended before the complete request arrived.
    Incomplete,
    /// The header block exceeded the byte or header-count limit.
    HeadLimit,
    /// The request has unsupported HTTP/1.1 wire syntax.
    WireSyntax,
    /// Bytes beyond the declared body arrived with the headers.
    SurplusBytes,
    /// The parsed request was rejected by the request policy.
    Policy(Rejection),
}

/// No Debug implementation: this contains private input and an owned stream.
pub struct ReceivedChat<R> {
    stream: R,
    chat: PendingChat,
}

pub(crate) enum BudgetedChat<R> {
    Ready(ReceivedChat<R>),
    RateLimited {
        stream: R,
        remaining: usize,
        intake_deadline: Instant,
    },
    Rejected(R, Rejection),
}

struct ReceivedHead<R> {
    stream: R,
    authorized: AuthorizedHead,
    raw: Vec<u8>,
    head_end: usize,
    intake_deadline: Instant,
}

impl<R> ReceivedChat<R> {
    /// The response adapter must send one response with Connection: close,
    /// then drop the stream. Never reuse it for another request. Exact token
    /// admission is still required before contacting the generation endpoint.
    pub fn into_parts(self) -> (R, PendingChat) {
        (self.stream, self.chat)
    }
}

/// Receive one request under absolute header/intake/supervisor deadlines.
///
/// Requires a Tokio time driver. Takes ownership so errors and cancellation drop
/// the stream. At most 16 KiB (including line/whitespace) is read before head
/// authorization; this fixed buffer also receives bodies that fit beside the
/// head. Larger authorized bodies reuse that allocation, with requested growth
/// bounded by the declared body length (at most 1 MiB).
/// Duplicate headers reach [`RequestPolicy`] unchanged in multiplicity. No chunked
/// decoding, trailing requests, connection reuse, listener or production token
/// counter is provided.
/// Later surplus bytes are left unread and must be discarded when closing.
///
/// # Errors
/// Returns [`ReceiveError`] for an expired deadline, stream failure, incomplete
/// or oversized headers/body, invalid wire syntax, surplus bytes, unavailable
/// body storage or policy rejection.
pub async fn receive_chat<R: AsyncRead + Unpin>(
    stream: R,
    policy: &RequestPolicy,
    supervisor_deadline: Instant,
) -> Result<ReceivedChat<R>, ReceiveError> {
    let head = receive_head(stream, policy, supervisor_deadline).await?;
    let (stream, chat) = receive_body(head).await?;
    Ok(ReceivedChat {
        stream,
        chat: chat.map_err(ReceiveError::Policy)?,
    })
}

pub(crate) async fn receive_chat_with_budget<R: AsyncRead + Unpin>(
    stream: R,
    policy: &RequestPolicy,
    supervisor_deadline: Instant,
    budget: Option<&BurstBudget>,
) -> Result<BudgetedChat<R>, ReceiveError> {
    let head = receive_head(stream, policy, supervisor_deadline).await?;
    if budget.is_some_and(|budget| budget.take(Instant::now()).is_err()) {
        return Ok(BudgetedChat::RateLimited {
            stream: head.stream,
            remaining: head.authorized.length - (head.raw.len() - head.head_end),
            intake_deadline: head.intake_deadline,
        });
    }
    let (stream, chat) = receive_body(head).await?;
    Ok(match chat {
        Ok(chat) => BudgetedChat::Ready(ReceivedChat { stream, chat }),
        Err(rejection) => BudgetedChat::Rejected(stream, rejection),
    })
}

/// Finish receiving only the already bounded, rejected body after write-half
/// shutdown. This avoids resetting a write-before-read TCP client on close.
pub(crate) async fn discard_rate_body<R: AsyncRead + Unpin + ?Sized>(
    stream: &mut R,
    mut remaining: usize,
    intake_deadline: Instant,
) -> Result<(), ReceiveError> {
    let mut scratch = [0u8; 4096];
    while remaining != 0 {
        let limit = remaining.min(scratch.len());
        match read_before(stream.read(&mut scratch[..limit]), intake_deadline).await {
            Ok(count) => remaining -= count,
            // A client which read the denial/FIN may close without sending its
            // body. No accepted request or backend work depends on those bytes.
            Err(ReceiveError::Incomplete) => break,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

async fn receive_head<R: AsyncRead + Unpin>(
    mut stream: R,
    policy: &RequestPolicy,
    supervisor_deadline: Instant,
) -> Result<ReceivedHead<R>, ReceiveError> {
    let start = Instant::now();
    let intake_deadline = supervisor_deadline.min(start + INTAKE_TIMEOUT);
    let header_deadline = intake_deadline.min(start + HEADER_TIMEOUT);
    ensure_time(header_deadline)?;

    // Fill spare capacity directly and limit reads independently of the
    // allocation, which can have more space than was requested.
    let mut raw = Vec::new();
    raw.try_reserve_exact(MAX_HEADER_BYTES)
        .map_err(|_| ReceiveError::Storage)?;
    let limit = u64::try_from(MAX_HEADER_BYTES).map_err(|_| ReceiveError::Storage)?;
    let mut bounded = (&mut stream).take(limit);
    let head_end = loop {
        if raw.len() == MAX_HEADER_BYTES {
            return Err(ReceiveError::HeadLimit);
        }
        let previous = raw.len();
        read_before(bounded.read_buf(&mut raw), header_deadline).await?;
        if let Some(end) = wire::head_end(&raw, previous) {
            break end;
        }
    };
    let authorized = parse_head(policy, &raw[..head_end])?;
    ensure_time(header_deadline)?;

    let length = authorized.length;
    let prefix_length = raw.len() - head_end;
    if prefix_length > length {
        return Err(ReceiveError::SurplusBytes);
    }
    Ok(ReceivedHead {
        stream,
        authorized,
        raw,
        head_end,
        intake_deadline,
    })
}

async fn receive_body<R: AsyncRead + Unpin>(
    head: ReceivedHead<R>,
) -> Result<(R, Result<PendingChat, Rejection>), ReceiveError> {
    let ReceivedHead {
        mut stream,
        authorized,
        raw,
        head_end,
        intake_deadline,
    } = head;
    let length = authorized.length;
    let (mut raw, body_start) = if length <= MAX_HEADER_BYTES - head_end {
        // Small bodies already have reserved space alongside the header.
        (raw, head_end)
    } else {
        (body_buffer(raw, head_end, length)?, 0)
    };
    let body_end = body_start + length;
    // Allocator capacity can exceed the reservation. Keep the reader bounded by
    // the declared body regardless of spare capacity or socket fragmentation.
    let remaining = u64::try_from(body_end - raw.len()).map_err(|_| ReceiveError::Storage)?;
    let mut bounded = (&mut stream).take(remaining);
    while raw.len() < body_end {
        read_before(bounded.read_buf(&mut raw), intake_deadline).await?;
    }
    ensure_time(intake_deadline)?;
    let chat = authorized.prepare(&raw[body_start..]);
    ensure_time(intake_deadline)?;
    Ok((stream, chat))
}

fn body_buffer(mut raw: Vec<u8>, head_end: usize, length: usize) -> Result<Vec<u8>, ReceiveError> {
    // Compact only the received body prefix before reserving the final space.
    raw.copy_within(head_end.., 0);
    raw.truncate(raw.len() - head_end);
    raw.try_reserve_exact(length - raw.len())
        .map_err(|_| ReceiveError::Storage)?;
    Ok(raw)
}

async fn read_before(
    read: impl Future<Output = io::Result<usize>>,
    deadline: Instant,
) -> Result<usize, ReceiveError> {
    ensure_time(deadline)?;
    let count = timeout_at(deadline, read)
        .await
        .map_err(|_| ReceiveError::Deadline)?
        .map_err(|_| ReceiveError::Io)?;
    // timeout_at allows an immediately ready future to win after expiry.
    ensure_time(deadline)?;
    if count == 0 {
        return Err(ReceiveError::Incomplete);
    }
    Ok(count)
}

fn ensure_time(deadline: Instant) -> Result<(), ReceiveError> {
    crate::deadline::RequestDeadline::from(deadline).ensure(ReceiveError::Deadline)
}

fn parse_head(policy: &RequestPolicy, raw: &[u8]) -> Result<AuthorizedHead, ReceiveError> {
    // httparse permits leading blank lines and bare LF. This adapter does not.
    if raw.starts_with(b"\r\n") || !wire::valid_line_endings(raw) {
        return Err(ReceiveError::WireSyntax);
    }
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut parsed = httparse::Request::new(&mut headers);
    match parsed.parse(raw) {
        Ok(httparse::Status::Complete(end)) if end == raw.len() => {}
        Err(httparse::Error::TooManyHeaders) => return Err(ReceiveError::HeadLimit),
        _ => return Err(ReceiveError::WireSyntax),
    }
    if parsed.version != Some(1) {
        return Err(ReceiveError::WireSyntax);
    }
    // Normalized URI parsers can discard a fragment. Check the original target before any
    // normalization so an unsupported wire route cannot become the allowed one.
    if parsed.method != Some("POST") || parsed.path != Some(CHAT_ROUTE) {
        return Err(ReceiveError::Policy(Rejection::Route));
    }
    if !wire::valid_header_syntax(parsed.headers) {
        return Err(ReceiveError::WireSyntax);
    }
    policy
        .check_wire_headers(parsed.headers)
        .map_err(ReceiveError::Policy)
}

#[cfg(test)]
mod memory_tests;
