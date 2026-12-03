//! Single-request strict HTTP framing and value-free responses.

use crate::{
    Engine, Kind, Output,
    request::{self, Prepared},
    watchdog::Watchdog,
    wave,
};
use std::{
    fmt::NumBuffer,
    io::{self, Read, Write},
    net::{Shutdown, TcpStream},
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq as _;

const MAX_HEAD: usize = 16 * 1024;
const INTAKE: Duration = Duration::from_secs(10);
const WRITE: Duration = Duration::from_secs(5);
const RETAINED_WIRE_BYTES: usize = 64 * 1024;
// Retain at most four seconds of recognition storage between requests.
const RETAINED_INPUT_SAMPLES: usize = 16_000 * 4;

/// One bounded intake allocation reused between synchronous requests.
#[derive(Default)]
pub(super) struct Scratch {
    wire: Vec<u8>,
    samples: Vec<f32>,
}

fn scrub_wire(wire: &mut Vec<u8>) {
    // Scrub retained capacity as well as active length so bearer credentials
    // read into the header buffer do not outlive the connection.
    wire.fill(0);
    wire.resize(wire.capacity(), 0);
    std::hint::black_box(wire.as_mut_slice());
    wire.clear();
}

fn recycle_wire(wire: &mut Vec<u8>) {
    scrub_wire(wire);
    if wire.capacity() > RETAINED_WIRE_BYTES {
        drop(std::mem::take(wire));
    }
}

impl Scratch {
    fn recycle(&mut self) {
        recycle_wire(&mut self.wire);
        self.samples.clear();
        if self.samples.capacity() > RETAINED_INPUT_SAMPLES {
            drop(std::mem::take(&mut self.samples));
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        scrub_wire(&mut self.wire);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Error {
    status: u16,
    code: &'static str,
}

impl Error {
    pub(super) const fn new(status: u16, code: &'static str) -> Self {
        Self { status, code }
    }
    pub(super) const fn bad(code: &'static str) -> Self {
        Self::new(400, code)
    }
}

struct Head {
    health: bool,
    length: usize,
    media: String,
}

#[derive(Default)]
struct HeaderEnd {
    next: usize,
    #[cfg(test)]
    comparisons: usize,
}

impl HeaderEnd {
    fn find(&mut self, bytes: &[u8]) -> Option<usize> {
        let tail = &bytes[self.next..];
        if let Some(offset) = memchr::memmem::find(tail, b"\r\n\r\n") {
            #[cfg(test)]
            {
                self.comparisons += offset + 1;
            }
            return Some(self.next + offset + 4);
        }
        #[cfg(test)]
        {
            self.comparisons += tail.len().saturating_sub(3);
        }
        // An unchanged prefix cannot gain a delimiter; retain only its overlap.
        self.next = bytes.len().saturating_sub(3);
        None
    }
}

pub(super) fn handle(
    peer: &mut TcpStream,
    port: u16,
    key: &[u8; 64],
    engine: &mut (impl Engine + ?Sized),
    scratch: &mut Scratch,
) {
    let _ = peer.set_nodelay(true);
    let result = receive(peer, port, key, engine.kind(), scratch)
        .and_then(|prepared| respond(engine, &prepared, peer));
    scratch.recycle();
    if let Err(error) = result {
        if error.status == 0 {
            return;
        }
        let body = serde_json::json!({"error": {"code": error.code}}).to_string();
        if send(peer, error.status, "application/json", body.as_bytes()).is_err() {
            return;
        }
    }
    // Complete framed responses end gracefully before the socket is dropped.
    // Incomplete streams return above without manufacturing a successful end.
    let _closed = peer.shutdown(Shutdown::Write);
}

fn respond(
    engine: &mut (impl Engine + ?Sized),
    prepared: &Prepared<'_>,
    peer: &mut TcpStream,
) -> Result<(), Error> {
    let kind = engine.kind();
    let Some(input) = prepared.engine_request() else {
        let value = match kind {
            Kind::Canary => {
                serde_json::json!({"model":kind.model(),"ready":true,"sample_rate":16000,"max_clip_seconds":30,"input_format":"pcm_s16le_wav","channels":1})
            }
            Kind::QwenTts => {
                let sample_rate = engine.sample_rate();
                if wave::max_samples_for_rate(sample_rate).is_none() {
                    return Err(Error::new(502, "invalid_audio_output"));
                }
                serde_json::json!({"model":kind.model(),"ready":true,"voice_design":true,"sample_rate":sample_rate,"max_text_characters":2048,"max_voice_characters":1024,"streaming_pcm":engine.streaming_pcm(),"consistent_voice":engine.consistent_voice()})
            }
        };
        return send(peer, 200, "application/json", value.to_string().as_bytes())
            .map_err(|_| Error::new(0, "response_failed"));
    };
    if prepared.streaming_pcm() {
        if !engine.streaming_pcm() {
            return Err(Error::bad("unsupported_audio_format"));
        }
        return stream(engine, input, peer);
    }
    let limit = match kind {
        Kind::Canary => Duration::from_mins(2),
        Kind::QwenTts => Duration::from_mins(3),
    };
    let watchdog =
        Watchdog::start(peer, limit).map_err(|_| Error::new(503, "supervision_unavailable"))?;
    let result = engine.infer(input);
    drop(watchdog);
    match (kind, result) {
        (Kind::Canary, Ok(Output::Transcript(text)))
            if text.len() <= 32768 && !text.contains('\0') =>
        {
            let body = serde_json::json!({"text":text,"model":kind.model()}).to_string();
            if body.len() > 65536 {
                return Err(Error::new(502, "model_failure"));
            }
            send(peer, 200, "application/json", body.as_bytes())
        }
        (
            Kind::QwenTts,
            Ok(Output::Waveform {
                samples,
                sample_rate,
            }),
        ) => {
            return complete_wave(samples, sample_rate, |samples, header| {
                send_wave(peer, samples, header)
            });
        }
        _ => return Err(Error::new(502, "model_failure")),
    }
    .map_err(|_| Error::new(0, "response_failed"))
}

fn complete_wave<S: AsRef<[f32]>>(
    owner: S,
    sample_rate: u32,
    send: impl FnOnce(&[f32], &[u8; 44]) -> io::Result<()>,
) -> Result<(), Error> {
    let samples = owner.as_ref();
    let header = wave::header(samples, sample_rate)?;
    send(samples, &header).map_err(|_| Error::new(0, "response_failed"))
}

fn stream(
    engine: &mut (impl Engine + ?Sized),
    request: crate::Request<'_>,
    peer: &mut TcpStream,
) -> Result<(), Error> {
    let max_samples = wave::max_samples_for_rate(engine.sample_rate())
        .ok_or_else(|| Error::new(502, "invalid_audio_output"))?;
    let watchdog = Watchdog::start(peer, Duration::from_mins(3))
        .map_err(|_| Error::new(503, "supervision_unavailable"))?;
    write_before(
        peer,
        b"HTTP/1.1 200 Response\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",
        Instant::now() + WRITE,
    )
    .map_err(|_| Error::new(0, "response_failed"))?;
    let mut frame = PcmFrame::new();
    let mut total = 0_usize;
    let mut failed = false;
    let result = engine.infer_stream(request, &mut |samples| {
        if failed {
            return Err(io::Error::other("Invalid streaming speech audio."));
        }
        total =
            bonsai_audio::finite_sample_count(samples, total, max_samples).ok_or_else(|| {
                failed = true;
                io::Error::other("Invalid streaming speech audio.")
            })?;
        for chunk in samples.chunks(wave::PCM_SAMPLES) {
            if frame
                .encode(chunk)
                .and_then(|bytes| write_before(peer, bytes, Instant::now() + WRITE))
                .is_err()
            {
                failed = true;
                return Err(io::Error::other("Streaming speech response failed."));
            }
        }
        Ok(())
    });
    if result.is_err() || failed || total == 0 {
        // Headers already committed: omit the final chunk, so partial audible
        // output is never confused with a successful complete synthesis.
        return Err(Error::new(0, "model_failure"));
    }
    // Complete native output has been validated. Stop and join cancellation
    // before publishing success: the peer can close as soon as it sees this
    // terminal chunk, while an armed peek would interpret that EOF as cancel.
    // Final framing receives the same allowance as each streamed frame.
    drop(watchdog);
    write_before(peer, b"0\r\n\r\n", Instant::now() + WRITE)
        .map_err(|_| Error::new(0, "response_failed"))
}

fn receive<'a>(
    peer: &mut TcpStream,
    port: u16,
    key: &[u8; 64],
    kind: Kind,
    scratch: &'a mut Scratch,
) -> Result<Prepared<'a>, Error> {
    let until = Instant::now() + INTAKE;
    let Scratch { wire, samples } = scratch;
    wire.clear();
    wire.try_reserve_exact(MAX_HEAD)
        .map_err(|_| Error::new(503, "allocation_failed"))?;
    let mut header_end = HeaderEnd::default();
    let end = loop {
        if let Some(end) = header_end.find(wire) {
            break end;
        }
        if wire.len() >= MAX_HEAD {
            return Err(Error::new(431, "header_limit"));
        }
        let mut buffer = [0; 4096];
        let count = read(
            peer,
            &mut buffer[..(MAX_HEAD - wire.len()).min(4096)],
            until,
        )?;
        wire.extend_from_slice(&buffer[..count]);
    };
    let head = parse_head(&wire[..end], port, key, kind)?;
    let prefix = wire.len() - end;
    if prefix > head.length {
        return Err(Error::bad("invalid_framing"));
    }
    if head.health {
        return Ok(Prepared::Health);
    }
    body_buffer(wire, end, head.length)?;
    let mut filled = prefix;
    while filled < head.length {
        filled += read(peer, &mut wire[filled..], until)?;
    }
    match kind {
        Kind::Canary => {
            let samples = request::decode_transcription_audio(&head.media, wire, samples)?;
            // PCM has been converted into separate reusable storage. The input
            // bytes are no longer needed during potentially long inference.
            recycle_wire(wire);
            Ok(Prepared::Transcribe(samples))
        }
        Kind::QwenTts => {
            request::parse_synthesis_request(&head.media, wire).map(Prepared::Synthesize)
        }
    }
}

fn body_buffer(wire: &mut Vec<u8>, end: usize, length: usize) -> Result<(), Error> {
    // Reuse the authorized header allocation for the body, including coalesced
    // bytes. Large audio intake then retains one wire buffer, and reading into
    // its final slice avoids a second per-read staging copy.
    wire.copy_within(end.., 0);
    wire.truncate(wire.len() - end);
    wire.try_reserve_exact(length - wire.len())
        .map_err(|_| Error::new(503, "allocation_failed"))?;
    wire.resize(length, 0);
    Ok(())
}

fn read_with_deadline<R: Read + ?Sized>(
    reader: &mut R,
    set_timeout: &mut (impl FnMut(&mut R, Duration) -> io::Result<()> + ?Sized),
    buffer: &mut [u8],
    until: Instant,
) -> Result<usize, Error> {
    loop {
        let remaining = until
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or(Error::new(408, "intake_timeout"))?;
        set_timeout(reader, remaining).map_err(|_| Error::bad("read_failed"))?;
        match reader.read(buffer) {
            Ok(0) => return Err(Error::bad("incomplete_request")),
            Ok(count) if Instant::now() < until => return Ok(count),
            // The final socket read can return bytes after its absolute deadline.
            // Reject them here before a complete request can reach inference.
            Ok(_) => return Err(Error::new(408, "intake_timeout")),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(Error::new(408, "intake_timeout"));
            }
            Err(_) => return Err(Error::bad("read_failed")),
        }
    }
}

fn read(peer: &mut TcpStream, buffer: &mut [u8], until: Instant) -> Result<usize, Error> {
    read_with_deadline(
        peer,
        &mut |stream, timeout| stream.set_read_timeout(Some(timeout)),
        buffer,
        until,
    )
}

fn parse_head(bytes: &[u8], port: u16, key: &[u8; 64], kind: Kind) -> Result<Head, Error> {
    if memchr::memchr2_iter(b'\r', b'\n', bytes).any(|index| {
        (bytes[index] == b'\r' && bytes.get(index + 1) != Some(&b'\n'))
            || (bytes[index] == b'\n' && (index == 0 || bytes[index - 1] != b'\r'))
    }) {
        return Err(Error::bad("invalid_headers"));
    }
    let mut slots = [httparse::EMPTY_HEADER; 64];
    let mut parsed = httparse::Request::new(&mut slots);
    if parsed
        .parse(bytes)
        .map_err(|_| Error::bad("invalid_headers"))?
        != httparse::Status::Complete(bytes.len())
        || parsed.version != Some(1)
    {
        return Err(Error::bad("invalid_headers"));
    }
    for (index, header) in parsed.headers.iter().enumerate() {
        if header
            .value
            .iter()
            .any(|byte| (*byte < 32 && *byte != b'\t') || *byte == 127)
            || parsed.headers[..index]
                .iter()
                .any(|previous| previous.name.eq_ignore_ascii_case(header.name))
        {
            return Err(Error::bad("invalid_headers"));
        }
    }
    let authorized = header_value(parsed.headers, "authorization")
        .and_then(|value| value.strip_prefix(b"Bearer "))
        .is_some_and(|token| bool::from(token.ct_eq(key.as_slice())));
    if !authorized {
        return Err(Error::new(401, "unauthorized"));
    }
    let mut port_digits = NumBuffer::new();
    let port_bytes = port.format_into(&mut port_digits).as_bytes();
    let mut expected_host = [0_u8; 15];
    expected_host[..10].copy_from_slice(b"127.0.0.1:");
    expected_host[10..10 + port_bytes.len()].copy_from_slice(port_bytes);
    if header_value(parsed.headers, "host") != Some(&expected_host[..10 + port_bytes.len()]) {
        return Err(Error::bad("invalid_host"));
    }
    if parsed.headers.iter().any(|header| {
        [
            "transfer-encoding",
            "content-encoding",
            "expect",
            "trailer",
            "upgrade",
            "origin",
            "forwarded",
            "proxy-authorization",
            "proxy-connection",
        ]
        .iter()
        .any(|forbidden| header.name.eq_ignore_ascii_case(forbidden))
            || header
                .name
                .get(..12)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("x-forwarded-"))
    }) {
        return Err(Error::bad("unsupported_headers"));
    }
    if header_value(parsed.headers, "connection")
        .is_some_and(|value| !value.eq_ignore_ascii_case(b"close"))
    {
        return Err(Error::bad("unsupported_connection"));
    }
    let first_end = memchr::memmem::find(bytes, b"\r\n").ok_or(Error::bad("invalid_headers"))?;
    let first_line = &bytes[..first_end];
    let health = first_line == b"GET /health HTTP/1.1";
    let post_request_line: &[u8] = match kind {
        Kind::Canary => b"POST /v1/audio/transcriptions HTTP/1.1",
        Kind::QwenTts => b"POST /v1/audio/speech HTTP/1.1",
    };
    if !health && first_line != post_request_line {
        return Err(Error::new(404, "unsupported_route"));
    }
    let (length, media) = framing(parsed.headers, health, kind)?;
    Ok(Head {
        health,
        length,
        media,
    })
}

fn header_value<'a>(headers: &[httparse::Header<'a>], name: &str) -> Option<&'a [u8]> {
    headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value.trim_ascii())
}

fn framing(
    headers: &[httparse::Header<'_>],
    health: bool,
    kind: Kind,
) -> Result<(usize, String), Error> {
    let raw_length =
        header_value(headers, "content-length").unwrap_or(if health { b"0" } else { b"" });
    if health && raw_length != b"0" {
        return Err(Error::bad("invalid_framing"));
    }
    let length =
        if (1..=8).contains(&raw_length.len()) && raw_length.iter().all(u8::is_ascii_digit) {
            std::str::from_utf8(raw_length)
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
        } else {
            None
        }
        .ok_or(Error::new(413, "body_limit"))?;
    let maximum = match kind {
        Kind::Canary => 1024 * 1024,
        Kind::QwenTts => 65536,
    };
    if health && length != 0 {
        return Err(Error::bad("invalid_framing"));
    }
    if !health && !(1..=maximum).contains(&length) {
        return Err(Error::new(413, "body_limit"));
    }
    let media = std::str::from_utf8(header_value(headers, "content-type").unwrap_or_default())
        .map_err(|_| Error::new(415, "unsupported_media_type"))?
        .to_owned();
    if !health {
        request::validate_media(kind, &media)?;
    }
    Ok((length, media))
}

// One fixed payload buffer is retained across every native callback. Chunk
// framing occupies its spare edges, so each payload needs one write_all call.
const CHUNK_PREFIX: usize = 2 * size_of::<usize>() + 2;

struct PcmFrame {
    bytes: Box<[u8]>,
}

impl PcmFrame {
    fn new() -> Self {
        Self {
            bytes: vec![0; CHUNK_PREFIX + wave::PCM_BYTES + 2].into_boxed_slice(),
        }
    }

    fn encode(&mut self, samples: &[f32]) -> io::Result<&[u8]> {
        let length = wave::pcm_into(samples, &mut self.bytes[CHUNK_PREFIX..])?.len();
        self.bytes[CHUNK_PREFIX - 2..CHUNK_PREFIX].copy_from_slice(b"\r\n");
        let mut first = CHUNK_PREFIX - 2;
        let mut size = length;
        while size != 0 {
            first -= 1;
            self.bytes[first] = b"0123456789abcdef"[size & 0xf];
            size >>= 4;
        }
        let end = CHUNK_PREFIX + length;
        self.bytes[end..end + 2].copy_from_slice(b"\r\n");
        Ok(&self.bytes[first..end + 2])
    }
}

fn response_head(status: u16, media: &str, length: usize) -> String {
    format!(
        "HTTP/1.1 {status} Response\r\nContent-Type: {media}\r\nContent-Length: {length}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )
}

fn send_wave(peer: &mut TcpStream, samples: &[f32], header: &[u8; 44]) -> io::Result<()> {
    let until = Instant::now() + WRITE;
    let head = response_head(200, "audio/wav", header.len() + samples.len() * 2);
    write_before(peer, head.as_bytes(), until)?;
    write_before(peer, header, until)?;
    write_pcm(samples, |bytes| write_before(peer, bytes, until))
}

fn write_pcm(samples: &[f32], mut write: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
    let mut bytes = vec![0; wave::PCM_BYTES].into_boxed_slice();
    for samples in samples.chunks(wave::PCM_SAMPLES) {
        write(wave::pcm_into(samples, &mut bytes)?)?;
    }
    Ok(())
}

fn send(peer: &mut TcpStream, status: u16, media: &str, bytes: &[u8]) -> io::Result<()> {
    let until = Instant::now() + WRITE;
    let head = response_head(status, media, bytes.len());
    write_before(peer, head.as_bytes(), until)?;
    write_before(peer, bytes, until)
}

fn write_before_with_deadline<W: Write + ?Sized>(
    writer: &mut W,
    set_timeout: &mut (impl FnMut(&mut W, Duration) -> io::Result<()> + ?Sized),
    mut remaining: &[u8],
    until: Instant,
) -> io::Result<()> {
    let deadline_error = || io::Error::new(io::ErrorKind::TimedOut, "Speech response deadline");
    while !remaining.is_empty() {
        let timeout = until
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or_else(deadline_error)?;
        set_timeout(writer, timeout)?;
        let count = match writer.write(remaining) {
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "Speech response closed",
            ));
        }
        remaining = &remaining[count..];
        if remaining.is_empty() && Instant::now() >= until {
            return Err(deadline_error());
        }
    }
    Ok(())
}

fn write_before(peer: &mut TcpStream, remaining: &[u8], until: Instant) -> io::Result<()> {
    write_before_with_deadline(
        peer,
        &mut |stream, timeout| stream.set_write_timeout(Some(timeout)),
        remaining,
        until,
    )
}

#[cfg(test)]
mod intake_tests {
    use super::{
        Error, HeaderEnd, Kind, MAX_HEAD, RETAINED_INPUT_SAMPLES, RETAINED_WIRE_BYTES, Scratch,
        body_buffer, parse_head,
    };

    #[test]
    fn intake_scratch_reuses_small_requests_and_releases_large_uploads() {
        let mut scratch = Scratch {
            wire: vec![b'x'; MAX_HEAD],
            samples: vec![0.5; RETAINED_INPUT_SAMPLES],
        };
        let storage = scratch.wire.as_ptr();
        let sample_storage = scratch.samples.as_ptr();
        scratch.recycle();
        assert_eq!(scratch.wire.len(), 0);
        assert_eq!(scratch.samples.len(), 0);
        assert_eq!(scratch.wire.as_ptr(), storage);
        assert_eq!(scratch.samples.as_ptr(), sample_storage);
        scratch.wire.resize(RETAINED_WIRE_BYTES + 1, b'x');
        scratch.samples.resize(RETAINED_INPUT_SAMPLES + 1, 0.5);
        scratch.recycle();
        assert_eq!(scratch.wire.len(), 0);
        assert_eq!(scratch.wire.capacity(), 0);
        assert_eq!(scratch.samples.len(), 0);
        assert_eq!(scratch.samples.capacity(), 0);
    }

    #[test]
    fn fragmented_headers_scan_each_window_once_and_preserve_coalesced_audio() {
        let mut head = vec![b'x'; MAX_HEAD - 4];
        head.extend_from_slice(b"\r\n\r\n");
        for fragment in [1, 2, 3, 7, 4096, MAX_HEAD] {
            let mut scan = HeaderEnd::default();
            let mut received = Vec::new();
            for chunk in head.chunks(fragment) {
                received.extend_from_slice(chunk);
                let expected = (received.len() == head.len()).then_some(head.len());
                assert_eq!(scan.find(&received), expected);
            }
            assert_eq!(scan.comparisons, head.len() - 3);
        }
        for split in 1..=4 {
            let mut scan = HeaderEnd::default();
            assert_eq!(scan.find(&head[..head.len() - split]), None);
            let mut wire = head.clone();
            wire.extend_from_slice(b"\0\x80\xff\x7f\r\n\r\n");
            assert_eq!(scan.find(&wire), Some(head.len()));
            assert_eq!(&wire[head.len()..], b"\0\x80\xff\x7f\r\n\r\n");
            assert_eq!(scan.comparisons, head.len() - 3);
        }
    }

    #[test]
    fn fragmented_request_headers_keep_exact_limit_framing_and_coalesced_audio() -> Result<(), Error>
    {
        let key = [b'a'; 64];
        let mut head = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:1234\r\nAuthorization: Bearer {}\r\nContent-Length: 4\r\nContent-Type: multipart/form-data; boundary=a\r\nX-Padding: ",
            "a".repeat(64)
        )
        .into_bytes();
        head.resize(MAX_HEAD - 4, b'x');
        head.extend_from_slice(b"\r\n\r\n");
        for split in 1..=4 {
            let mut scan = HeaderEnd::default();
            assert_eq!(scan.find(&head[..MAX_HEAD - split]), None);
            let mut wire = head.clone();
            wire.extend_from_slice(b"\0\x80\xff\x7f");
            let storage = wire.as_ptr();
            let end = scan.find(&wire).ok_or(Error::bad("incomplete_request"))?;
            assert_eq!(end, MAX_HEAD);
            let parsed = parse_head(&wire[..end], 1234, &key, Kind::Canary)?;
            assert!(!parsed.health);
            assert_eq!(parsed.length, 4);
            assert_eq!(parsed.media, "multipart/form-data; boundary=a");
            body_buffer(&mut wire, end, parsed.length)?;
            assert_eq!(wire, b"\0\x80\xff\x7f");
            assert_eq!(wire.as_ptr(), storage);
        }
        Ok(())
    }

    #[test]
    fn memory_body_intake_reuses_headers_and_preserves_coalesced_audio() -> Result<(), Error> {
        let mut wire = Vec::with_capacity(MAX_HEAD);
        wire.extend_from_slice(b"headers\r\n\r\n\0\x80\xff\x7f");
        let storage = wire.as_ptr();
        let capacity = wire.capacity();
        body_buffer(&mut wire, 11, 12)?;
        assert_eq!(wire.as_ptr(), storage);
        assert_eq!(wire.capacity(), capacity);
        assert_eq!(&wire[..4], b"\0\x80\xff\x7f");
        assert_eq!(&wire[4..], &[0; 8]);

        body_buffer(&mut wire, 0, 1024 * 1024)?;
        assert_eq!(wire.len(), 1024 * 1024);
        assert_eq!(&wire[..4], b"\0\x80\xff\x7f");
        assert!(wire[4..].iter().all(|byte| *byte == 0));
        Ok(())
    }

    #[test]
    fn bearer_validation_rejects_mismatched_scheme_and_key() -> Result<(), Error> {
        let key = [b'a'; 64];
        let valid = format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:1234\r\nAuthorization: Bearer {}\r\n\r\n",
            "a".repeat(64)
        );
        assert!(parse_head(valid.as_bytes(), 1234, &key, Kind::QwenTts)?.health);

        for bad_auth in [
            "Basic ".to_owned() + &"a".repeat(64),
            "bearer ".to_owned() + &"a".repeat(64),
            "Bearer ".to_owned() + &"b".repeat(64),
            "Bearer ".to_owned() + &"a".repeat(63),
            "Bearer ".to_owned() + &"a".repeat(65),
        ] {
            let head = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:1234\r\nAuthorization: {bad_auth}\r\n\r\n"
            );
            assert_eq!(
                parse_head(head.as_bytes(), 1234, &key, Kind::QwenTts).err(),
                Some(Error::new(401, "unauthorized"))
            );
        }
        Ok(())
    }

    #[test]
    fn unsupported_content_type_rejects_before_reading_request_body() -> std::io::Result<()> {
        use std::io::Write as _;
        use std::net::{TcpListener, TcpStream};

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let mut client = TcpStream::connect(("127.0.0.1", port))?;
        let (mut peer, _) = listener.accept()?;
        let key = [b'k'; 64];
        // Advertise a body without sending any body bytes and keep the socket open:
        // receive() must reject with 415 immediately after headers, not wait for the body.
        let head = format!(
            "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: 4096\r\nContent-Type: text/plain\r\n\r\n",
            "k".repeat(64)
        );
        client.write_all(head.as_bytes())?;
        let mut scratch = Scratch::default();
        let err = super::receive(&mut peer, port, &key, Kind::QwenTts, &mut scratch).err();
        scratch.recycle();
        assert_eq!(err, Some(Error::new(415, "unsupported_media_type")));
        assert!(scratch.wire.is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod pcm_tests {
    use super::{Error, PcmFrame, complete_wave, wave, write_pcm};
    use std::{cell::Cell, io, rc::Rc};

    struct SampleOwner {
        samples: Vec<f32>,
        drops: Rc<Cell<usize>>,
        borrows: Rc<Cell<usize>>,
    }

    impl AsRef<[f32]> for SampleOwner {
        fn as_ref(&self) -> &[f32] {
            assert_eq!(self.drops.get(), 0);
            self.borrows.set(self.borrows.get() + 1);
            &self.samples
        }
    }

    impl Drop for SampleOwner {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn complete_waveform_borrows_original_storage_and_releases_on_validation_or_write_failure() {
        for case in 0..7 {
            let drops = Rc::new(Cell::new(0));
            let borrows = Rc::new(Cell::new(0));
            let samples = match case {
                1 => vec![0.0, f32::NAN],
                2 => vec![0.0, f32::INFINITY],
                3 => vec![],
                4 => vec![0.0; wave::MAX_SAMPLES + 1],
                _ => vec![-1.0, 0.0, 0.5, 1.0],
            };
            let storage = samples.as_ptr();
            let audio = SampleOwner {
                samples,
                drops: Rc::clone(&drops),
                borrows: Rc::clone(&borrows),
            };
            let sample_rate = if case == 5 { 16_000 } else { 24_000 };
            let mut writes = 0;
            let result = complete_wave(audio, sample_rate, |samples, header| {
                writes += 1;
                assert_eq!(drops.get(), 0, "Original sample owner was released early");
                assert_eq!(samples.as_ptr(), storage, "A full waveform copy was made");
                assert_eq!(&header[40..], &8_u32.to_le_bytes());
                if case == 6 {
                    return Err(io::Error::new(io::ErrorKind::BrokenPipe, "Closed fixture"));
                }
                let mut bytes = [0; 8];
                assert_eq!(
                    wave::pcm_into(samples, &mut bytes)?,
                    &[1, 128, 0, 0, 0, 64, 255, 127]
                );
                Ok(())
            });
            assert_eq!(borrows.get(), 1);
            assert_eq!(drops.get(), 1);
            assert_eq!(writes, usize::from(case == 0 || case == 6));
            assert_eq!(
                result,
                match case {
                    0 => Ok(()),
                    6 => Err(Error::new(0, "response_failed")),
                    _ => Err(Error::new(502, "invalid_audio_output")),
                }
            );
        }
    }

    #[test]
    fn complete_pcm_reuses_one_bounded_buffer_and_stops_on_write_failure() -> io::Result<()> {
        let samples = vec![0.5; wave::PCM_SAMPLES * 2 + 17];
        let mut first = None;
        let mut writes = 0;
        let mut total = 0;
        write_pcm(&samples, |bytes| {
            assert!(bytes.len() <= wave::PCM_BYTES);
            assert!(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|sample| *sample == [0, 64])
            );
            assert_eq!(*first.get_or_insert(bytes.as_ptr()), bytes.as_ptr());
            writes += 1;
            total += bytes.len();
            Ok(())
        })?;
        assert_eq!(writes, samples.len().div_ceil(wave::PCM_SAMPLES));
        assert_eq!(total, samples.len() * 2);
        assert_eq!(wave::PCM_BYTES, 32_768);
        let mut attempted = 0;
        let result = write_pcm(&samples, |_| {
            attempted += 1;
            if attempted == 2 {
                Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "Synthetic closed writer.",
                ))
            } else {
                Ok(())
            }
        });
        assert_eq!(
            result.err().map(|error| error.kind()),
            Some(io::ErrorKind::BrokenPipe)
        );
        assert_eq!(attempted, 2);
        Ok(())
    }

    #[test]
    fn streaming_pcm_reuses_one_frame_across_hex_boundaries_and_shorter_tails() -> io::Result<()> {
        let mut frame = PcmFrame::new();
        let storage = frame.bytes.as_ptr();
        let samples = vec![0.5; wave::PCM_SAMPLES];
        for count in [
            1,
            7,
            8,
            127,
            128,
            wave::PCM_SAMPLES - 1,
            wave::PCM_SAMPLES,
            1,
        ] {
            let encoded = frame.encode(&samples[..count])?;
            let prefix = format!("{:x}\r\n", count * 2);
            assert_eq!(&encoded[..prefix.len()], prefix.as_bytes());
            assert_eq!(&encoded[encoded.len() - 2..], b"\r\n");
            let body = &encoded[prefix.len()..encoded.len() - 2];
            assert_eq!(body.len(), count * 2);
            assert!(
                body.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|sample| *sample == [0, 64])
            );
            assert_eq!(frame.bytes.as_ptr(), storage);
        }
        Ok(())
    }

    #[test]
    fn read_and_write_before_retry_interrupted_and_respect_deadline() -> io::Result<()> {
        use std::{
            io::{Read, Write},
            time::{Duration, Instant},
        };

        struct InterruptedReader {
            eintr_left: usize,
            payload: &'static [u8],
        }
        impl Read for InterruptedReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.eintr_left > 0 {
                    self.eintr_left -= 1;
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                let n = buf.len().min(self.payload.len());
                buf[..n].copy_from_slice(&self.payload[..n]);
                Ok(n)
            }
        }

        struct InterruptedWriter {
            eintr_left: usize,
            written: Vec<u8>,
        }
        impl Write for InterruptedWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.eintr_left > 0 {
                    self.eintr_left -= 1;
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                let take = buf.len().min(2);
                self.written.extend_from_slice(&buf[..take]);
                Ok(take)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut reader = InterruptedReader {
            eintr_left: 3,
            payload: b"hello",
        };
        let mut buf = [0_u8; 8];
        let got = super::read_with_deadline(
            &mut reader,
            &mut |_, _| Ok(()),
            &mut buf,
            Instant::now() + Duration::from_secs(1),
        )
        .map_err(|_| io::Error::other("read_with_deadline failed"))?;
        assert_eq!(&buf[..got], b"hello");

        let mut writer = InterruptedWriter {
            eintr_left: 3,
            written: Vec::new(),
        };
        super::write_before_with_deadline(
            &mut writer,
            &mut |_, _| Ok(()),
            b"abcde",
            Instant::now() + Duration::from_secs(1),
        )?;
        assert_eq!(writer.written, b"abcde");

        let mut expired_reader = InterruptedReader {
            eintr_left: 1,
            payload: b"x",
        };
        let read_err = super::read_with_deadline(
            &mut expired_reader,
            &mut |_, _| Ok(()),
            &mut buf,
            Instant::now() - Duration::from_millis(1),
        )
        .err()
        .ok_or_else(|| io::Error::other("expected timeout error"))?;
        assert_eq!(read_err.status, 408);

        let mut expired_writer = InterruptedWriter {
            eintr_left: 1,
            written: Vec::new(),
        };
        let write_err = super::write_before_with_deadline(
            &mut expired_writer,
            &mut |_, _| Ok(()),
            b"x",
            Instant::now() - Duration::from_millis(1),
        )
        .err()
        .ok_or_else(|| io::Error::other("expected timeout error"))?;
        assert_eq!(write_err.kind(), io::ErrorKind::TimedOut);

        let zero_deadline = Instant::now();
        let mut reject_zero = |_: &mut InterruptedReader, timeout: Duration| {
            if timeout.is_zero() {
                Err(io::Error::from(io::ErrorKind::InvalidInput))
            } else {
                Ok(())
            }
        };
        let zero_read_err = super::read_with_deadline(
            &mut expired_reader,
            &mut reject_zero,
            &mut buf,
            zero_deadline,
        )
        .err()
        .ok_or_else(|| io::Error::other("expected timeout on zero duration"))?;
        assert_eq!(zero_read_err.status, 408);

        let mut reject_zero_write = |_: &mut InterruptedWriter, timeout: Duration| {
            if timeout.is_zero() {
                Err(io::Error::from(io::ErrorKind::InvalidInput))
            } else {
                Ok(())
            }
        };
        let zero_write_err = super::write_before_with_deadline(
            &mut expired_writer,
            &mut reject_zero_write,
            b"x",
            zero_deadline,
        )
        .err()
        .ok_or_else(|| io::Error::other("expected timeout on zero write duration"))?;
        assert_eq!(zero_write_err.kind(), io::ErrorKind::TimedOut);

        // Additional error branches for read_with_deadline and write_before_with_deadline.
        struct ScriptedIo {
            read_result: Option<io::Result<usize>>,
            write_result: Option<io::Result<usize>>,
        }
        impl Read for ScriptedIo {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                self.read_result
                    .take()
                    .unwrap_or_else(|| Err(io::Error::from(io::ErrorKind::Interrupted)))
            }
        }
        impl Write for ScriptedIo {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                self.write_result
                    .take()
                    .unwrap_or_else(|| Err(io::Error::from(io::ErrorKind::Interrupted)))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let future = Instant::now() + Duration::from_secs(1);
        let mut eof_io = ScriptedIo {
            read_result: Some(Ok(0)),
            write_result: None,
        };
        let eof_err = super::read_with_deadline(&mut eof_io, &mut |_, _| Ok(()), &mut buf, future)
            .err()
            .ok_or_else(|| io::Error::other("expected incomplete_request"))?;
        assert_eq!((eof_err.status, eof_err.code), (400, "incomplete_request"));

        let deadline = Instant::now() + Duration::from_millis(100);
        let mut late_io = ScriptedIo {
            read_result: Some(Ok(1)),
            write_result: None,
        };
        let late_err = super::read_with_deadline(
            &mut late_io,
            &mut |_, remaining| {
                std::thread::sleep(remaining);
                Ok(())
            },
            &mut buf,
            deadline,
        )
        .err()
        .ok_or_else(|| io::Error::other("accepted bytes after the intake deadline"))?;
        assert!(late_io.read_result.is_none());
        assert_eq!((late_err.status, late_err.code), (408, "intake_timeout"));

        let deadline = Instant::now() + Duration::from_millis(100);
        let mut late_io = ScriptedIo {
            read_result: None,
            write_result: Some(Ok(3)),
        };
        let late_err = super::write_before_with_deadline(
            &mut late_io,
            &mut |_, remaining| {
                std::thread::sleep(remaining);
                Ok(())
            },
            b"abc",
            deadline,
        )
        .err()
        .ok_or_else(|| io::Error::other("accepted a response write after its deadline"))?;
        assert!(late_io.write_result.is_none());
        assert_eq!(late_err.kind(), io::ErrorKind::TimedOut);

        for kind in [io::ErrorKind::TimedOut, io::ErrorKind::WouldBlock] {
            let mut to_io = ScriptedIo {
                read_result: Some(Err(io::Error::from(kind))),
                write_result: None,
            };
            let to_err =
                super::read_with_deadline(&mut to_io, &mut |_, _| Ok(()), &mut buf, future)
                    .err()
                    .ok_or_else(|| io::Error::other("expected intake_timeout"))?;
            assert_eq!((to_err.status, to_err.code), (408, "intake_timeout"));
        }

        let mut reset_io = ScriptedIo {
            read_result: Some(Err(io::Error::from(io::ErrorKind::ConnectionReset))),
            write_result: None,
        };
        let reset_err =
            super::read_with_deadline(&mut reset_io, &mut |_, _| Ok(()), &mut buf, future)
                .err()
                .ok_or_else(|| io::Error::other("expected read_failed"))?;
        assert_eq!((reset_err.status, reset_err.code), (400, "read_failed"));

        let mut timeout_err_io = ScriptedIo {
            read_result: None,
            write_result: Some(Err(io::Error::from(io::ErrorKind::BrokenPipe))),
        };
        let st_read_err = super::read_with_deadline(
            &mut timeout_err_io,
            &mut |_, _| Err(io::Error::other("set_timeout failed")),
            &mut buf,
            future,
        )
        .err()
        .ok_or_else(|| io::Error::other("expected set_timeout read_failed"))?;
        assert_eq!((st_read_err.status, st_read_err.code), (400, "read_failed"));

        let soon = Instant::now() + Duration::from_millis(1);
        let mut loop_eintr = ScriptedIo {
            read_result: None,
            write_result: None,
        };
        let eintr_read_err =
            super::read_with_deadline(&mut loop_eintr, &mut |_, _| Ok(()), &mut buf, soon)
                .err()
                .ok_or_else(|| io::Error::other("expected EINTR deadline timeout"))?;
        assert_eq!(
            (eintr_read_err.status, eintr_read_err.code),
            (408, "intake_timeout")
        );

        let mut zero_w = ScriptedIo {
            read_result: None,
            write_result: Some(Ok(0)),
        };
        assert_eq!(
            super::write_before_with_deadline(&mut zero_w, &mut |_, _| Ok(()), b"abc", future)
                .err()
                .map(|e| e.kind()),
            Some(io::ErrorKind::WriteZero)
        );
        let mut pipe_w = ScriptedIo {
            read_result: None,
            write_result: Some(Err(io::Error::from(io::ErrorKind::BrokenPipe))),
        };
        assert_eq!(
            super::write_before_with_deadline(&mut pipe_w, &mut |_, _| Ok(()), b"abc", future)
                .err()
                .map(|e| e.kind()),
            Some(io::ErrorKind::BrokenPipe)
        );
        assert_eq!(
            super::write_before_with_deadline(
                &mut timeout_err_io,
                &mut |_, _| Err(io::Error::new(io::ErrorKind::PermissionDenied, "denied")),
                b"abc",
                future,
            )
            .err()
            .map(|e| e.kind()),
            Some(io::ErrorKind::PermissionDenied)
        );
        // Empty slice returns Ok(()) even when deadline has already expired without calling write.
        super::write_before_with_deadline(
            &mut zero_w,
            &mut |_, _| Err(io::Error::other("must not set_timeout")),
            b"",
            Instant::now() - Duration::from_secs(1),
        )?;
        let soon_w = Instant::now() + Duration::from_millis(1);
        let mut loop_w_eintr = ScriptedIo {
            read_result: None,
            write_result: None,
        };
        assert_eq!(
            super::write_before_with_deadline(
                &mut loop_w_eintr,
                &mut |_, _| Ok(()),
                b"abc",
                soon_w
            )
            .err()
            .map(|e| e.kind()),
            Some(io::ErrorKind::TimedOut)
        );
        Ok(())
    }
}
