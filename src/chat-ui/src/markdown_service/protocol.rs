//! Fixed bounded framing, independent of the untrusted parser's output format.
use super::{Request, RequestKind, Ticket};
use bonsai_markdown_wire::{
    FrameKind, Header, MAX_MARKDOWN_RESPONSE_BYTES, MAX_RASTER_RESPONSE_BYTES, Writer,
};
use std::{
    io::{self, Read, Write},
    sync::mpsc::{Receiver, SyncSender},
};

pub(super) enum Event {
    Ready,
    Response(Ticket, Vec<u8>),
}

fn read_response(input: &mut (impl Read + ?Sized), limit: usize) -> io::Result<(Ticket, Vec<u8>)> {
    let header = Header::read(input)?;
    if header.kind != FrameKind::Response {
        return Err(io::Error::other("Invalid Markdown frame identity"));
    }
    let mut bytes = Vec::new();
    header.read_payload(input, limit, &mut bytes)?;
    Ok((Ticket(header.ticket), bytes))
}

pub(super) fn exchange(
    mut input: impl Write,
    mut output: impl Read,
    commands: &Receiver<Request>,
    events: &SyncSender<Event>,
) {
    let Ok((Ticket(0), ready)) = read_response(&mut output, 0) else {
        return;
    };
    if !ready.is_empty() || events.send(Event::Ready).is_err() {
        return;
    }
    let mut writer = Writer::default();
    while let Ok(request) = commands.recv() {
        let (wrote, max_output) = match &request.kind {
            RequestKind::Markdown { source, .. } => (
                writer.frame(
                    &mut input,
                    FrameKind::Markdown,
                    request.ticket.0,
                    source.as_bytes(),
                ),
                MAX_MARKDOWN_RESPONSE_BYTES,
            ),
            RequestKind::Rasterize {
                max_width,
                max_height,
                svg,
            } => (
                writer.raster_request(
                    &mut input,
                    request.ticket.0,
                    *max_width,
                    *max_height,
                    svg.as_bytes(),
                ),
                MAX_RASTER_RESPONSE_BYTES,
            ),
        };
        if wrote.is_err() {
            return;
        }
        let Ok((ticket, bytes)) = read_response(&mut output, max_output) else {
            return;
        };
        if ticket != request.ticket || events.send(Event::Response(ticket, bytes)).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::Cursor,
        sync::{Arc, mpsc},
    };

    const MARKDOWN_REQUEST_MAGIC: &[u8; 8] = b"BSMD0001";
    const RASTER_REQUEST_MAGIC: &[u8; 8] = b"BSMG0001";
    const RESPONSE_MAGIC: &[u8; 8] = b"BSMR0001";

    fn header(magic: &[u8; 8], ticket: u64, length: u32) -> Vec<u8> {
        let mut bytes = Vec::from(*magic);
        bytes.extend_from_slice(&ticket.to_le_bytes());
        bytes.extend_from_slice(&length.to_le_bytes());
        bytes
    }

    #[test]
    fn markdown_protocol_rejects_bad_identity_oversize_and_truncated_frames() {
        let bad = header(b"MALFORM!", 1, 0);
        assert!(read_response(&mut Cursor::new(bad), MAX_MARKDOWN_RESPONSE_BYTES).is_err());
        let request = header(MARKDOWN_REQUEST_MAGIC, 1, 0);
        assert!(read_response(&mut Cursor::new(request), MAX_MARKDOWN_RESPONSE_BYTES).is_err());
        let oversized = header(RESPONSE_MAGIC, 1, 2_097_153);
        let mut oversized = Cursor::new(oversized);
        assert!(read_response(&mut oversized, MAX_MARKDOWN_RESPONSE_BYTES).is_err());
        assert_eq!(oversized.position(), 20);
        let mut short = header(RESPONSE_MAGIC, 1, 2);
        short.push(7);
        assert!(
            read_response(&mut Cursor::new(short), MAX_MARKDOWN_RESPONSE_BYTES)
                .is_err_and(|error| error.kind() == io::ErrorKind::UnexpectedEof)
        );
    }

    #[test]
    fn markdown_protocol_binds_response_to_exact_request_without_parser_execution() -> io::Result<()>
    {
        let mut responses = header(RESPONSE_MAGIC, 0, 0);
        // A well-framed response for a different request must never be published.
        responses.extend_from_slice(&header(RESPONSE_MAGIC, 2, 1));
        responses.push(0);
        let (commands, receiver) = mpsc::sync_channel(1);
        commands
            .send(Request {
                ticket: Ticket(1),
                kind: RequestKind::Markdown {
                    source: Arc::from("界"),
                    decode: false,
                },
            })
            .map_err(io::Error::other)?;
        drop(commands);
        let (events, received) = mpsc::sync_channel(2);
        let mut requests = Vec::new();
        exchange(
            &mut requests,
            &mut Cursor::new(responses),
            &receiver,
            &events,
        );
        assert!(matches!(received.try_recv(), Ok(Event::Ready)));
        assert!(received.try_recv().is_err());
        let mut expected = header(MARKDOWN_REQUEST_MAGIC, 1, 3);
        expected.extend_from_slice("界".as_bytes());
        assert_eq!(requests, expected);
        Ok(())
    }

    #[test]
    fn markdown_protocol_frames_svg_raster_requests_and_large_responses() -> io::Result<()> {
        let payload = vec![0x5A_u8; MAX_MARKDOWN_RESPONSE_BYTES + 64];
        let payload_len = u32::try_from(payload.len()).map_err(io::Error::other)?;
        let mut responses = header(RESPONSE_MAGIC, 0, 0);
        responses.extend_from_slice(&header(RESPONSE_MAGIC, 7, payload_len));
        responses.extend_from_slice(&payload);
        let (commands, receiver) = mpsc::sync_channel(1);
        let svg = "<svg/>";
        commands
            .send(Request {
                ticket: Ticket(7),
                kind: RequestKind::Rasterize {
                    max_width: 512,
                    max_height: 256,
                    svg: Arc::from(svg),
                },
            })
            .map_err(io::Error::other)?;
        drop(commands);
        let (events, received) = mpsc::sync_channel(2);
        let mut requests = Vec::new();
        exchange(
            &mut requests,
            &mut Cursor::new(responses),
            &receiver,
            &events,
        );
        assert!(matches!(received.try_recv(), Ok(Event::Ready)));
        let Ok(Event::Response(ticket, body)) = received.try_recv() else {
            return Err(io::Error::other("Missing raster response"));
        };
        assert_eq!(ticket, Ticket(7));
        assert_eq!(body, payload);
        let mut expected = header(RASTER_REQUEST_MAGIC, 7, 8 + 6);
        expected.extend_from_slice(&512_u32.to_le_bytes());
        expected.extend_from_slice(&256_u32.to_le_bytes());
        expected.extend_from_slice(svg.as_bytes());
        assert_eq!(requests, expected);
        Ok(())
    }
}
