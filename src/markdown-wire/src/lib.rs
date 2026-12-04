//! Fixed transport framing for the offline worker, independent of parsing and result validation.
#![forbid(unsafe_code)]

use std::io::{self, Read, Write};

const MARKDOWN_MAGIC: &[u8; 8] = b"BSMD0001";
const RASTER_MAGIC: &[u8; 8] = b"BSMG0001";
const RESPONSE_MAGIC: &[u8; 8] = b"BSMR0001";
const HEADER_BYTES: usize = 20;

/// Maximum Markdown request source size in bytes.
pub const MAX_MARKDOWN_BYTES: usize = 256 * 1024;
/// Maximum SVG source size in bytes.
pub const MAX_SVG_BYTES: usize = 256 * 1024;
/// Maximum bytes in a Markdown response payload.
pub const MAX_MARKDOWN_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Identity of a single-text Markdown response payload.
pub const MARKDOWN_TEXT_MAGIC: &[u8; 4] = b"BMD1";
/// Identity of a segmented text/image Markdown response payload.
pub const MARKDOWN_SEGMENTED_MAGIC: &[u8; 4] = b"BMD2";
/// Byte length of the two little-endian `u32` raster request dimensions.
pub const RASTER_REQUEST_PREFIX_BYTES: usize = 8;
/// Maximum bytes in a raster request, including the dimensions.
pub const MAX_RASTER_REQUEST_BYTES: usize = RASTER_REQUEST_PREFIX_BYTES + MAX_SVG_BYTES;
/// Maximum rasterized edge length in pixels.
pub const MAX_RASTER_DIMENSION: u32 = 2_560;
/// Maximum rasterized pixel count.
pub const MAX_RASTER_PIXELS: usize = 4_194_304;
/// Identity of a premultiplied RGBA8 raster response payload.
pub const BITMAP_MAGIC: &[u8; 4] = b"BMG1";
/// Byte length of the bitmap header, including status and dimensions.
pub const BITMAP_HEADER_BYTES: usize = 13;
/// Maximum bytes in a raster response, including the bitmap header.
pub const MAX_RASTER_RESPONSE_BYTES: usize = BITMAP_HEADER_BYTES + MAX_RASTER_PIXELS * 4;
/// Payload threshold for reusable frame buffers.
pub const SCRATCH_LIMIT_BYTES: usize = 64 * 1024;

/// Message kinds identified by the transport header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameKind {
    /// Markdown source request.
    Markdown,
    /// SVG rasterization request with two dimensions before the source.
    Raster,
    /// A readiness handshake or the response to a request.
    Response,
}

impl FrameKind {
    const fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::Markdown => MARKDOWN_MAGIC,
            Self::Raster => RASTER_MAGIC,
            Self::Response => RESPONSE_MAGIC,
        }
    }
}

/// Decoded transport header, before any payload allocation or role-specific checks.
pub struct Header {
    /// Wire message kind.
    pub kind: FrameKind,
    /// Request/response correlation identifier. Ticket zero is reserved for readiness.
    pub ticket: u64,
    /// Declared payload length in bytes.
    pub payload_bytes: usize,
}

impl Header {
    /// Read one header and validate its transport identity.
    ///
    /// # Errors
    /// Fails on incomplete input, unknown message kind or an unrepresentable length.
    pub fn read(input: &mut (impl Read + ?Sized)) -> io::Result<Self> {
        let mut header = [0; HEADER_BYTES];
        input.read_exact(&mut header)?;
        let (magic, rest) = header
            .split_first_chunk::<8>()
            .ok_or_else(invalid_identity)?;
        let kind = match magic {
            MARKDOWN_MAGIC => FrameKind::Markdown,
            RASTER_MAGIC => FrameKind::Raster,
            RESPONSE_MAGIC => FrameKind::Response,
            _ => return Err(invalid_identity()),
        };
        let (ticket, length) = rest.split_first_chunk::<8>().ok_or_else(invalid_identity)?;
        let length = <[u8; 4]>::try_from(length).map_err(io::Error::other)?;
        Ok(Self {
            kind,
            ticket: u64::from_le_bytes(*ticket),
            payload_bytes: usize::try_from(u32::from_le_bytes(length)).map_err(io::Error::other)?,
        })
    }

    /// Read the declared payload into reusable storage after enforcing the caller's bound.
    ///
    /// # Errors
    /// Fails before allocating an oversized payload or if input ends early.
    pub fn read_payload(
        &self,
        input: &mut (impl Read + ?Sized),
        limit: usize,
        payload: &mut Vec<u8>,
    ) -> io::Result<()> {
        if self.payload_bytes > limit {
            return Err(io::Error::other("Oversized Markdown frame"));
        }
        payload.clear();
        payload.resize(self.payload_bytes, 0);
        input.read_exact(payload)
    }
}

fn invalid_identity() -> io::Error {
    io::Error::other("Invalid Markdown frame identity")
}

/// Reuses a bounded buffer for small writes and streams large payloads directly.
#[derive(Default)]
pub struct Writer {
    scratch: Vec<u8>,
}

impl Writer {
    /// Write a Markdown request or response packet and flush the transport.
    ///
    /// # Errors
    /// Fails on a payload too long for the length field or on an output error.
    pub fn frame(
        &mut self,
        output: &mut (impl Write + ?Sized),
        kind: FrameKind,
        ticket: u64,
        payload: &[u8],
    ) -> io::Result<()> {
        self.write(output, kind, ticket, &[], payload)
    }

    /// Write a raster request with dimensions followed by SVG source, then flush.
    ///
    /// # Errors
    /// Fails on a payload too long for the length field or on an output error.
    pub fn raster_request(
        &mut self,
        output: &mut (impl Write + ?Sized),
        ticket: u64,
        max_width: u32,
        max_height: u32,
        svg: &[u8],
    ) -> io::Result<()> {
        let mut dimensions = [0; RASTER_REQUEST_PREFIX_BYTES];
        dimensions[..4].copy_from_slice(&max_width.to_le_bytes());
        dimensions[4..].copy_from_slice(&max_height.to_le_bytes());
        self.write(output, FrameKind::Raster, ticket, &dimensions, svg)
    }

    fn write(
        &mut self,
        output: &mut (impl Write + ?Sized),
        kind: FrameKind,
        ticket: u64,
        prefix: &[u8],
        payload: &[u8],
    ) -> io::Result<()> {
        let payload_bytes = prefix
            .len()
            .checked_add(payload.len())
            .ok_or_else(|| io::Error::other("Oversized Markdown frame"))?;
        let length = u32::try_from(payload_bytes).map_err(io::Error::other)?;
        let mut header = [0; HEADER_BYTES + RASTER_REQUEST_PREFIX_BYTES];
        let header = &mut header[..HEADER_BYTES + prefix.len()];
        header[..8].copy_from_slice(kind.magic());
        header[8..16].copy_from_slice(&ticket.to_le_bytes());
        header[16..20].copy_from_slice(&length.to_le_bytes());
        header[HEADER_BYTES..].copy_from_slice(prefix);
        if payload_bytes > SCRATCH_LIMIT_BYTES {
            if self.scratch.capacity() > HEADER_BYTES + SCRATCH_LIMIT_BYTES {
                self.scratch.shrink_to(HEADER_BYTES + SCRATCH_LIMIT_BYTES);
            }
            output.write_all(header)?;
            output.write_all(payload)?;
        } else {
            self.scratch.clear();
            self.scratch.reserve(HEADER_BYTES + payload_bytes);
            self.scratch.extend_from_slice(header);
            self.scratch.extend_from_slice(payload);
            output.write_all(&self.scratch)?;
        }
        output.flush()
    }
}
