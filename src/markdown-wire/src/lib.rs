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
/// Single inline object in the text mapped to a typeset formula.
pub const MATH_OBJECT: &str = "\u{fffc}";
/// Mapping tags following the two byte ranges. 0 and 1 remain normalized and verbatim text.
pub const MATH_INLINE: u8 = 2;
/// Display equation on its own line.
pub const MATH_DISPLAY: u8 = 3;
/// Coverage masks use a fixed resolution independent of the user's reading size.
pub const MATH_PIXELS_PER_EM: u16 = 40;
/// Maximum accepted coverage mask width.
pub const MAX_MATH_WIDTH: u16 = 2048;
/// Maximum accepted coverage mask height.
pub const MAX_MATH_HEIGHT: u16 = 640;
/// Total single-channel coverage bytes per Markdown response.
pub const MAX_MATH_PIXELS: usize = 384 * 1024;
/// Maximum equations per Markdown response.
pub const MAX_EQUATIONS: usize = 48;
/// Identity of a single-text Markdown response payload.
pub const MARKDOWN_TEXT_MAGIC: &[u8; 4] = b"BMD1";
/// Identity of a segmented text/image Markdown response payload.
pub const MARKDOWN_SEGMENTED_MAGIC: &[u8; 4] = b"BMD2";
/// `BMD2` segment tag for a general formatted text run.
pub const SEGMENT_TEXT: u8 = 0;
/// `BMD2` segment tag for an extracted standalone SVG image block.
pub const SEGMENT_IMAGE: u8 = 1;
/// `BMD2` segment tag for a standalone syntax-highlighted code block.
pub const SEGMENT_CODE_BLOCK: u8 = 2;
/// `BMD2` segment tag for a standalone blockquote block.
pub const SEGMENT_BLOCK_QUOTE: u8 = 3;
/// Maximum number of segments admitted in a `BMD2` document.
pub const MAX_SEGMENTS: usize = 512;
/// Maximum byte length of a sanitized code-block language tag.
pub const MAX_LANGUAGE_BYTES: usize = 32;
/// Bit shift of the 3-bit [`SyntaxToken`] class inside `StyleSpan` flags.
pub const STYLE_SYNTAX_SHIFT: u8 = 5;
/// Bit mask of the 3-bit [`SyntaxToken`] class inside `StyleSpan` flags.
pub const STYLE_SYNTAX_MASK: u8 = 0b1110_0000;

/// Bounded syntax token classes emitted by the offline parser for code blocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SyntaxToken {
    /// Unclassified identifier, operator, punctuation, or whitespace.
    #[default]
    Plain = 0,
    /// Language keyword or directive.
    Keyword = 1,
    /// String, character, or template literal.
    String = 2,
    /// Line or block comment.
    Comment = 3,
    /// Numeric literal or language constant (`true`, `false`, `null`, `None`).
    Number = 4,
    /// Type name, primitive type, or object/config key.
    Type = 5,
    /// Function, method, cmdlet, or tag name.
    Function = 6,
    /// Attribute, macro, decorator, preprocessor directive, or variable sigil.
    Attribute = 7,
}

impl SyntaxToken {
    /// Encode the token class into its 3-bit wire value (`0..=7`).
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Plain => 0,
            Self::Keyword => 1,
            Self::String => 2,
            Self::Comment => 3,
            Self::Number => 4,
            Self::Type => 5,
            Self::Function => 6,
            Self::Attribute => 7,
        }
    }

    /// Decode a 3-bit wire value (`0..=7`) into a [`SyntaxToken`].
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Plain),
            1 => Some(Self::Keyword),
            2 => Some(Self::String),
            3 => Some(Self::Comment),
            4 => Some(Self::Number),
            5 => Some(Self::Type),
            6 => Some(Self::Function),
            7 => Some(Self::Attribute),
            _ => None,
        }
    }
}

/// Returns whether `byte` is permitted in a sanitized code-block language tag.
#[must_use]
pub const fn is_valid_language_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'+' | b'#' | b'.')
}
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
