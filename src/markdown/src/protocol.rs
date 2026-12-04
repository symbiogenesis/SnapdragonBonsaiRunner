//! Fixed binary framing for the persistent offline parser and SVG rasterizer worker.
use bonsai_markdown_wire::{
    FrameKind, Header, MAX_MARKDOWN_BYTES, MAX_MARKDOWN_RESPONSE_BYTES, MAX_RASTER_REQUEST_BYTES,
    MAX_RASTER_RESPONSE_BYTES, RASTER_REQUEST_PREFIX_BYTES, SCRATCH_LIMIT_BYTES, Writer,
};
use std::io::{self, Read, Write};

enum RequestKind<'a> {
    Markdown(&'a str),
    Rasterize {
        max_width: u32,
        max_height: u32,
        svg: &'a str,
    },
}

fn read_frame<'a>(
    input: &mut (impl Read + ?Sized),
    scratch: &'a mut Vec<u8>,
) -> io::Result<(u64, RequestKind<'a>)> {
    let header = Header::read(input)?;
    let limit = match header.kind {
        FrameKind::Markdown => MAX_MARKDOWN_BYTES,
        FrameKind::Raster => MAX_RASTER_REQUEST_BYTES,
        FrameKind::Response => return Err(io::Error::other("Invalid Markdown frame identity")),
    };
    if header.ticket == 0 {
        return Err(io::Error::other("Invalid Markdown request identity"));
    }
    if header.kind == FrameKind::Raster && header.payload_bytes < RASTER_REQUEST_PREFIX_BYTES {
        return Err(io::Error::other("Oversized Markdown frame"));
    }
    header.read_payload(input, limit, scratch)?;
    if header.kind == FrameKind::Markdown {
        let source = std::str::from_utf8(scratch).map_err(io::Error::other)?;
        Ok((header.ticket, RequestKind::Markdown(source)))
    } else {
        let Some((dimensions, svg_bytes)) =
            scratch.split_first_chunk::<RASTER_REQUEST_PREFIX_BYTES>()
        else {
            return Err(io::Error::other("Invalid SVG raster frame"));
        };
        let Some((width_bytes, rest)) = dimensions.split_first_chunk::<4>() else {
            return Err(io::Error::other("Invalid SVG raster frame"));
        };
        let Some((height_bytes, _)) = rest.split_first_chunk::<4>() else {
            return Err(io::Error::other("Invalid SVG raster frame"));
        };
        let max_width = u32::from_le_bytes(*width_bytes);
        let max_height = u32::from_le_bytes(*height_bytes);
        let svg = std::str::from_utf8(svg_bytes).map_err(io::Error::other)?;
        Ok((
            header.ticket,
            RequestKind::Rasterize {
                max_width,
                max_height,
                svg,
            },
        ))
    }
}

/// Serves bounded binary Markdown and SVG raster frames until input, output or parsing fails.
///
/// The caller must establish native containment and own its pipes and lifetime
/// before invoking this function. A zero-ticket empty response announces ready;
/// each nonzero request receives exactly one matching response and a flush.
///
/// # Errors
/// Rejects invalid identity, zero request tickets, oversized or truncated frames,
/// invalid UTF-8, oversized results and failed pipe reads, writes or flushes.
pub fn serve(
    input: &mut (impl Read + ?Sized),
    output: &mut (impl Write + ?Sized),
) -> io::Result<()> {
    let mut read_scratch = Vec::new();
    let mut writer = Writer::default();
    writer.frame(output, FrameKind::Response, 0, &[])?;
    loop {
        let (ticket, request) = read_frame(input, &mut read_scratch)?;
        match request {
            RequestKind::Markdown(source) => {
                let rendered = super::parse(source);
                if rendered.len() > MAX_MARKDOWN_RESPONSE_BYTES {
                    return Err(io::Error::other("Oversized Markdown result"));
                }
                writer.frame(output, FrameKind::Response, ticket, &rendered)?;
            }
            RequestKind::Rasterize {
                max_width,
                max_height,
                svg,
            } => {
                let raster = super::svg::rasterize(svg, max_width, max_height);
                if raster.len() > MAX_RASTER_RESPONSE_BYTES {
                    return Err(io::Error::other("Oversized SVG raster result"));
                }
                writer.frame(output, FrameKind::Response, ticket, &raster)?;
            }
        }
        read_scratch.clear();
        if read_scratch.capacity() > SCRATCH_LIMIT_BYTES {
            read_scratch.shrink_to(SCRATCH_LIMIT_BYTES);
        }
    }
}
