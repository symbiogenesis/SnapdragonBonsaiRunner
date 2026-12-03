//! Bounded workspace storage using legacy DPAPI blobs or an ordered sequence
//! of independently protected chunks. Keep the workspace schema independent.

use crate::scrub::ScrubbingBytes;
use bonsai_windows_credentials::{Sha256, protect_private_data, unprotect_private_data_zeroizing};
use std::io::{self, Read, Seek, Write};

const MAGIC: [u8; 8] = *b"BSCHAT02";
const CHUNK_BYTES: usize = 8 * 1024 * 1024;
const MAX_DPAPI_OVERHEAD: usize = 65_536;
pub(super) const MAX_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MAX_SEALED: usize = MAGIC.len()
    + 4
    + 4
    + 32
    + MAX_DPAPI_OVERHEAD
    + MAX_BYTES.div_ceil(CHUNK_BYTES) * (4 + MAX_DPAPI_OVERHEAD)
    + MAX_BYTES;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Invalid encrypted workspace.")
}

fn write_len(writer: &mut (impl Write + ?Sized), bytes: usize) -> io::Result<()> {
    writer.write_all(
        &u32::try_from(bytes)
            .map_err(io::Error::other)?
            .to_le_bytes(),
    )
}

fn read_len(reader: &mut (impl Read + ?Sized)) -> io::Result<usize> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    usize::try_from(u32::from_le_bytes(bytes)).map_err(io::Error::other)
}

fn zeroed(bytes: usize) -> io::Result<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(bytes)
        .map_err(|_| io::ErrorKind::OutOfMemory)?;
    buffer.resize(bytes, 0);
    Ok(buffer)
}

fn write_chunk(writer: &mut (impl Write + ?Sized), message: &[u8]) -> io::Result<()> {
    let sealed = protect_private_data(message)?;
    if sealed.len() > message.len() + MAX_DPAPI_OVERHEAD {
        return Err(invalid());
    }
    write_len(writer, sealed.len())?;
    writer.write_all(&sealed)
}

fn read_chunk(reader: &mut (impl Read + ?Sized), message: &mut [u8]) -> io::Result<()> {
    let sealed_len = read_len(reader)?;
    if !(1..=message.len() + MAX_DPAPI_OVERHEAD).contains(&sealed_len) {
        return Err(invalid());
    }
    let mut sealed = zeroed(sealed_len)?;
    reader.read_exact(&mut sealed)?;
    let plain = unprotect_private_data_zeroizing(&sealed)?;
    if plain.len() != message.len() {
        return Err(invalid());
    }
    message.copy_from_slice(&plain);
    Ok(())
}

pub(super) fn write(mut writer: impl Write, bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES {
        return Err(invalid());
    }
    // Keep small workspaces readable by older releases.
    if bytes.len() <= CHUNK_BYTES {
        return writer.write_all(&protect_private_data(bytes)?);
    }
    writer.write_all(&MAGIC)?;
    write_len(&mut writer, bytes.len())?;
    // The digest stays inside DPAPI. It binds chunk order and exact snapshot
    // contents, including against a mix of individually valid DPAPI chunks.
    write_chunk(&mut writer, &Sha256::digest_bytes(bytes)?)?;
    for chunk in bytes.chunks(CHUNK_BYTES) {
        write_chunk(&mut writer, chunk)?;
    }
    Ok(())
}

pub(super) fn read(mut reader: impl Read + Seek, sealed_size: u64) -> io::Result<ScrubbingBytes> {
    let sealed_size = usize::try_from(sealed_size).map_err(io::Error::other)?;
    if sealed_size > MAX_SEALED {
        return Err(invalid());
    }
    let mut magic = [0; MAGIC.len()];
    if sealed_size < MAGIC.len() || {
        reader.read_exact(&mut magic)?;
        magic != MAGIC
    } {
        reader.rewind()?;
        let limit = u64::try_from(CHUNK_BYTES + MAX_DPAPI_OVERHEAD).map_err(io::Error::other)?;
        let sealed = crate::bounded_file::read(reader, limit)?.ok_or_else(invalid)?;
        return bonsai_windows_credentials::unprotect_private_data(&sealed)
            .map(ScrubbingBytes::new);
    }
    let len = read_len(&mut reader)?;
    if len <= CHUNK_BYTES || len > MAX_BYTES || len >= sealed_size {
        return Err(invalid());
    }
    let mut digest = [0; 32];
    read_chunk(&mut reader, &mut digest)?;
    let mut plain = ScrubbingBytes::new(zeroed(len)?);
    let mut hash = Sha256::new()?;
    for chunk in plain.chunks_mut(CHUNK_BYTES) {
        read_chunk(&mut reader, chunk)?;
        hash.update(chunk)?;
    }
    if reader.read(&mut [0; 1])? != 0 || hash.finish()? != digest {
        return Err(invalid());
    }
    Ok(plain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_envelope_rejects_spliced_chunks_truncation_and_trailing_bytes() -> io::Result<()> {
        let mut first = vec![b'a'; CHUNK_BYTES + 1];
        let mut second = Vec::new();
        let mut original = Vec::new();
        write(&mut original, &first)?;
        first[CHUNK_BYTES] = b'b';
        write(&mut second, &first)?;

        let decode = |bytes: &[u8]| {
            read(
                io::Cursor::new(bytes),
                u64::try_from(bytes.len()).map_err(io::Error::other)?,
            )
        };
        assert_eq!(decode(&second)?.as_ref(), first);
        assert!(decode(&original[..original.len() - 1]).is_err());
        let mut appended = original.clone();
        appended.push(0);
        assert!(decode(&appended).is_err());

        let tail = |bytes: &[u8]| -> io::Result<usize> {
            let mut offset = MAGIC.len() + 4;
            for _ in 0..2 {
                offset += 4 + read_len(&mut &bytes[offset..])?;
            }
            Ok(offset)
        };
        let mut spliced = original[..tail(&original)?].to_vec();
        spliced.extend_from_slice(&second[tail(&second)?..]);
        assert!(decode(&spliced).is_err());

        original[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&original).is_err());
        Ok(())
    }
}
