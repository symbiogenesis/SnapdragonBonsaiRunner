//! Read only the MSF 7 PDB information stream's GUID and age.

use object::{Object as _, read::pe::PeFile64};

use crate::{
    Result,
    pe_format::{ByteSource, SeekSource, extent, u32_at, usize_at},
};

use super::{Artifact, Budget, MAX_PDB_BYTES, open};

type Signature = ([u8; 16], u32);
const MSF7_MAGIC: &[u8; 32] = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0";

pub(super) fn verify(
    pe: &PeFile64<'_>,
    pdb: Option<&Artifact>,
    budget: &Budget,
) -> Result<Option<Signature>> {
    let code_view = pe.pdb_info().map_err(|error| error.to_string())?;
    match (code_view, pdb) {
        (None, None) => Ok(None),
        (Some(code_view), Some(pdb)) => {
            let path =
                std::str::from_utf8(code_view.path()).map_err(|_| "Invalid CodeView PDB name.")?;
            if path.len() <= 4
                || !path.ends_with(".pdb")
                || path.contains(['/', '\\', ':'])
                || path.chars().any(char::is_control)
            {
                return Err(
                    "CodeView must reference a PDB filename without a private path.".into(),
                );
            }
            let (_guard, file) = open(pdb, MAX_PDB_BYTES, budget)?;
            let actual = signature(&mut SeekSource::new(file, pdb.bytes))?;
            if actual != (code_view.guid(), code_view.age()) {
                return Err(
                    "PDB GUID or age does not match the linker output's CodeView record.".into(),
                );
            }
            Ok(Some(actual))
        }
        _ => {
            Err("Supply a bound PDB if and only if the executable has a CodeView reference.".into())
        }
    }
}

fn signature(source: &mut impl ByteSource) -> Result<Signature> {
    let mut header = [0_u8; 56];
    source.read_exact_at(0, &mut header)?;
    let block_bytes = usize_at(&header, 32)?;
    let block_stride = u64::from(u32_at(&header, 32)?);
    let block_count = u32_at(&header, 40)?;
    let directory_bytes = usize_at(&header, 44)?;
    let directory_map = u32_at(&header, 52)?;
    if !header.starts_with(MSF7_MAGIC)
        || !block_bytes.is_power_of_two()
        || !(512..=8192).contains(&block_bytes)
        || block_stride * u64::from(block_count) != source.byte_len()
        || !(12..=1024 * 1024).contains(&directory_bytes)
        || directory_bytes.div_ceil(block_bytes) > block_bytes / 4
    {
        return Err("Unsupported MSF 7 PDB block layout.".into());
    }
    let block_start = |block| -> Result<u64> {
        if block == 0 || block >= block_count {
            return Err("PDB stream block outside the MSF file.".into());
        }
        Ok(u64::from(block) * block_stride)
    };
    let mut directory = vec![0; directory_bytes];
    let mut map = vec![0; directory_bytes.div_ceil(block_bytes) * 4];
    source.read_exact_at(block_start(directory_map)?, &mut map)?;
    for (index, chunk) in directory.chunks_mut(block_bytes).enumerate() {
        let block = u32_at(&map, index * 4)?;
        source.read_exact_at(block_start(block)?, chunk)?;
    }
    let streams = usize_at(&directory, 0)?;
    if streams < 2
        || streams > directory_bytes / 4 - 1
        || usize_at(&directory, 8)? < 28
        || u32_at(&directory, 8)? == u32::MAX
    {
        return Err("Missing MSF 7 PDB information stream.".into());
    }
    let stream_zero = u32_at(&directory, 4)?;
    let stream_zero_blocks = if stream_zero == u32::MAX {
        0
    } else {
        usize_at(&directory, 4)?.div_ceil(block_bytes)
    };
    let info_block = u32_at(&directory, (1 + streams + stream_zero_blocks) * 4)?;
    let mut info = [0_u8; 28];
    source.read_exact_at(block_start(info_block)?, &mut info)?;
    let age = u32_at(&info, 8)?;
    let guid = extent(&info, 12, 16)?
        .try_into()
        .map_err(|_| "Invalid PDB GUID extent.")?;
    if age == 0 || guid == [0; 16] {
        return Err("Empty PDB GUID or age.".into());
    }
    Ok((guid, age))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_pdb_info_stream_and_rejects_missing_pages() -> Result<()> {
        let mut bytes = [0_u8; 512 * 5];
        bytes[..32].copy_from_slice(MSF7_MAGIC);
        for (offset, word) in [
            (32, 512_u32),
            (40, 5),
            (44, 16),
            (52, 2),
            (1024, 3),
            (1536, 2),
            (1540, u32::MAX),
            (1544, 28),
            (1548, 4),
            (2056, 7),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        let guid = [0x35; 16];
        bytes[2060..2076].copy_from_slice(&guid);
        assert_eq!(signature(&mut bytes.as_slice())?, (guid, 7));
        bytes[1548..1552].copy_from_slice(&5_u32.to_le_bytes());
        assert!(signature(&mut bytes.as_slice()).is_err());
        Ok(())
    }
}
