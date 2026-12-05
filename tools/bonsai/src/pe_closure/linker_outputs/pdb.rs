//! Read only the MSF 7 PDB information stream's GUID and age.

use std::{
    fs,
    io::Seek as _,
    path::{Path, PathBuf},
};

use object::{Object as _, read::pe::PeFile64};

use crate::{
    Result, identity,
    pe_format::{ByteSource, SeekSource, extent, u32_at, usize_at},
};

use super::{Budget, LinkerArtifact, MAX_PDB_BYTES, open};

type Signature = ([u8; 16], u32);
const MSF7_MAGIC: &[u8; 32] = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0";

struct CodeView<'data> {
    name: &'data str,
    signature: Signature,
}

fn code_view<'data>(pe: &'data PeFile64<'_>) -> Result<Option<CodeView<'data>>> {
    let Some(record) = pe.pdb_info().map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    let name = std::str::from_utf8(record.path()).map_err(|_| "Invalid CodeView PDB name.")?;
    if name.len() <= 4
        || !name.ends_with(".pdb")
        || name.contains(['/', '\\', ':'])
        || name.chars().any(char::is_control)
    {
        return Err("CodeView must reference a PDB filename without a private path.".into());
    }
    Ok(Some(CodeView {
        name,
        signature: (record.guid(), record.age()),
    }))
}

pub(super) fn verify(
    pe: &PeFile64<'_>,
    pdb: Option<&LinkerArtifact>,
    budget: &Budget,
) -> Result<Option<Signature>> {
    match (code_view(pe)?, pdb) {
        (None, None) => Ok(None),
        (Some(code_view), Some(pdb)) => {
            let (_guard, file) = open(pdb, MAX_PDB_BYTES, || budget.checkpoint())?;
            let actual = signature(&mut SeekSource::new(file, pdb.bytes))?;
            if actual != code_view.signature {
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

fn cargo_release(image: &Path) -> Result<(&Path, &str)> {
    let release = image
        .parent()
        .filter(|path| path.file_name().is_some_and(|name| name == "release"))
        .ok_or("The Cargo executable must be an immediate release artifact.")?;
    let name = image
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(".exe"))
        .filter(|name| {
            !name.is_empty()
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        })
        .ok_or("Invalid Cargo release executable name.")?;
    Ok((release, name))
}

fn cargo_pdb_paths(release: &Path, image_name: &str, name: &str) -> Result<[PathBuf; 3]> {
    let crate_name = image_name.replace('-', "_");
    let stem = name
        .strip_suffix(".pdb")
        .ok_or("Invalid Cargo CodeView name.")?;
    let derives_from_image = |base: &str| {
        base.eq_ignore_ascii_case(&crate_name) || base.eq_ignore_ascii_case(image_name)
    };
    if !derives_from_image(stem)
        && !stem.rsplit_once('-').is_some_and(|(base, metadata)| {
            derives_from_image(base) && identity::is_lower_hex(metadata, 16)
        })
    {
        return Err("CodeView does not name a PDB for this Cargo executable.".into());
    }
    Ok([
        release.join(name),
        release.join(format!("{crate_name}.pdb")),
        release.join("deps").join(name),
    ])
}

pub(super) fn bind_cargo(
    image: &Path,
    pe: &PeFile64<'_>,
    checkpoint: &mut impl FnMut() -> Result<()>,
) -> Result<Option<LinkerArtifact>> {
    let (release, image_name) = cargo_release(image)?;
    let Some(code_view) = code_view(pe)? else {
        return Ok(None);
    };
    let paths = cargo_pdb_paths(release, image_name, code_view.name)?;
    Ok(Some(bind_cargo_pdb(
        paths,
        code_view.signature,
        checkpoint,
    )?))
}

fn bind_cargo_pdb(
    paths: [PathBuf; 3],
    expected: Signature,
    checkpoint: &mut impl FnMut() -> Result<()>,
) -> Result<LinkerArtifact> {
    let mut present = false;
    for path in paths {
        checkpoint()?;
        match fs::symlink_metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.to_string()),
            Ok(_) => present = true,
        }
        let file = bonsai_artifacts::open_locked_file(&path).map_err(|error| error.to_string())?;
        let bytes = file.metadata().map_err(|error| error.to_string())?.len();
        if bytes == 0 || bytes > MAX_PDB_BYTES {
            return Err("Cargo PDB exceeds its size bound or is empty.".into());
        }
        let mut source = SeekSource::new(&file, bytes);
        if signature(&mut source)? != expected {
            continue;
        }
        let mut reader = &file;
        reader.rewind().map_err(|error| error.to_string())?;
        let (_, sha256) =
            identity::hash_reader_checked(&mut reader, Some(bytes), None, checkpoint)?;
        return Ok(LinkerArtifact {
            path,
            bytes,
            sha256,
        });
    }
    Err(if present {
        "No Cargo PDB matches the executable's CodeView GUID and age."
    } else {
        "The executable's CodeView PDB is missing from the Cargo release output."
    }
    .into())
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

    fn fixture(guid: [u8; 16], age: u32) -> [u8; 512 * 5] {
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
            (2056, age),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes[2060..2076].copy_from_slice(&guid);
        bytes
    }

    #[test]
    fn reads_pdb_info_stream_and_rejects_missing_pages() -> Result<()> {
        let guid = [0x35; 16];
        let mut bytes = fixture(guid, 7);
        assert_eq!(signature(&mut bytes.as_slice())?, (guid, 7));
        bytes[1548..1552].copy_from_slice(&5_u32.to_le_bytes());
        assert!(signature(&mut bytes.as_slice()).is_err());
        Ok(())
    }

    #[test]
    fn binds_cargo_pdb_alias_and_rejects_stale_and_foreign_companions() -> Result<()> {
        let scratch = std::env::temp_dir().join(format!(
            "Bonsai-CargoPdb-{}",
            crate::startup_process::unique()
        ));
        let release = scratch.join("aarch64-pc-windows-msvc").join("release");
        let deps = release.join("deps");
        fs::create_dir_all(&deps).map_err(|error| error.to_string())?;
        let test = (|| -> Result<()> {
            let image = release.join("bonsai-broker.exe");
            let name = "bonsai_broker-0123456789abcdef.pdb";
            let (directory, image_name) = cargo_release(&image)?;
            let paths = || cargo_pdb_paths(directory, image_name, name);
            let checkpoint = &mut || Ok(());
            assert!(cargo_pdb_paths(directory, image_name, "unrelated.pdb").is_err());
            assert!(cargo_pdb_paths(directory, image_name, "../bonsai_broker.pdb").is_err());
            assert!(cargo_release(&deps.join("bonsai-broker.exe")).is_err());

            let guid = [0x35; 16];
            let actual = fixture(guid, 7);
            let stale = fixture(guid, 8);
            let alias = release.join("bonsai_broker.pdb");
            fs::write(&alias, stale).map_err(|error| error.to_string())?;
            assert!(bind_cargo_pdb(paths()?, (guid, 7), checkpoint).is_err());
            fs::write(deps.join(name), actual).map_err(|error| error.to_string())?;
            let internal = bind_cargo_pdb(paths()?, (guid, 7), checkpoint)?;
            assert_eq!(internal.path, deps.join(name));
            assert_eq!(internal.sha256, identity::sha256(&actual));
            fs::remove_file(deps.join(name)).map_err(|error| error.to_string())?;
            fs::write(&alias, actual).map_err(|error| error.to_string())?;
            let uplifted = bind_cargo_pdb(paths()?, (guid, 7), checkpoint)?;
            assert_eq!(uplifted.path, alias);
            assert_eq!(uplifted.bytes, 2560);
            Ok(())
        })();
        fs::remove_dir_all(&scratch).map_err(|error| error.to_string())?;
        test
    }
}
