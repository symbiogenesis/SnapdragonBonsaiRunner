//! Hardened little-endian slice readers and PE32+ ARM64 layout primitives.

use std::io::{self, Read, Seek, SeekFrom};
use std::mem::offset_of;

use object::pe::{
    IMAGE_DELAYLOAD_RVA_BASED, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXPORT,
    IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_ARM64,
    IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE, IMAGE_NUMBEROF_DIRECTORY_ENTRIES,
    IMAGE_SUBSYSTEM_WINDOWS_GUI, ImageDataDirectory, ImageDelayloadDescriptor, ImageDosHeader,
    ImageExportDirectory, ImageFileHeader, ImageImportDescriptor, ImageNtHeaders64,
    ImageOptionalHeader64, ImageSectionHeader,
};
use object::{LittleEndian as LE, U16, U32, pod};

pub(crate) const MACHINE_ARM64: u16 = IMAGE_FILE_MACHINE_ARM64.0;
const MAX_SECTIONS: usize = 96;
const MAX_DIRECTORIES: usize = IMAGE_NUMBEROF_DIRECTORY_ENTRIES;
pub(crate) const DATA_DIR_EXPORT: usize = IMAGE_DIRECTORY_ENTRY_EXPORT;
const DOS_HEADER_SIZE: usize = size_of::<ImageDosHeader>();
const NT_FILE_HEADER_SIZE: usize = size_of::<U32<LE>>() + size_of::<ImageFileHeader>();
const OPTIONAL64_SIZE: usize = size_of::<ImageOptionalHeader64>();
const DATA_DIRECTORY_SIZE: usize = size_of::<ImageDataDirectory>();
const SECTION_HEADER_SIZE: usize = size_of::<ImageSectionHeader>();
const IMPORT_DESCRIPTOR_SIZE: usize = size_of::<ImageImportDescriptor>();
const DELAYLOAD_DESCRIPTOR_SIZE: usize = size_of::<ImageDelayloadDescriptor>();
pub(crate) const EXPORT_DIRECTORY_SIZE: usize = size_of::<ImageExportDirectory>();

pub(crate) fn extent<'a>(data: &'a [u8], offset: usize, size: usize) -> crate::Result<&'a [u8]> {
    let end = offset.checked_add(size).ok_or("Binary extent overflow.")?;
    data.get(offset..end)
        .ok_or_else(|| "Binary extent outside retained input.".into())
}

fn array_at<const N: usize>(data: &[u8], offset: usize) -> crate::Result<[u8; N]> {
    extent(data, offset, N)?
        .try_into()
        .map_err(|_| "Binary extent outside retained input.".into())
}

pub(crate) fn u16_at(data: &[u8], offset: usize) -> crate::Result<u16> {
    Ok(u16::from_le_bytes(array_at(data, offset)?))
}

pub(crate) fn u32_at(data: &[u8], offset: usize) -> crate::Result<u32> {
    Ok(u32::from_le_bytes(array_at(data, offset)?))
}

pub(crate) fn u64_at(data: &[u8], offset: usize) -> crate::Result<u64> {
    Ok(u64::from_le_bytes(array_at(data, offset)?))
}

pub(crate) fn i16_at(data: &[u8], offset: usize) -> crate::Result<i16> {
    Ok(i16::from_le_bytes(array_at(data, offset)?))
}

pub(crate) fn i32_at(data: &[u8], offset: usize) -> crate::Result<i32> {
    Ok(i32::from_le_bytes(array_at(data, offset)?))
}

pub(crate) fn usize_at(data: &[u8], offset: usize) -> crate::Result<usize> {
    usize::try_from(u32_at(data, offset)?).map_err(|error| error.to_string())
}

pub(crate) fn c_bytes<'a>(data: &'a [u8], max_len: usize, error: &str) -> crate::Result<&'a [u8]> {
    let end = data
        .iter()
        .take(max_len.saturating_add(1))
        .position(|byte| *byte == 0)
        .ok_or(error)?;
    Ok(&data[..end])
}

/// Bounds-checked sequential little-endian slice reader.
pub(crate) struct LeCursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> LeCursor<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    pub(crate) const fn position(&self) -> usize {
        self.position
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.position >= self.bytes.len()
    }

    pub(crate) fn take(&mut self, size: usize) -> crate::Result<&'a [u8]> {
        let slice = extent(self.bytes, self.position, size)?;
        self.position += size;
        Ok(slice)
    }

    pub(crate) fn read_array<const N: usize>(&mut self) -> crate::Result<[u8; N]> {
        self.take(N)?
            .try_into()
            .map_err(|_| "Binary extent outside retained input.".into())
    }

    pub(crate) fn read_u8(&mut self) -> crate::Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }
}

#[derive(Debug)]
pub(crate) enum PeProbeError {
    DosRead(io::Error),
    DosSignature,
    Offset,
    Io(io::Error),
    PeSignature,
}

pub(crate) fn parse_dos_pe_offset(
    dos: &[u8; DOS_HEADER_SIZE],
    length: u64,
    min_pe_bytes: u64,
) -> Result<u64, PeProbeError> {
    let Ok((header, _)) = pod::from_bytes::<ImageDosHeader>(dos) else {
        return Err(PeProbeError::DosSignature);
    };
    if header.e_magic.get(LE) != IMAGE_DOS_SIGNATURE {
        return Err(PeProbeError::DosSignature);
    }
    let offset = u64::from(header.e_lfanew.get(LE));
    let min_offset = u64::try_from(DOS_HEADER_SIZE).unwrap_or(u64::MAX);
    if offset < min_offset
        || offset
            .checked_add(min_pe_bytes)
            .is_none_or(|end| end > length)
    {
        return Err(PeProbeError::Offset);
    }
    Ok(offset)
}

pub(crate) fn read_pe_machine(
    reader: &mut (impl Read + Seek + ?Sized),
    length: u64,
) -> Result<u16, PeProbeError> {
    let mut dos = [0; DOS_HEADER_SIZE];
    reader.read_exact(&mut dos).map_err(PeProbeError::DosRead)?;
    let offset = parse_dos_pe_offset(
        &dos,
        length,
        u64::try_from(NT_FILE_HEADER_SIZE).unwrap_or(u64::MAX),
    )?;
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(PeProbeError::Io)?;
    let mut pe = [0; size_of::<U32<LE>>() + size_of::<U16<LE>>()];
    reader.read_exact(&mut pe).map_err(PeProbeError::Io)?;
    let Ok((signature, tail)) = pod::from_bytes::<U32<LE>>(&pe) else {
        return Err(PeProbeError::PeSignature);
    };
    if signature.get(LE) != IMAGE_NT_SIGNATURE {
        return Err(PeProbeError::PeSignature);
    }
    let Ok((machine, _)) = pod::from_bytes::<U16<LE>>(tail) else {
        return Err(PeProbeError::PeSignature);
    };
    Ok(machine.get(LE))
}

#[cfg(test)]
mod machine_tests;

pub(crate) fn require_arm64_gui_subsystem(
    reader: &mut (impl Read + Seek + ?Sized),
) -> crate::Result<()> {
    const MIN_GUI_OPTIONAL_SIZE: usize =
        offset_of!(ImageOptionalHeader64, subsystem) + size_of::<U16<LE>>();
    const GUI_HEADER_READ_LEN: usize = NT_FILE_HEADER_SIZE + MIN_GUI_OPTIONAL_SIZE;

    reader.rewind().map_err(|error| error.to_string())?;
    let mut dos_buf = [0; DOS_HEADER_SIZE];
    reader
        .read_exact(&mut dos_buf)
        .map_err(|error| error.to_string())?;
    let (dos, _) =
        pod::from_bytes::<ImageDosHeader>(&dos_buf).map_err(|()| "Invalid launcher DOS header.")?;
    let offset = u64::from(dos.e_lfanew.get(LE));
    let min_offset = u64::try_from(DOS_HEADER_SIZE).unwrap_or(u64::MAX);
    if dos.e_magic.get(LE) != IMAGE_DOS_SIGNATURE || offset < min_offset {
        return Err("Invalid launcher DOS header.".into());
    }
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|error| error.to_string())?;
    let mut pe = [0; GUI_HEADER_READ_LEN];
    reader
        .read_exact(&mut pe)
        .map_err(|error| error.to_string())?;
    let mut nt_buf = [0; size_of::<ImageNtHeaders64>()];
    nt_buf[..pe.len()].copy_from_slice(&pe);
    let (nt, _) = pod::from_bytes::<ImageNtHeaders64>(&nt_buf)
        .map_err(|()| "Bundling requires the Windows GUI-subsystem bonsai-launcher image.")?;
    if nt.signature.get(LE) != IMAGE_NT_SIGNATURE
        || nt.file_header.machine.get(LE) != IMAGE_FILE_MACHINE_ARM64
        || usize::from(nt.file_header.size_of_optional_header.get(LE)) < MIN_GUI_OPTIONAL_SIZE
        || nt.optional_header.magic.get(LE) != IMAGE_NT_OPTIONAL_HDR64_MAGIC
        || nt.optional_header.subsystem.get(LE) != IMAGE_SUBSYSTEM_WINDOWS_GUI
    {
        return Err("Bundling requires the Windows GUI-subsystem bonsai-launcher image.".into());
    }
    Ok(())
}

pub(crate) trait ByteSource {
    fn byte_len(&self) -> u64;
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> crate::Result<()>;
}

impl ByteSource for &[u8] {
    fn byte_len(&self) -> u64 {
        u64::try_from(self.len()).unwrap_or(u64::MAX)
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> crate::Result<()> {
        let start = usize::try_from(offset).map_err(|_| "PE extent outside file")?;
        dst.copy_from_slice(extent(self, start, dst.len())?);
        Ok(())
    }
}

pub(crate) struct SeekSource<R> {
    reader: R,
    length: u64,
}

impl<R> SeekSource<R> {
    pub(crate) const fn new(reader: R, length: u64) -> Self {
        Self { reader, length }
    }
}

impl<R: Read + Seek> ByteSource for SeekSource<R> {
    fn byte_len(&self) -> u64 {
        self.length
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> crate::Result<()> {
        let size = u64::try_from(dst.len()).map_err(|_| "PE extent outside file")?;
        if offset.checked_add(size).is_none_or(|end| end > self.length) {
            return Err("PE extent outside file".into());
        }
        self.reader
            .seek(SeekFrom::Start(offset))
            .map_err(|error| error.to_string())?;
        self.reader
            .read_exact(dst)
            .map_err(|error| error.to_string())
    }
}

pub(crate) struct PePolicy {
    pub(crate) min_directories: usize,
    pub(crate) max_directories: usize,
    pub(crate) max_optional_size: usize,
    pub(crate) require_size_of_headers: bool,
    pub(crate) validate_section_layout: bool,
}

impl PePolicy {
    pub(crate) const STATIC_AUDIT: Self = Self {
        min_directories: 14,
        max_directories: MAX_DIRECTORIES,
        max_optional_size: 4096,
        require_size_of_headers: false,
        validate_section_layout: false,
    };

    pub(crate) const PORTABLE: Self = Self {
        min_directories: 0,
        max_directories: MAX_DIRECTORIES,
        max_optional_size: 4096,
        require_size_of_headers: true,
        validate_section_layout: true,
    };
}

pub(crate) struct PeSection {
    name: [u8; 8],
    pub(crate) virtual_size: u64,
    pub(crate) virtual_address: u64,
    pub(crate) raw_size: usize,
    pub(crate) raw_offset: u64,
}

impl PeSection {
    pub(crate) fn name_bytes(&self) -> &[u8] {
        let end = self
            .name
            .iter()
            .rposition(|byte| *byte != 0)
            .map_or(0, |index| index + 1);
        &self.name[..end]
    }
}

pub(crate) struct ExportDirectory {
    pub(crate) base: u32,
    pub(crate) number_of_functions: usize,
    pub(crate) number_of_names: usize,
    pub(crate) address_of_functions: u32,
    pub(crate) address_of_names: u32,
    pub(crate) address_of_name_ordinals: u32,
}

pub(crate) fn parse_export_directory(data: &[u8]) -> crate::Result<ExportDirectory> {
    let (directory, _) = pod::from_bytes::<ImageExportDirectory>(data)
        .map_err(|()| "Invalid PE export directory extent")?;
    Ok(ExportDirectory {
        base: directory.base.get(LE),
        number_of_functions: usize::try_from(directory.number_of_functions.get(LE))
            .map_err(|error| error.to_string())?,
        number_of_names: usize::try_from(directory.number_of_names.get(LE))
            .map_err(|error| error.to_string())?,
        address_of_functions: directory.address_of_functions.get(LE),
        address_of_names: directory.address_of_names.get(LE),
        address_of_name_ordinals: directory.address_of_name_ordinals.get(LE),
    })
}

pub(crate) struct ImportDescriptor {
    pub(crate) attributes: u32,
    pub(crate) timestamp: u32,
    pub(crate) name_raw: u32,
    pub(crate) ilt_rva: u32,
    pub(crate) iat_rva: u32,
}

pub(crate) struct PeLayout {
    pub(crate) base_address: u64,
    pub(crate) headers_size: u32,
    directories: [(u32, u32); MAX_DIRECTORIES],
    sections: Vec<PeSection>,
}

fn sections_overlap(a: &PeSection, b: &PeSection) -> bool {
    let ranges = |start: u64, size: u64, other_start: u64, other_size: u64| {
        size > 0
            && other_size > 0
            && start < other_start.saturating_add(other_size)
            && other_start < start.saturating_add(size)
    };
    let a_mapped = a
        .virtual_size
        .max(u64::try_from(a.raw_size).unwrap_or(u64::MAX));
    let b_mapped = b
        .virtual_size
        .max(u64::try_from(b.raw_size).unwrap_or(u64::MAX));
    let a_raw = u64::try_from(a.raw_size).unwrap_or(u64::MAX);
    let b_raw = u64::try_from(b.raw_size).unwrap_or(u64::MAX);
    ranges(a.virtual_address, a_mapped, b.virtual_address, b_mapped)
        || ranges(a.raw_offset, a_raw, b.raw_offset, b_raw)
}

impl PeLayout {
    pub(crate) fn parse(
        source: &mut (impl ByteSource + ?Sized),
        policy: &PePolicy,
    ) -> crate::Result<Self> {
        let total = source.byte_len();
        let mut dos = [0_u8; DOS_HEADER_SIZE];
        source.read_exact_at(0, &mut dos)?;
        let pe_offset = parse_dos_pe_offset(
            &dos,
            total,
            u64::try_from(NT_FILE_HEADER_SIZE).unwrap_or(u64::MAX),
        )
        .map_err(|error| match error {
            PeProbeError::DosSignature => "Missing DOS signature",
            _ => "PE extent outside file",
        })?;

        let mut coff = [0_u8; NT_FILE_HEADER_SIZE];
        source.read_exact_at(pe_offset, &mut coff)?;
        let (signature, coff_tail) =
            pod::from_bytes::<U32<LE>>(&coff).map_err(|()| "Expected native ARM64 PE")?;
        let (file_header, _) = pod::from_bytes::<ImageFileHeader>(coff_tail)
            .map_err(|()| "Expected native ARM64 PE")?;
        if signature.get(LE) != IMAGE_NT_SIGNATURE
            || file_header.machine.get(LE) != IMAGE_FILE_MACHINE_ARM64
        {
            return Err("Expected native ARM64 PE".into());
        }
        let section_count = usize::from(file_header.number_of_sections.get(LE));
        let optional_size = usize::from(file_header.size_of_optional_header.get(LE));
        if section_count > MAX_SECTIONS {
            return Err("Too many PE sections".into());
        }
        let mut optional_buf = [0_u8; 4096];
        let max_optional_size = policy.max_optional_size.min(optional_buf.len());
        if optional_size < OPTIONAL64_SIZE || optional_size > max_optional_size {
            return Err("Truncated PE32+ optional header".into());
        }

        let optional_offset = pe_offset
            .checked_add(u64::try_from(NT_FILE_HEADER_SIZE).unwrap_or(u64::MAX))
            .ok_or("PE extent outside file")?;
        let optional = &mut optional_buf[..optional_size];
        source.read_exact_at(optional_offset, optional)?;
        let (optional_header, directory_bytes) = pod::from_bytes::<ImageOptionalHeader64>(optional)
            .map_err(|()| "Truncated PE32+ optional header")?;
        if optional_header.magic.get(LE) != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err("Expected PE32+".into());
        }
        let base_address = optional_header.image_base.get(LE);
        let headers_size = optional_header.size_of_headers.get(LE);
        let directory_count = usize::try_from(optional_header.number_of_rva_and_sizes.get(LE))
            .map_err(|error| error.to_string())?;
        let max_directories =
            (directory_bytes.len() / DATA_DIRECTORY_SIZE).min(policy.max_directories);
        if !(policy.min_directories..=max_directories).contains(&directory_count) {
            return Err("PE directory count exceeds optional header or omits import tables".into());
        }
        let (raw_directories, _) =
            pod::slice_from_bytes::<ImageDataDirectory>(directory_bytes, directory_count).map_err(
                |()| "PE directory count exceeds optional header or omits import tables",
            )?;
        let mut directories = [(0_u32, 0_u32); MAX_DIRECTORIES];
        for (slot, directory) in directories.iter_mut().zip(raw_directories) {
            *slot = (directory.virtual_address.get(LE), directory.size.get(LE));
        }

        let sections_offset = optional_offset
            .checked_add(u64::try_from(optional_size).unwrap_or(u64::MAX))
            .ok_or("PE extent outside file")?;
        let sections_bytes = section_count * SECTION_HEADER_SIZE;
        let sections_end = sections_offset
            .checked_add(u64::try_from(sections_bytes).unwrap_or(u64::MAX))
            .ok_or("PE extent outside file")?;
        if policy.require_size_of_headers
            && (u64::from(headers_size) < sections_end || u64::from(headers_size) > total)
        {
            return Err("PE headers extent outside file".into());
        }

        let mut sections_buf = [0_u8; MAX_SECTIONS * SECTION_HEADER_SIZE];
        let sections_raw = &mut sections_buf[..sections_bytes];
        source.read_exact_at(sections_offset, sections_raw)?;
        let (raw_sections, _) =
            pod::slice_from_bytes::<ImageSectionHeader>(sections_raw, section_count)
                .map_err(|()| "PE extent outside file")?;
        let mut sections = Vec::with_capacity(section_count);
        for raw in raw_sections {
            let virtual_size_u32 = raw.virtual_size.get(LE);
            let virtual_address_u32 = raw.virtual_address.get(LE);
            let raw_size_u32 = raw.size_of_raw_data.get(LE);
            let raw_offset_u32 = raw.pointer_to_raw_data.get(LE);

            if u64::from(raw_offset_u32)
                .checked_add(u64::from(raw_size_u32))
                .is_none_or(|end| end > total)
            {
                return Err("PE extent outside file".into());
            }
            let entry = PeSection {
                name: raw.name,
                virtual_size: u64::from(virtual_size_u32),
                virtual_address: u64::from(virtual_address_u32),
                raw_size: usize::try_from(raw_size_u32).map_err(|error| error.to_string())?,
                raw_offset: u64::from(raw_offset_u32),
            };
            if policy.validate_section_layout {
                let mapped_size = virtual_size_u32.max(raw_size_u32);
                if virtual_address_u32.checked_add(mapped_size).is_none()
                    || (mapped_size > 0 && virtual_address_u32 < headers_size)
                    || sections.iter().any(|other| sections_overlap(&entry, other))
                {
                    return Err("PE sections overlap or exceed address bounds".into());
                }
            }
            sections.push(entry);
        }

        Ok(Self {
            base_address,
            headers_size,
            directories,
            sections,
        })
    }

    pub(crate) fn directory(&self, index: usize) -> (u32, u32) {
        self.directories.get(index).copied().unwrap_or((0, 0))
    }

    pub(crate) fn sections(&self) -> &[PeSection] {
        &self.sections
    }

    pub(crate) fn map_rva(
        &self,
        rva: u64,
        size: usize,
        allow_header_rvas: bool,
    ) -> crate::Result<(u64, usize)> {
        if allow_header_rvas && rva < u64::from(self.headers_size) {
            let available = u64::from(self.headers_size) - rva;
            if u64::try_from(size).map_err(|error| error.to_string())? <= available {
                return Ok((
                    rva,
                    usize::try_from(available).map_err(|error| error.to_string())?,
                ));
            }
            return Err("PE RVA extent outside raw section".into());
        }
        for section in &self.sections {
            let raw_size = u64::try_from(section.raw_size).map_err(|error| error.to_string())?;
            if rva >= section.virtual_address
                && rva < section.virtual_address + section.virtual_size.max(raw_size)
            {
                let delta = usize::try_from(rva - section.virtual_address)
                    .map_err(|error| error.to_string())?;
                if delta > section.raw_size || size > section.raw_size - delta {
                    return Err("PE RVA extent outside raw section".into());
                }
                let offset = section
                    .raw_offset
                    .checked_add(u64::try_from(delta).map_err(|error| error.to_string())?)
                    .ok_or("PE extent outside file")?;
                return Ok((offset, section.raw_size - delta));
            }
        }
        Err("Unmapped PE RVA".into())
    }

    pub(crate) fn resolve_import_name_rva(
        &self,
        delayed: bool,
        attributes: u32,
        name_raw: u32,
        strict_delay_attributes: bool,
    ) -> crate::Result<u64> {
        let mut rva = u64::from(name_raw);
        if delayed {
            if strict_delay_attributes && attributes & !IMAGE_DELAYLOAD_RVA_BASED != 0 {
                return Err("Unsupported delay-import descriptor attributes".into());
            }
            if attributes & IMAGE_DELAYLOAD_RVA_BASED == 0 {
                rva = rva
                    .checked_sub(self.base_address)
                    .ok_or("Unmapped PE RVA")?;
            }
        }
        Ok(rva)
    }

    pub(crate) fn read_c_bytes_at<'a>(
        &self,
        source: &mut (impl ByteSource + ?Sized),
        rva: u64,
        allow_header_rvas: bool,
        scratch: &'a mut [u8],
        error: &str,
    ) -> crate::Result<&'a [u8]> {
        if rva == 0 {
            return Err("Unmapped PE RVA".into());
        }
        let (offset, available) = self.map_rva(rva, 1, allow_header_rvas)?;
        let count = available.min(scratch.len());
        source.read_exact_at(offset, &mut scratch[..count])?;
        let end = scratch[..count]
            .iter()
            .position(|byte| *byte == 0)
            .filter(|end| *end > 0)
            .ok_or(error)?;
        Ok(&scratch[..end])
    }

    pub(crate) fn visit_import_descriptors<S: ByteSource, E: From<String>>(
        &self,
        source: &mut S,
        delayed: bool,
        max_import_bytes: usize,
        max_descriptors: usize,
        allow_header_rvas: bool,
        mut visitor: impl FnMut(&mut S, ImportDescriptor) -> Result<(), E>,
    ) -> Result<(), E> {
        let directory_index = if delayed {
            IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT
        } else {
            IMAGE_DIRECTORY_ENTRY_IMPORT
        };
        let (rva, size_u32) = self.directory(directory_index);
        let size = usize::try_from(size_u32).map_err(|error| error.to_string())?;
        if rva == 0 && size == 0 {
            return Ok(());
        }
        let width = if delayed {
            DELAYLOAD_DESCRIPTOR_SIZE
        } else {
            IMPORT_DESCRIPTOR_SIZE
        };
        if rva == 0 || !(width..=max_import_bytes).contains(&size) {
            return Err(String::from("Invalid import directory extent").into());
        }
        let (start, _) = self.map_rva(u64::from(rva), size, allow_header_rvas)?;
        let mut record = [0_u8; DELAYLOAD_DESCRIPTOR_SIZE];
        for index in 0..(size / width).min(max_descriptors) {
            let offset = start
                .checked_add(u64::try_from(index * width).map_err(|error| error.to_string())?)
                .ok_or_else(|| String::from("PE extent outside file"))?;
            source.read_exact_at(offset, &mut record[..width])?;
            let descriptor = if delayed {
                let (raw, _) = pod::from_bytes::<ImageDelayloadDescriptor>(&record[..width])
                    .map_err(|()| String::from("Invalid import directory extent"))?;
                if raw.is_null() {
                    return Ok(());
                }
                ImportDescriptor {
                    attributes: raw.attributes.get(LE),
                    timestamp: 0,
                    name_raw: raw.dll_name_rva.get(LE),
                    iat_rva: raw.import_address_table_rva.get(LE),
                    ilt_rva: raw.import_name_table_rva.get(LE),
                }
            } else {
                let (raw, _) = pod::from_bytes::<ImageImportDescriptor>(&record[..width])
                    .map_err(|()| String::from("Invalid import directory extent"))?;
                if raw.is_null() {
                    return Ok(());
                }
                ImportDescriptor {
                    attributes: 0,
                    ilt_rva: raw.original_first_thunk.get(LE),
                    timestamp: raw.time_date_stamp.get(LE),
                    name_raw: raw.name.get(LE),
                    iat_rva: raw.first_thunk.get(LE),
                }
            };
            visitor(source, descriptor)?;
        }
        Err(String::from("Unterminated import directory").into())
    }
}
