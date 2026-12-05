//! Compare actual Runner ARM64 linker outputs without loading either image.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read as _, Seek as _},
    time::Instant,
};

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use object::{
    LittleEndian as LE, pe,
    read::pe::{
        PeFile64, ResourceDirectory, ResourceDirectoryEntryData, ResourceDirectoryTable,
        ResourceNameOrId,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    Budget, Image, ImportSymbol, LinkerArtifact, LinkerOutput, bind_cargo_linker_output, mapped,
    visit_import_symbols,
};
use crate::{
    Result,
    pe_format::{PeLayout, PePolicy, extent, u32_at, u64_at, usize_at},
};

mod pdb;

const MAX_IMAGE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_PDB_BYTES: u64 = 512 * 1024 * 1024;
const MAX_UNWIND_RECORDS: usize = 1_048_576;
const MAX_RESOURCE_ENTRIES: usize = 4096;
const MAX_RESOURCE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    BindCargoLinkerOutput {
        image: LinkerArtifact,
    },
    CompareLinkerOutputs {
        baseline: LinkerOutput,
        candidate: LinkerOutput,
    },
}

fn open(
    artifact: &LinkerArtifact,
    limit: u64,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<(VerifiedFile, File)> {
    if artifact.bytes == 0 || artifact.bytes > limit {
        return Err("Linker comparison input exceeds its size bound or is empty.".into());
    }
    let guard = VerifiedFile::verify_with(&artifact.path, artifact.bytes, &artifact.sha256, || {
        checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| error.to_string())?;
    let mut file = guard
        .file()
        .ok_or("Missing verified linker comparison file.")?
        .try_clone()
        .map_err(|error| error.to_string())?;
    file.rewind().map_err(|error| error.to_string())?;
    Ok((guard, file))
}

fn bytes_at(image: &Image, rva: u32, size: usize) -> Result<&[u8]> {
    let (offset, _) = mapped(image, u64::from(rva), size)?;
    extent(&image.data, offset, size)
}

fn directory(image: &Image, index: usize) -> Result<Option<&[u8]>> {
    let (rva, size) = image.layout.directory(index);
    match (rva, size) {
        (0, 0) => Ok(None),
        (0, _) | (_, 0) => Err("Incomplete PE directory extent.".into()),
        _ => bytes_at(
            image,
            rva,
            usize::try_from(size).map_err(|error| error.to_string())?,
        )
        .map(Some),
    }
}

fn arm64_unwind(image: &Image, budget: &Budget) -> Result<usize> {
    let (table_rva, _) = image.layout.directory(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION);
    let table = directory(image, pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION)?
        .ok_or("ARM64 executable has no exception directory.")?;
    let (records, tail) = table.as_chunks::<8>();
    if records.is_empty() || records.len() > MAX_UNWIND_RECORDS || !tail.is_empty() {
        return Err("Invalid ARM64 exception directory extent.".into());
    }
    let mut previous = 0;
    for chunk in records.chunks(4096) {
        budget.checkpoint()?;
        for record in chunk {
            let start = u32_at(record, 0)?;
            if start == 0 || !start.is_multiple_of(4) || start < previous {
                return Err("Invalid or unsorted ARM64 exception record start.".into());
            }
            bytes_at(image, start, 4)?;
            previous = start;
            let unwind = u32_at(record, 4)?;
            match unwind & 3 {
                0 if unwind != 0 => {
                    bytes_at(image, unwind, 4)?;
                }
                1 | 2 if unwind & 0x1ffc != 0 => (),
                3 if (unwind & !3).checked_sub(table_rva).is_some_and(|offset| {
                    offset.is_multiple_of(8)
                        && usize::try_from(offset).is_ok_and(|offset| offset < table.len())
                }) =>
                {
                    ()
                }
                _ => return Err("Invalid ARM64 exception record unwind data.".into()),
            }
        }
    }
    Ok(records.len())
}

fn load_config(image: &Image) -> Result<Option<(bool, u32)>> {
    let Some(config) = directory(image, pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)? else {
        return Ok(None);
    };
    let size = usize_at(config, 0)?;
    let config = extent(config, 0, size)?;
    let cookie = u64_at(
        config,
        std::mem::offset_of!(pe::ImageLoadConfigDirectory64, security_cookie),
    );
    let guard_flags = u32_at(
        config,
        std::mem::offset_of!(pe::ImageLoadConfigDirectory64, guard_flags),
    );
    Ok(Some((
        cookie.is_ok_and(|pointer| pointer != 0),
        guard_flags.unwrap_or_default(),
    )))
}

type Resources = BTreeMap<Vec<String>, (u32, String)>;

struct ResourceLimit {
    entries: usize,
    bytes: usize,
}

fn resource_table(
    image: &Image,
    directory: ResourceDirectory<'_>,
    table: ResourceDirectoryTable<'_>,
    path: &mut Vec<String>,
    remaining: &mut ResourceLimit,
    output: &mut Resources,
    budget: &Budget,
) -> Result<()> {
    budget.checkpoint()?;
    remaining.entries = remaining
        .entries
        .checked_sub(table.entries.len())
        .ok_or("PE resource entry limit exceeded.")?;
    for entry in table.entries {
        let key = match entry.name_or_id() {
            ResourceNameOrId::Id(id) => format!("id:{id}"),
            ResourceNameOrId::Name(name) => {
                let name = name
                    .raw_data(directory)
                    .map_err(|error| error.to_string())?;
                if name.len() > 512 {
                    return Err("PE resource name exceeds its bound.".into());
                }
                format!("name:{}", crate::identity::hex(name))
            }
        };
        path.push(key);
        match entry.data(directory).map_err(|error| error.to_string())? {
            ResourceDirectoryEntryData::Table(child) if path.len() < 3 => {
                resource_table(image, directory, child, path, remaining, output, budget)?;
            }
            ResourceDirectoryEntryData::Data(data) if path.len() == 3 => {
                let size = usize::try_from(data.size.get(LE)).map_err(|error| error.to_string())?;
                remaining.bytes = remaining
                    .bytes
                    .checked_sub(size)
                    .ok_or("PE resource payload exceeds its aggregate bound.")?;
                let bytes = bytes_at(image, data.offset_to_data.get(LE), size)?;
                if output
                    .insert(
                        path.clone(),
                        (data.code_page.get(LE), crate::identity::sha256(bytes)),
                    )
                    .is_some()
                {
                    return Err("Duplicate PE resource path.".into());
                }
            }
            _ => return Err("Invalid PE resource tree depth.".into()),
        }
        path.pop();
    }
    Ok(())
}

fn resources(image: &Image, budget: &Budget) -> Result<Resources> {
    let mut output = Resources::new();
    if let Some(bytes) = directory(image, pe::IMAGE_DIRECTORY_ENTRY_RESOURCE)? {
        let directory = ResourceDirectory::new(bytes);
        let mut remaining = ResourceLimit {
            entries: MAX_RESOURCE_ENTRIES,
            bytes: MAX_RESOURCE_BYTES,
        };
        resource_table(
            image,
            directory,
            directory.root().map_err(|error| error.to_string())?,
            &mut Vec::new(),
            &mut remaining,
            &mut output,
            budget,
        )?;
    }
    Ok(output)
}

#[derive(Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(untagged)]
enum Symbol {
    Name(String),
    Ordinal(u16),
}

type Imports = BTreeSet<(bool, String, Symbol)>;

fn imports(image: &Image) -> Result<Imports> {
    let mut imports = Imports::new();
    for delayed in [false, true] {
        for module in super::imports(image, delayed)? {
            if crate::chat_package::nonportable_runtime_import(&module) {
                return Err(format!(
                    "Nonportable runtime import in linker output: {module}"
                ));
            }
        }
        visit_import_symbols(image, delayed, |module, symbol| {
            if imports.len() >= 8192 {
                return Err("Linker output import inventory exceeds its bound.".into());
            }
            let symbol = match symbol {
                ImportSymbol::Name(name) => Symbol::Name(name.into()),
                ImportSymbol::Ordinal(ordinal) => Symbol::Ordinal(ordinal),
            };
            imports.insert((delayed, module.into(), symbol));
            Ok(())
        })?;
    }
    Ok(imports)
}

struct Observation {
    subsystem: u16,
    dll_flags: u16,
    load_config: Option<(bool, u32)>,
    unwind_records: usize,
    resources: Resources,
    imports: Imports,
    pdb: Option<([u8; 16], u32)>,
}

fn read_image(
    artifact: &LinkerArtifact,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<(VerifiedFile, Image)> {
    let (guard, file) = open(artifact, MAX_IMAGE_BYTES, &mut checkpoint)?;
    let mut bytes = Vec::new();
    file.take(artifact.bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    checkpoint()?;
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? != artifact.bytes {
        return Err("Linker output extent changed during verification.".into());
    }
    let layout = PeLayout::parse(&mut bytes.as_slice(), &PePolicy::PORTABLE)?;
    Ok((
        guard,
        Image {
            data: bytes,
            layout,
        },
    ))
}

pub(super) fn bind_cargo(
    image: LinkerArtifact,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<LinkerOutput> {
    let (_guard, executable) = read_image(&image, &mut checkpoint)?;
    let pe = PeFile64::parse(executable.data.as_slice()).map_err(|error| error.to_string())?;
    if pe.nt_headers().file_header.characteristics.get(LE).0 & pe::IMAGE_FILE_DLL.0 != 0 {
        return Err("Expected a Cargo release executable.".into());
    }
    let pdb = pdb::bind_cargo(&image.path, &pe, &mut checkpoint)?;
    Ok(LinkerOutput { image, pdb })
}

fn observe(output: &LinkerOutput, budget: &Budget) -> Result<Observation> {
    let (_guard, image) = read_image(&output.image, || budget.checkpoint())?;
    let pe = PeFile64::parse(image.data.as_slice()).map_err(|error| error.to_string())?;
    let header = pe.nt_headers();
    let dll_flags = header.optional_header.dll_characteristics.get(LE).0;
    let required = pe::IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE.0
        | pe::IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA.0
        | pe::IMAGE_DLLCHARACTERISTICS_NX_COMPAT.0;
    let file_flags = header.file_header.characteristics.get(LE).0;
    if dll_flags & required != required
        || file_flags & pe::IMAGE_FILE_DLL.0 != 0
        || directory(&image, pe::IMAGE_DIRECTORY_ENTRY_BASERELOC)?.is_none()
    {
        return Err("Expected a relocatable Windows executable with ASLR and DEP enabled.".into());
    }
    Ok(Observation {
        subsystem: header.optional_header.subsystem.get(LE).0,
        dll_flags,
        load_config: load_config(&image)?,
        unwind_records: arm64_unwind(&image, budget)?,
        resources: resources(&image, budget)?,
        imports: imports(&image)?,
        pdb: pdb::verify(&pe, output.pdb.as_ref(), budget)?,
    })
}

fn report(output: &LinkerOutput, observation: &Observation) -> Value {
    json!({
        "imageSha256": output.image.sha256,
        "pdbSha256": output.pdb.as_ref().map(|file| &file.sha256),
        "pdbSignature": observation.pdb.map(|(guid, age)| json!({"guidBytes":crate::identity::hex(&guid),"age":age})),
        "subsystem": observation.subsystem,
        "dllCharacteristics": observation.dll_flags,
        "loadConfig": observation.load_config.map(|(cookie, flags)| json!({"hasSecurityCookie":cookie,"guardFlags":flags})),
        "unwindRecords": observation.unwind_records,
        "resourceEntries": observation.resources.len(),
        "importSymbols": observation.imports.len(),
    })
}

pub(super) fn run(request: Value) -> Result<Value> {
    let budget = Budget(Instant::now());
    match serde_json::from_value(request).map_err(|error| error.to_string())? {
        Request::BindCargoLinkerOutput { image } => {
            serde_json::to_value(bind_cargo_linker_output(image, || budget.checkpoint())?)
                .map_err(|error| error.to_string())
        }
        Request::CompareLinkerOutputs {
            baseline,
            candidate,
        } => compare(&baseline, &candidate, &budget),
    }
}

fn compare(baseline: &LinkerOutput, candidate: &LinkerOutput, budget: &Budget) -> Result<Value> {
    let reference =
        observe(baseline, budget).map_err(|error| format!("Baseline linker output: {error}"))?;
    let trial =
        observe(candidate, budget).map_err(|error| format!("Candidate linker output: {error}"))?;
    let subsystem = reference.subsystem == trial.subsystem;
    let hardening =
        reference.dll_flags == trial.dll_flags && reference.load_config == trial.load_config;
    let imports = reference.imports == trial.imports;
    let resources = reference.resources == trial.resources;
    let debug_symbols = reference.pdb.is_some() == trial.pdb.is_some();
    Ok(json!({
        "schemaVersion": 1,
        "kind": "runner-arm64-linker-output-comparison",
        "passed": subsystem && hardening && imports && resources && debug_symbols,
        "baseline": report(baseline, &reference),
        "candidate": report(candidate, &trial),
        "subsystemMatched": subsystem,
        "hardeningMatched": hardening,
        "importsMatched": imports,
        "baselineOnlyImportsSample":reference.imports.difference(&trial.imports).take(16).collect::<Vec<_>>(),
        "candidateOnlyImportsSample":trial.imports.difference(&reference.imports).take(16).collect::<Vec<_>>(),
        "resourcesMatched": resources,
        "debugSymbolPresenceMatched": debug_symbols,
        "loaderExecuted": false,
        "unwindingExecuted": false,
        "debuggerExecuted": false,
    }))
}
