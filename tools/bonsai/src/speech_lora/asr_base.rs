//! Build a mixed decoder from two independently pinned versions of Qwen3-ASR.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use bonsai_gguf::{IndexedTensor, ParsedIndex};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::speech_gguf::{
    asr_semantic_metadata, check_asr_recovery_geometry, is_asr_lora_eligible,
    metadata_architecture, open_gguf_and_index, stock_gguf_policy,
};
use crate::{Result, identity::hash_reader_checked};

const DONOR_BYTES: u64 = 1_319_830_496;
const DONOR_SHA256: &str = "b7afe3674f653fa84f712ed2440353c6e7cf7f93697fef76b05a26538b24844e";
const DONOR_FILENAME: &str = "Qwen3-ASR-1.7B-Q4_K_M.gguf";
const MODEL_STAGE_EXTENSION: &str = "prepare.partial";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PrepareRequest {
    schema_version: u32,
    reference_gguf_path: PathBuf,
    donor_gguf_path: PathBuf,
    output_path: PathBuf,
    sites: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Pin {
    bytes: u64,
    sha256: String,
}

#[cfg(feature = "linalg")]
pub(super) fn prepare(request: &PrepareRequest) -> Result<Value> {
    let reference =
        serde_json::from_str(include_str!("../../../../src/speech-asr/model.lock.json"))
            .map_err(|error| error.to_string())?;
    prepare_pinned(
        request,
        &reference,
        &Pin {
            bytes: DONOR_BYTES,
            sha256: DONOR_SHA256.into(),
        },
        None,
    )
}

/// Derive the frozen decoder once from locked upstream files. A cached decoder
/// is independently usable even if neither upstream GGUF remains installed.
pub(super) fn provision(reference_plan: &Value, output: &Path, working: &Path) -> Result<bool> {
    let frozen: Pin = serde_json::from_str(bonsai_artifacts::asr_edit_capture::MIXED_MODEL_LOCK)
        .map_err(|error| error.to_string())?;
    let reference: Pin = serde_json::from_slice(bonsai_artifacts::asr_edit_capture::MODEL_LOCK)
        .map_err(|error| error.to_string())?;
    provision_pinned(
        reference_plan,
        output,
        working,
        &reference,
        &Pin {
            bytes: DONOR_BYTES,
            sha256: DONOR_SHA256.into(),
        },
        &frozen,
    )
}

fn provision_pinned(
    reference_plan: &Value,
    output: &Path,
    working: &Path,
    reference: &Pin,
    donor: &Pin,
    frozen: &Pin,
) -> Result<bool> {
    use crate::startup_download::RepairActivity;
    let reference_path = Path::new(
        reference_plan["Path"]
            .as_str()
            .ok_or("Missing ASR reference path.")?,
    );
    let reference_uri = reference_plan["Uri"]
        .as_str()
        .ok_or("Missing ASR reference URI.")?;
    let (directory_uri, _) = reference_uri
        .rsplit_once('/')
        .ok_or("Invalid ASR reference URI.")?;
    bonsai_artifacts::validate_external_path(output).map_err(|error| error.to_string())?;
    let parent = output.parent().ok_or("Missing ASR model directory.")?;
    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let _parents = crate::startup_download::repair_parents(output)?;
    let _owner = crate::startup_cache::lock_file(&output.with_added_extension("prepare.lock"))?;
    let stage = output.with_added_extension(MODEL_STAGE_EXTENSION);
    if crate::startup_download::cached_file_matches(output, frozen.bytes, &frozen.sha256)? {
        crate::startup_download::remove_owned_partial(&stage)?;
        return Ok(true);
    }
    if crate::startup_download::recover_generated_stage(
        &stage,
        output,
        frozen.bytes,
        &frozen.sha256,
    )? {
        return Ok(true);
    }
    crate::startup_cancel::checkpoint()?;
    crate::startup_download::receive_repair_observed(
        reference_uri,
        reference_path,
        reference.bytes,
        &reference.sha256,
        working,
        &mut |_| Ok(()),
    )?;
    // A preinstalled donor belongs to the user. Fetch new donors in a private
    // staging subdirectory, retaining partials for subsequent setup attempts.
    let installed_donor = parent.join(DONOR_FILENAME);
    let staged = !fs::exists(&installed_donor).map_err(|error| error.to_string())?;
    let donor_path = if staged {
        parent.join("asr-edit-intake").join(DONOR_FILENAME)
    } else {
        installed_donor
    };
    bonsai_artifacts::validate_external_path(&donor_path).map_err(|error| error.to_string())?;
    // The verified reference can serve immediately when derivation cannot
    // fit. Reserve the output plus any missing donor bytes before transferring.
    let donor_bytes = if crate::startup_download::verify_length(&donor_path, donor.bytes).is_ok() {
        0
    } else {
        match fs::symlink_metadata(donor_path.with_added_extension("partial")) {
            Ok(metadata) if metadata.is_file() && !bonsai_artifacts::is_redirect(&metadata) => {
                donor.bytes.saturating_sub(metadata.len())
            }
            _ => donor.bytes,
        }
    };
    let required = frozen
        .bytes
        .checked_add(donor_bytes)
        .ok_or("ASR staging size overflow.")?;
    if crate::startup_download::require_download_disk(output, required, 0).is_err() {
        crate::startup_cancel::checkpoint()?;
        return Ok(false);
    }
    let mut activity = None;
    let acquired = if staged {
        crate::startup_download::receive_repair_observed_with_timeout(
            &format!("{directory_uri}/{DONOR_FILENAME}"),
            &donor_path,
            donor.bytes,
            &donor.sha256,
            working,
            std::time::Duration::from_secs(300),
            &mut |phase| {
                activity = Some(phase);
                Ok(())
            },
            |_, _| {},
            |_| Ok(()),
        )
    } else if crate::startup_download::cached_file_matches(&donor_path, donor.bytes, &donor.sha256)?
    {
        Ok(())
    } else {
        // Leave the user's donor in place. The verified original is ready.
        return Ok(false);
    };
    if let Err(error) = acquired {
        crate::startup_cancel::checkpoint()?;
        // A bad or interrupted optional download must never reach the decoder
        // builder. The independently verified Q8 recognizer is ready to use.
        if matches!(
            activity,
            Some(RepairActivity::Downloading { .. } | RepairActivity::VerifyingDownloaded)
        ) {
            return Ok(false);
        }
        return Err(error);
    }
    let fits = crate::startup_download::require_download_disk(output, frozen.bytes, 0).is_ok();
    let generated = if fits {
        prepare_pinned(
            &PrepareRequest {
                schema_version: 1,
                reference_gguf_path: reference_path.to_owned(),
                donor_gguf_path: donor_path.clone(),
                output_path: output.to_owned(),
                sites: None,
            },
            reference,
            donor,
            Some(frozen),
        )
        .map(|_| true)
    } else {
        Ok(false)
    };
    if activity == Some(RepairActivity::Publishing) {
        // A cache hit never grants cleanup ownership. Reclaim only a donor
        // published by this operation, even if decoder generation failed.
        let _removed = crate::startup_download::remove_owned_partial(&donor_path);
    }
    crate::startup_cancel::checkpoint()?;
    match generated {
        Ok(edited) => Ok(edited),
        Err(derivation) => {
            // The reference may itself have changed during derivation. Only
            // fall back after an independent full verification of that file.
            crate::startup_download::verify(reference_path, reference.bytes, &reference.sha256)
                .map_err(|error| {
                    format!(
                        "ASR edit failed ({derivation}) and Q8_0 verification failed ({error})."
                    )
                })?;
            Ok(false)
        }
    }
}

struct Input {
    file: File,
    index: ParsedIndex,
}

fn pinned(path: &Path, label: &str, pin: &Pin) -> Result<Input> {
    let (mut file, bytes, index) = open_gguf_and_index(path, label, true)?;
    if bytes != pin.bytes
        || index.version != 3
        || metadata_architecture(&index).as_deref() != Some("qwen3_asr")
    {
        return Err(format!("{label} differs from its locked Qwen3-ASR GGUF."));
    }
    file.rewind().map_err(|e| e.to_string())?;
    hash_reader_checked(
        &mut file,
        Some(bytes),
        Some(&pin.sha256),
        &mut crate::startup_cancel::checkpoint,
    )?;
    Ok(Input { file, index })
}

// The shared parser already validated this header. Walk the original metadata
// to copy its serialized bytes, including tokenizer tables, without re-encoding.
fn take<'a>(remaining: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let (value, tail) = remaining
        .split_at_checked(count)
        .ok_or("Truncated ASR GGUF header.")?;
    *remaining = tail;
    Ok(value)
}

fn word(remaining: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(
        take(remaining, 4)?
            .try_into()
            .map_err(|_| "Invalid GGUF type.")?,
    ))
}

fn count(remaining: &mut &[u8]) -> Result<usize> {
    let value = u64::from_le_bytes(
        take(remaining, 8)?
            .try_into()
            .map_err(|_| "Invalid GGUF count.")?,
    );
    usize::try_from(value).map_err(|e| e.to_string())
}

fn skip_values(remaining: &mut &[u8], kind: u32, items: usize) -> Result<()> {
    let width = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..items {
                let len = count(remaining)?;
                take(remaining, len)?;
            }
            return Ok(());
        }
        _ => return Err("Unsupported ASR GGUF metadata type.".into()),
    };
    take(
        remaining,
        items
            .checked_mul(width)
            .ok_or("GGUF metadata extent overflow.")?,
    )?;
    Ok(())
}

fn metadata_prefix(input: &mut Input) -> Result<Vec<u8>> {
    let size = usize::try_from(input.index.data_offset).map_err(|e| e.to_string())?;
    if size > crate::speech_gguf::MAX_GGUF_METADATA_BUDGET {
        return Err("ASR GGUF header exceeds 128 MiB.".into());
    }
    let mut header = vec![0; size];
    input
        .file
        .rewind()
        .and_then(|()| input.file.read_exact(&mut header))
        .map_err(|e| e.to_string())?;
    let mut remaining = header.get(24..).ok_or("Truncated GGUF prefix.")?;
    for _ in 0..input.index.metadata.len() {
        skip_values(&mut remaining, 8, 1)?;
        let kind = word(&mut remaining)?;
        if kind == 9 {
            let element = word(&mut remaining)?;
            let items = count(&mut remaining)?;
            skip_values(&mut remaining, element, items)?;
        } else {
            skip_values(&mut remaining, kind, 1)?;
        }
    }
    header.truncate(size - remaining.len());
    Ok(header)
}

fn selection(
    reference: &ParsedIndex,
    donor: &ParsedIndex,
    requested: Option<&[String]>,
) -> Result<BTreeSet<String>> {
    if reference.tensors.len() != donor.tensors.len()
        || reference.tensors.iter().any(|(name, tensor)| {
            donor
                .tensors
                .get(name)
                .is_none_or(|other| other.dimensions != tensor.dimensions)
        })
        || !reference
            .metadata
            .iter()
            .filter(|(key, _)| asr_semantic_metadata(key))
            .eq(donor
                .metadata
                .iter()
                .filter(|(key, _)| asr_semantic_metadata(key)))
    {
        return Err("Donor and reference ASR tensor dimensions or runtime metadata differ.".into());
    }
    let compatible: BTreeSet<_> = reference
        .tensors
        .iter()
        .filter(|(name, original)| {
            let packed = &donor.tensors[*name];
            is_asr_lora_eligible(name)
                && original.type_id == 8
                && matches!(packed.type_id, 12 | 14)
                && original.dimensions.len() == 2
                && original.dimensions[0].is_multiple_of(256)
                && packed.bytes < original.bytes
        })
        .map(|(name, _)| name.clone())
        .collect();
    let selected = if let Some(requested) = requested {
        let selected: BTreeSet<_> = requested.iter().cloned().collect();
        if selected.len() != requested.len() || !selected.is_subset(&compatible) {
            return Err(
                "ASR sites must be distinct supported Q8_0 to Q4_K/Q6_K decoder projections."
                    .into(),
            );
        }
        selected
    } else {
        compatible
    };
    if selected.is_empty() {
        return Err(
            "ASR base preparation requires at least one compatible decoder projection.".into(),
        );
    }
    Ok(selected)
}

fn descriptor(header: &mut Vec<u8>, name: &str, tensor: &IndexedTensor, offset: u64) -> Result<()> {
    header.extend_from_slice(
        &u64::try_from(name.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    header.extend_from_slice(name.as_bytes());
    header.extend_from_slice(
        &u32::try_from(tensor.dimensions.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    for dim in &tensor.dimensions {
        header.extend_from_slice(&dim.to_le_bytes());
    }
    header.extend_from_slice(&tensor.type_id.to_le_bytes());
    header.extend_from_slice(&offset.to_le_bytes());
    Ok(())
}

fn write_model(
    output: &mut File,
    reference: &mut Input,
    donor: &mut Input,
    sites: &BTreeSet<String>,
) -> Result<u64> {
    let mut header = metadata_prefix(reference)?;
    let mut order: Vec<_> = reference.index.tensors.iter().collect();
    order.sort_by_key(|(_, tensor)| tensor.offset);
    let alignment = reference.index.alignment;
    let mut offset = 0u64;
    let mut payloads = Vec::with_capacity(order.len());
    for (name, original) in order {
        let changed = sites.contains(name);
        let tensor = if changed {
            &donor.index.tensors[name]
        } else {
            original
        };
        descriptor(&mut header, name, tensor, offset)?;
        let padded = tensor
            .bytes
            .checked_next_multiple_of(alignment)
            .ok_or("ASR alignment overflow.")?;
        payloads.push((changed, tensor.offset, tensor.bytes, padded - tensor.bytes));
        offset = offset
            .checked_add(padded)
            .ok_or("ASR output extent overflow.")?;
    }
    let start = usize::try_from(reference.index.data_offset).map_err(|e| e.to_string())?;
    if header
        .len()
        .checked_next_multiple_of(usize::try_from(alignment).map_err(|e| e.to_string())?)
        != Some(start)
    {
        return Err("ASR descriptor geometry changed the GGUF header size.".into());
    }
    header.resize(start, 0);
    output.write_all(&header).map_err(|e| e.to_string())?;
    let mut buffer = vec![0u8; 1 << 20];
    for (changed, position, bytes, padding) in payloads {
        let source = if changed {
            &mut donor.file
        } else {
            &mut reference.file
        };
        source
            .seek(SeekFrom::Start(position))
            .map_err(|e| e.to_string())?;
        let mut left = bytes;
        while left != 0 {
            crate::startup_cancel::checkpoint()?;
            let n = usize::try_from(left.min(1 << 20)).map_err(|e| e.to_string())?;
            source
                .read_exact(&mut buffer[..n])
                .and_then(|()| output.write_all(&buffer[..n]))
                .map_err(|e| e.to_string())?;
            left -= u64::try_from(n).map_err(|e| e.to_string())?;
        }
        io::copy(&mut io::repeat(0).take(padding), output).map_err(|e| e.to_string())?;
    }
    reference
        .index
        .data_offset
        .checked_add(offset)
        .ok_or_else(|| "ASR GGUF size overflow.".into())
}

fn prepare_pinned(
    request: &PrepareRequest,
    reference_pin: &Pin,
    donor_pin: &Pin,
    installed: Option<&Pin>,
) -> Result<Value> {
    let path = &request.output_path;
    bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
    if request.schema_version != 1
        || !path.is_absolute()
        || (installed.is_none() && fs::exists(path).map_err(|e| e.to_string())?)
    {
        return Err(
            "prepare-asr-base requires schemaVersion 1 and a fresh absolute outputPath.".into(),
        );
    }
    let mut reference = pinned(
        &request.reference_gguf_path,
        "referenceGgufPath",
        reference_pin,
    )?;
    let mut donor = pinned(&request.donor_gguf_path, "donorGgufPath", donor_pin)?;
    let sites = selection(&reference.index, &donor.index, request.sites.as_deref())?;
    let stage = if installed.is_some() {
        path.with_added_extension(MODEL_STAGE_EXTENSION)
    } else {
        path.with_extension(format!("{}.partial", crate::startup_process::unique()))
    };
    let mut options = OpenOptions::new();
    options.create_new(true).read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(0).custom_flags(0x0020_0000);
        if installed.is_some() {
            // DELETE permits renaming this same exclusive verified handle.
            options.access_mode(0xc001_0000);
        }
    }
    let file = options.open(&stage).map_err(|e| e.to_string())?;
    let _cleanup = crate::fs_guard::TempFileGuard::new(stage.clone());
    let mut file = file;
    let bytes = write_model(&mut file, &mut reference, &mut donor, &sites)?;
    if installed.is_some_and(|pin| pin.bytes != bytes) {
        return Err("Derived ASR decoder length differs from its lock.".into());
    }
    file.sync_all().map_err(|e| e.to_string())?;
    let mut policy = stock_gguf_policy();
    policy.retain_string_array = asr_semantic_metadata;
    policy.retain_scalar_array = |key, _| asr_semantic_metadata(key);
    let produced = bonsai_gguf::read_index(&mut file, bytes, &policy).map_err(|e| e.to_string())?;
    check_asr_recovery_geometry(&produced, bytes, &reference.index, reference_pin.bytes)?;
    file.rewind().map_err(|e| e.to_string())?;
    let (_, digest) = hash_reader_checked(
        &mut file,
        Some(bytes),
        installed.map(|pin| pin.sha256.as_str()),
        &mut crate::startup_cancel::checkpoint,
    )?;
    if installed.is_some() {
        crate::startup_download::publish_repair(&file, &stage, path)?;
    } else {
        drop(file);
        fs::hard_link(&stage, path).map_err(|e| e.to_string())?;
    }
    Ok(
        json!({"schemaVersion": 1, "operation": "prepare-asr-base", "published": true,
        "baseSha256": digest, "baseBytes": bytes, "referenceSha256": reference_pin.sha256,
        "referenceBytes": reference_pin.bytes, "donorSha256": donor_pin.sha256, "donorBytes": donor_pin.bytes,
        "sites": sites}),
    )
}

#[cfg(all(test, feature = "linalg"))]
mod tests {
    use super::*;
    use crate::bounded_input::ScratchDir;
    use crate::speech_lora::{check_asr_retained_payloads, tests::build_synthetic_gguf};

    #[test]
    fn mixed_asr_provisioning_recovers_and_preserves_donors() -> Result<()> {
        let root = ScratchDir::new("asr-mixed-install")?;
        let attn = "dec.blocks.0.attn.q.weight";
        let enc = "enc.blocks.0.attn.q.weight";
        let q8 = [1; 272];
        let q4 = [2; 144];
        let reference = build_synthetic_gguf(
            "qwen3_asr",
            &[(attn, &[256, 1], 8, &q8), (enc, &[256, 1], 8, &q8)],
        );
        let donor = build_synthetic_gguf(
            "qwen3_asr",
            &[(attn, &[256, 1], 12, &q4), (enc, &[256, 1], 12, &q4)],
        );
        let mixed = build_synthetic_gguf(
            "qwen3_asr",
            &[(attn, &[256, 1], 12, &q4), (enc, &[256, 1], 8, &q8)],
        );
        let pin = |bytes: &[u8]| -> Result<Pin> {
            Ok(Pin {
                bytes: u64::try_from(bytes.len()).map_err(|error| error.to_string())?,
                sha256: crate::identity::sha256(bytes),
            })
        };
        let reference_path = root.join("reference.gguf");
        let output = root.join("installed.gguf");
        let installed = root.join(DONOR_FILENAME);
        let intake = root.join("asr-edit-intake");
        let staged = intake.join(DONOR_FILENAME);
        let work = root.join("work");
        let plan =
            json!({"Path": reference_path, "Uri":"https://example.invalid/asr/reference.gguf"});
        let provision = || {
            provision_pinned(
                &plan,
                &output,
                &work,
                &pin(&reference)?,
                &pin(&donor)?,
                &pin(&mixed)?,
            )
        };
        let save = |path: &Path, bytes: &[u8]| fs::write(path, bytes).map_err(|e| e.to_string());
        let read = |path: &Path| fs::read(path).map_err(|e| e.to_string());
        save(&reference_path, &reference)?;
        let mut corrupt = donor.clone();
        corrupt[0] ^= 1;
        save(&installed, &corrupt)?;
        assert!(!provision()?);
        assert_eq!(read(&installed)?, corrupt);
        assert_eq!(read(&reference_path)?, reference);
        assert!(!output.exists());
        save(&installed, &donor)?;
        assert!(provision()?);
        assert_eq!(read(&installed)?, donor);
        assert_eq!(read(&output)?, mixed);

        // A verified decoder remains usable without the source pair.
        fs::remove_file(&installed).map_err(|error| error.to_string())?;
        fs::remove_file(&reference_path).map_err(|error| error.to_string())?;
        assert!(provision()?);
        save(&reference_path, &reference)?;
        fs::create_dir(&intake).map_err(|error| error.to_string())?;
        // A completed partial is published in this invocation and reclaimed.
        save(&output, b"damaged")?;
        let partial = staged.with_added_extension("partial");
        save(&partial, &donor)?;
        let mut wrong = pin(&mixed)?;
        wrong.sha256 = "0".repeat(64);
        assert!(!provision_pinned(
            &plan,
            &output,
            &work,
            &pin(&reference)?,
            &pin(&donor)?,
            &wrong,
        )?);
        assert_eq!(read(&output)?, b"damaged");
        assert_eq!(read(&reference_path)?, reference);
        assert!(!partial.exists() && !staged.exists());
        assert!(!output.with_added_extension(MODEL_STAGE_EXTENSION).exists());
        save(&partial, &donor)?;
        assert!(provision()?);
        assert_eq!(read(&output)?, mixed);
        assert!(!partial.exists() && !staged.exists());
        // A previously staged donor must remain after a cache hit.
        save(&staged, &donor)?;
        save(&output, b"damaged")?;
        assert!(provision()?);
        assert_eq!(read(&staged)?, donor);
        assert_eq!(read(&output)?, mixed);
        assert_eq!(read(&reference_path)?, reference);
        Ok(())
    }

    #[test]
    fn prepare_asr_base_transplants_only_pinned_decoder_projections() -> Result<()> {
        let root = ScratchDir::new("asr-base-transplant")?;
        let attn = "dec.blocks.0.attn.q.weight";
        let down = "dec.blocks.0.ffn.down.weight";
        let encoder = "enc.blocks.0.attn.q.weight";
        let norm = "dec.blocks.0.attn_norm.weight";
        let q8 = [1; 272];
        let q4 = [2; 144];
        let q6 = [3; 210];
        let reference = build_synthetic_gguf(
            "qwen3_asr",
            &[
                (attn, &[256, 1], 8, &q8),
                (encoder, &[256, 1], 8, &q8),
                (norm, &[1], 0, &[0; 4]),
                (down, &[256, 1], 8, &q8),
            ],
        );
        let donor = build_synthetic_gguf(
            "qwen3_asr",
            &[
                (down, &[256, 1], 14, &q6),
                (norm, &[1], 0, &[1; 4]),
                (attn, &[256, 1], 12, &q4),
                (encoder, &[256, 1], 12, &q4),
            ],
        );
        let mut request = PrepareRequest {
            schema_version: 1,
            reference_gguf_path: root.join("reference.gguf"),
            donor_gguf_path: root.join("donor.gguf"),
            output_path: root.join("new.gguf"),
            sites: None,
        };
        let save = |path, bytes: &[u8]| -> Result<Pin> {
            fs::write(path, bytes).map_err(|e| e.to_string())?;
            Ok(Pin {
                bytes: u64::try_from(bytes.len()).map_err(|e| e.to_string())?,
                sha256: crate::identity::sha256(bytes),
            })
        };
        let ref_pin = save(&request.reference_gguf_path, &reference)?;
        let donor_pin = save(&request.donor_gguf_path, &donor)?;
        assert!(prepare(&request).is_err());
        let wrong_pin = Pin {
            bytes: donor_pin.bytes,
            sha256: ref_pin.sha256.clone(),
        };
        assert!(prepare_pinned(&request, &ref_pin, &wrong_pin, None).is_err());
        request.sites = Some(vec![encoder.into()]);
        assert!(prepare_pinned(&request, &ref_pin, &donor_pin, None).is_err());
        assert!(!request.output_path.exists());
        request.sites = None;
        let receipt = prepare_pinned(&request, &ref_pin, &donor_pin, None)?;
        assert_eq!(receipt["sites"], json!([attn, down]));
        assert_eq!(
            receipt["baseSha256"],
            crate::identity::sha256(&fs::read(&request.output_path).map_err(|e| e.to_string())?)
        );
        let candidate_path = request.output_path.clone();
        request.output_path = root.join("installed.gguf");
        fs::write(&request.output_path, b"previous").map_err(|e| e.to_string())?;
        let mut expected = Pin {
            bytes: receipt["baseBytes"]
                .as_u64()
                .ok_or("Missing decoder length.")?,
            sha256: "0".repeat(64),
        };
        assert!(prepare_pinned(&request, &ref_pin, &donor_pin, Some(&expected)).is_err());
        assert_eq!(
            fs::read(&request.output_path).map_err(|e| e.to_string())?,
            b"previous"
        );
        expected.sha256 = receipt["baseSha256"]
            .as_str()
            .ok_or("Missing decoder digest.")?
            .into();
        // A killed generator can leave an ordinary partial or a fully written
        // decoder. Only the exact stage is eligible for cleanup/publication.
        let stage = request
            .output_path
            .with_added_extension(MODEL_STAGE_EXTENSION);
        let unrelated = root.join("unrelated.partial");
        fs::write(&unrelated, b"unrelated").map_err(|e| e.to_string())?;
        fs::write(&stage, b"killed").map_err(|e| e.to_string())?;
        let recover = || {
            crate::startup_download::recover_generated_stage(
                &stage,
                &request.output_path,
                expected.bytes,
                &expected.sha256,
            )
        };
        assert!(!recover()?);
        assert!(!stage.exists());
        let mut damaged = fs::read(&candidate_path).map_err(|e| e.to_string())?;
        damaged[0] ^= 1;
        fs::write(&stage, damaged).map_err(|e| e.to_string())?;
        assert!(!recover()?);
        assert_eq!(
            fs::read(&request.output_path).map_err(|e| e.to_string())?,
            b"previous"
        );
        fs::create_dir(&stage).map_err(|e| e.to_string())?;
        assert!(recover().is_err());
        fs::remove_dir(&stage).map_err(|e| e.to_string())?;
        fs::copy(&candidate_path, &stage).map_err(|e| e.to_string())?;
        assert!(recover()?);
        assert!(!stage.exists());
        crate::startup_download::verify(&request.output_path, expected.bytes, &expected.sha256)?;
        assert_eq!(
            fs::read(&unrelated).map_err(|e| e.to_string())?,
            b"unrelated"
        );
        prepare_pinned(&request, &ref_pin, &donor_pin, Some(&expected))?;
        crate::startup_download::verify(&request.output_path, expected.bytes, &expected.sha256)?;
        request.output_path = candidate_path;
        assert!(prepare_pinned(&request, &ref_pin, &donor_pin, None).is_err());
        let (mut candidate, size, index) =
            open_gguf_and_index(&request.output_path, "candidate", true)?;
        let (mut original, _, ref_index) =
            open_gguf_and_index(&request.reference_gguf_path, "original", true)?;
        assert!(size < ref_pin.bytes);
        assert_eq!(
            check_asr_retained_payloads(&mut candidate, &index, &mut original, &ref_index)?,
            276
        );
        for (name, kind, payload) in [(attn, 12, q4.as_slice()), (down, 14, q6.as_slice())] {
            let tensor = &index.tensors[name];
            assert_eq!(tensor.type_id, kind);
            let mut actual = vec![0; payload.len()];
            candidate
                .seek(SeekFrom::Start(tensor.offset))
                .and_then(|_| candidate.read_exact(&mut actual))
                .map_err(|e| e.to_string())?;
            assert_eq!(actual, payload);
        }
        request.sites = Some(vec![down.into()]);
        request.output_path = root.join("one.gguf");
        let subset = prepare_pinned(&request, &ref_pin, &donor_pin, None)?;
        assert_eq!(subset["sites"], json!([down]));
        let (mut one, _, subset_index) = open_gguf_and_index(&request.output_path, "subset", true)?;
        assert_eq!(
            check_asr_retained_payloads(&mut one, &subset_index, &mut original, &ref_index)?,
            548
        );
        Ok(())
    }
}
