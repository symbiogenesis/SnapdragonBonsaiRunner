//! Server command policy shared by Windows launch and portable fixtures.

use std::{ffi::OsString, path::Path};

use super::{
    BaseModelProfile, DEFAULT_KV_CACHE, DEFAULT_ROW_WORKERS, DrG2CaptureConfig,
    parse_kv_cache_format,
};

fn calibrated_server_memory_bytes(
    profile: BaseModelProfile,
    context_tokens: usize,
    kv_format: bonsai_cpu_policy::context::SwiftKvCacheFormat,
    cpu_prefill_tokens: Option<u8>,
) -> crate::Result<(u64, Option<u64>)> {
    use bonsai_cpu_policy::context::{
        KV_COW_PAGE_TOKENS, RECURRENT_BYTES, SwiftWeightPacking, swift_tiled_prefill_scratch_bytes,
    };

    let packing = match profile.nariq_variant() {
        Some(variant) => SwiftWeightPacking::from_nariq(variant),
        None => match profile.bonsai25_variant() {
            Some(variant) => SwiftWeightPacking::from_bonsai25(variant),
            None => SwiftWeightPacking::Pq2_0,
        },
    };
    let fixed_bytes = packing.calibrated_fixed_runtime_bytes();
    let recurrent_bytes = 2_u64
        .checked_mul(RECURRENT_BYTES)
        .ok_or("Recurrent memory calculation overflowed.")?;
    let ctx_u64 = u64::try_from(context_tokens).map_err(|e| e.to_string())?;
    let kv_per_tok = kv_format.kv_bytes_per_token();
    let per_tok_cow = kv_per_tok
        .checked_add(96 + 128)
        .ok_or("KV per-token calculation overflowed.")?;
    let tail_tokens =
        u64::try_from(context_tokens.min(KV_COW_PAGE_TOKENS)).map_err(|e| e.to_string())?;
    let cow_kv = ctx_u64
        .checked_mul(per_tok_cow)
        .and_then(|shared| {
            tail_tokens
                .checked_mul(kv_per_tok)
                .and_then(|t| shared.checked_add(t))
        })
        .ok_or("Calibrated CoW KV calculation overflowed.")?;
    let prefill_scratch = match cpu_prefill_tokens {
        Some(tokens) => Some(
            swift_tiled_prefill_scratch_bytes(usize::from(tokens), context_tokens, kv_format)
                .ok_or("Failed to compute CPU tiled prefill scratch bytes.")?,
        ),
        None => None,
    };
    let total = fixed_bytes
        .checked_add(recurrent_bytes)
        .and_then(|bytes| bytes.checked_add(cow_kv))
        .and_then(|bytes| bytes.checked_add(prefill_scratch.unwrap_or(0)))
        .ok_or("Calibrated server memory calculation overflowed.")?;
    Ok((total, prefill_scratch))
}

pub(super) fn build_server_arguments(
    config: &DrG2CaptureConfig,
    port: u16,
    key_file: &Path,
    is_candidate_server: bool,
    candidate_bytes: u64,
    candidate_sha256: &str,
) -> crate::Result<Vec<OsString>> {
    let profile = config.base_model.unwrap_or_default();
    let row_workers = config.row_workers.unwrap_or(DEFAULT_ROW_WORKERS);
    let kv_cache = config.kv_cache.as_deref().unwrap_or(DEFAULT_KV_CACHE);
    let kv_format = parse_kv_cache_format(kv_cache)?;

    let mut args = vec![
        OsString::from("--native-engine-child"),
        OsString::from("--model"),
        config.model_path.as_os_str().to_owned(),
        OsString::from("--port"),
        OsString::from(port.to_string()),
        OsString::from("--key-file"),
        key_file.as_os_str().to_owned(),
        OsString::from("--seed"),
        OsString::from("42"),
        OsString::from("--row-workers"),
        OsString::from(row_workers.to_string()),
        OsString::from("--kv-cache"),
        OsString::from(kv_cache),
    ];

    if let Some(placement) = &config.placement {
        args.push(OsString::from("--placement"));
        args.push(OsString::from(placement));
    }

    if let Some(variant) = profile.nariq_variant() {
        args.push(OsString::from("--nariq"));
        args.push(OsString::from(variant.as_str()));
    } else if let Some(variant) = profile.bonsai25_variant() {
        args.push(OsString::from("--bonsai-2-5"));
        args.push(OsString::from(variant.as_str()));
        if let Some(orca_path) = &config.orca_adapter_path {
            args.push(OsString::from("--abliterate-lora"));
            args.push(orca_path.as_os_str().to_owned());
        }
    } else if let Some(orca_path) = &config.orca_adapter_path {
        args.push(OsString::from("--abliterate-lora"));
        args.push(orca_path.as_os_str().to_owned());
    } else {
        return Err("SwiftPq2 capture requires orcaAdapterPath.".into());
    }

    if is_candidate_server {
        args.push(OsString::from("--daisyrose-lora"));
        args.push(config.candidate_adapter_path.as_os_str().to_owned());
        args.push(OsString::from("--daisyrose-lora-bytes"));
        args.push(OsString::from(candidate_bytes.to_string()));
        args.push(OsString::from("--daisyrose-lora-sha256"));
        args.push(OsString::from(candidate_sha256));
    }

    if config.context_tokens.is_some() || config.cpu_prefill_tokens.is_some() {
        let ctx = config.context_tokens.unwrap_or(8_192);
        let (memory_limit_bytes, prefill_scratch) =
            calibrated_server_memory_bytes(profile, ctx, kv_format, config.cpu_prefill_tokens)?;
        args.push(OsString::from("--admission-policy"));
        args.push(OsString::from("calibrated-cow"));
        args.push(OsString::from("--context-tokens"));
        args.push(OsString::from(ctx.to_string()));
        args.push(OsString::from("--memory-limit-bytes"));
        args.push(OsString::from(memory_limit_bytes.to_string()));
        if let Some(tokens) = config.cpu_prefill_tokens {
            let scratch = prefill_scratch.ok_or("Missing CPU prefill scratch calculation.")?;
            args.push(OsString::from("--cpu-prefill-tokens"));
            args.push(OsString::from(tokens.to_string()));
            args.push(OsString::from("--cpu-prefill-scratch-bytes"));
            args.push(OsString::from(scratch.to_string()));
            if let Some(gdn) = &config.cpu_prefill_gdn {
                args.push(OsString::from("--cpu-prefill-gdn"));
                args.push(OsString::from(gdn));
            }
        }
    }

    Ok(args)
}
