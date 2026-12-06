//! Server command policy shared by Windows launch and portable fixtures.

use std::{ffi::OsString, path::Path};

use super::{DEFAULT_KV_CACHE, DEFAULT_ROW_WORKERS, DrG2CaptureConfig, parse_kv_cache_format};

const DEFAULT_CALIBRATED_CONTEXT_TOKENS: usize = 8_192;

pub(super) fn calibrated_server_memory_bytes(
    config: &DrG2CaptureConfig,
) -> crate::Result<(u64, Option<u64>)> {
    use bonsai_cpu_policy::context::{
        BonsaiWeightPacking, KV_COW_PAGE_TOKENS, RECURRENT_BYTES,
        bonsai_tiled_prefill_scratch_bytes,
    };

    let profile = config.base_model.unwrap_or_default();
    let context_tokens = config
        .context_tokens
        .unwrap_or(DEFAULT_CALIBRATED_CONTEXT_TOKENS);
    let kv_format = parse_kv_cache_format(config.kv_cache.as_deref().unwrap_or(DEFAULT_KV_CACHE))?;
    let packing = match profile.nariq_variant() {
        Some(variant) => BonsaiWeightPacking::from_nariq(variant),
        None => match profile.bonsai25_variant() {
            Some(variant) => BonsaiWeightPacking::from_bonsai25(variant),
            None => BonsaiWeightPacking::Pq2_0,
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
    let prefill_scratch = match config.cpu_prefill_tokens {
        Some(tokens) => Some(
            bonsai_tiled_prefill_scratch_bytes(usize::from(tokens), context_tokens, kv_format)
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
    ];

    if let Some(workers) = config.prefill_row_workers {
        if !(1..=18).contains(&workers) {
            return Err("captureConfig.prefillRowWorkers must be in 1..=18.".into());
        }
        args.push(OsString::from("--prefill-row-workers"));
        args.push(OsString::from(workers.to_string()));
    }

    args.extend([
        OsString::from("--kv-cache"),
        OsString::from(kv_cache),
    ]);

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

    if let Some(mmproj) = &config.mmproj_path {
        args.push(OsString::from("--mmproj"));
        args.push(mmproj.as_os_str().to_owned());
        args.push(OsString::from("--image-max-tokens"));
        args.push(OsString::from(
            bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS.to_string(),
        ));
    }

    if config.context_tokens.is_some()
        || config.cpu_prefill_tokens.is_some()
        || config.mmproj_path.is_some()
    {
        let ctx = config
            .context_tokens
            .unwrap_or(DEFAULT_CALIBRATED_CONTEXT_TOKENS);
        let (memory_limit_bytes, prefill_scratch) = calibrated_server_memory_bytes(config)?;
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
    } else {
        parse_kv_cache_format(kv_cache)?;
    }

    Ok(args)
}

pub(super) fn capture_settings(arguments: &[OsString]) -> serde_json::Value {
    let settings: serde_json::Map<_, _> = [
        ("--seed", "seed"),
        ("--row-workers", "rowWorkers"),
        ("--prefill-row-workers", "prefillRowWorkers"),
        ("--kv-cache", "kvCache"),
        ("--placement", "requestedPlacement"),
        ("--admission-policy", "admissionPolicy"),
        ("--context-tokens", "contextTokens"),
        ("--memory-limit-bytes", "memoryLimitBytes"),
        ("--cpu-prefill-tokens", "cpuPrefillTokens"),
        ("--cpu-prefill-scratch-bytes", "cpuPrefillScratchBytes"),
        ("--cpu-prefill-gdn", "cpuPrefillGdn"),
        ("--image-max-tokens", "imageMaxTokens"),
    ]
    .into_iter()
    .filter_map(|(flag, name)| {
        arguments
            .windows(2)
            .find(|w| w[0] == flag)
            .and_then(|w| w[1].to_str())
            .map(|value| (name.to_owned(), serde_json::Value::String(value.to_owned())))
    })
    .collect();
    serde_json::Value::Object(settings)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{DrG2CaptureConfig, Path, build_server_arguments, capture_settings};

    #[test]
    fn vision_capture_passes_the_same_projector_and_base_limit_to_both_servers() -> crate::Result<()>
    {
        let text_config: DrG2CaptureConfig = serde_json::from_value(serde_json::json!({
            "serverPath": "server.exe",
            "modelPath": "bonsai-pq2.gguf",
            "candidateAdapterPath": "candidate.gguf",
            "selectedScale": 1.0,
            "baseModel": "bonsai-2.5-pq2",
            "contextTokens": 4608,
            "rowWorkers": 12,
            "placement": "cpu",
            "kvCache": "rsq4",
            "cpuPrefillTokens": 16,
            "cpuPrefillGdn": "wy-f32",
        }))
        .map_err(|error| error.to_string())?;
        let mut vision_config = text_config.clone();
        vision_config.mmproj_path = Some(PathBuf::from("locked-projector.gguf"));
        let build = |config, is_candidate_server| {
            build_server_arguments(
                config,
                18080,
                Path::new("key"),
                is_candidate_server,
                1024,
                &"ab".repeat(32),
            )
        };
        for is_candidate_server in [false, true] {
            let text = build(&text_config, is_candidate_server)?;
            let vision = build(&vision_config, is_candidate_server)?;
            assert!(!text.iter().any(|arg| arg == "--mmproj"));
            assert!(
                vision
                    .windows(2)
                    .any(|w| w == ["--mmproj", "locked-projector.gguf"])
            );
            assert!(
                vision
                    .windows(2)
                    .any(|w| w == ["--image-max-tokens", "1024"])
            );
            let text_limit = text.windows(2).find(|w| w[0] == "--memory-limit-bytes");
            assert!(text_limit.is_some());
            assert_eq!(
                vision.windows(2).find(|w| w[0] == "--memory-limit-bytes"),
                text_limit
            );
            let settings = capture_settings(&vision);
            assert_eq!(settings["rowWorkers"], "12");
            assert_eq!(settings["requestedPlacement"], "cpu");
            assert_eq!(settings["kvCache"], "rsq4");
            assert_eq!(settings["contextTokens"], "4608");
            assert_eq!(settings["cpuPrefillTokens"], "16");
            assert_eq!(settings["cpuPrefillGdn"], "wy-f32");
            assert_eq!(settings["imageMaxTokens"], "1024");
            assert_eq!(settings["seed"], "42");
            let encoded = settings.to_string();
            for private_value in ["18080", "key", "bonsai-pq2.gguf", "candidate.gguf"] {
                assert!(!encoded.contains(private_value));
            }
        }
        Ok(())
    }

    #[test]
    fn single_image_tiled_emits_and_validates_prefill_row_workers() -> crate::Result<()> {
        use super::super::DiscoveryProfile;

        for workers in [12_u8, 16_u8] {
            let profile = DiscoveryProfile::SingleImageTiled {
                prefill_row_workers: workers,
            };
            let settings = profile.launch_settings()?;
            assert_eq!(settings["rowWorkers"], "8");
            assert_eq!(settings["prefillRowWorkers"], workers.to_string());
            assert_eq!(settings["cpuPrefillTokens"], "32");
            assert_eq!(settings["cpuPrefillGdn"], "wy-f32");
            assert_eq!(
                settings["contextTokens"],
                bonsai_cpu_policy::context::MIN_CONTEXT_TOKENS.to_string()
            );
            assert!(settings["cpuPrefillScratchBytes"].as_str().is_some());
        }

        let untiled = DiscoveryProfile::SingleImage.launch_settings()?;
        assert!(untiled.get("prefillRowWorkers").is_none());

        for invalid in [0_u8, 19_u8] {
            let mut cfg = DiscoveryProfile::SingleImageTiled {
                prefill_row_workers: 16,
            }
            .config(PathBuf::from("projector"));
            cfg.prefill_row_workers = Some(invalid);
            assert!(
                build_server_arguments(&cfg, 18080, Path::new("key"), false, 0, "").is_err(),
                "prefillRowWorkers={invalid} should be rejected"
            );
        }
        Ok(())
    }
}
