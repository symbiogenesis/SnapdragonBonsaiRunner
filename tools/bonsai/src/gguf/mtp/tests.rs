use std::io::Cursor;

use bonsai_gguf::IndexValue;

use super::*;

fn tensor_with_shape(dimensions: &[u64], type_id: u32) -> IndexedTensor {
    IndexedTensor {
        dimensions: dimensions.to_vec(),
        type_id,
        relative_offset: 0,
        offset: 32,
        bytes: 32,
        elements: dimensions.iter().product(),
    }
}

fn model_index() -> ParsedIndex {
    let metadata = [
        (
            "general.architecture",
            MetadataValue::String("qwen35".into()),
        ),
        (FILE_TYPE, MetadataValue::U32(141)),
        (BLOCKS, MetadataValue::U32(64)),
        ("qwen35.embedding_length", MetadataValue::U32(5120)),
        ("qwen35.feed_forward_length", MetadataValue::U32(17408)),
        ("qwen35.attention.head_count", MetadataValue::U32(24)),
        ("qwen35.attention.head_count_kv", MetadataValue::U32(4)),
        ("qwen35.attention.key_length", MetadataValue::U32(256)),
        ("qwen35.attention.value_length", MetadataValue::U32(256)),
        (
            "tokenizer.ggml.tokens",
            MetadataValue::Array(MetadataArray::String(vec!["abc".into()])),
        ),
    ];
    ParsedIndex {
        version: 3,
        alignment: 32,
        data_offset: 32,
        remaining_budget: 0,
        metadata: metadata
            .into_iter()
            .map(|(name, value)| (name.into(), IndexValue::Metadata(value)))
            .collect(),
        tensors: BTreeMap::from([(TOKEN_EMBEDDING.into(), tensor_with_shape(&[5120, 1], 142))]),
    }
}

fn with_mtp(base: &ParsedIndex) -> ParsedIndex {
    let mut draft = base.clone();
    draft
        .metadata
        .insert(BLOCKS.into(), IndexValue::Metadata(MetadataValue::U32(65)));
    draft
        .metadata
        .insert(NEXTN.into(), IndexValue::Metadata(MetadataValue::U32(1)));
    // Literal shapes, GGML IDs and payload lengths from the digest-pinned
    // single-file index diagnosis, independent of the layout calculator.
    for (name, shape, kind, bytes) in [
        ("attn_k.weight", &[5120, 1024][..], 2, 2_949_120),
        ("attn_k_norm.weight", &[256], 0, 1024),
        ("attn_norm.weight", &[5120], 0, 20_480),
        ("attn_output.weight", &[6144, 5120], 2, 17_694_720),
        ("attn_q.weight", &[5120, 12288], 2, 35_389_440),
        ("attn_q_norm.weight", &[256], 0, 1024),
        ("attn_v.weight", &[5120, 1024], 2, 2_949_120),
        ("ffn_down.weight", &[17408, 5120], 2, 50_135_040),
        ("ffn_gate.weight", &[5120, 17408], 2, 50_135_040),
        ("ffn_up.weight", &[5120, 17408], 2, 50_135_040),
        ("nextn.eh_proj.weight", &[10240, 5120], 2, 29_491_200),
        ("nextn.enorm.weight", &[5120], 0, 20_480),
        ("nextn.hnorm.weight", &[5120], 0, 20_480),
        ("nextn.shared_head_norm.weight", &[5120], 0, 20_480),
        ("post_attention_norm.weight", &[5120], 0, 20_480),
    ] {
        let mut row = tensor_with_shape(shape, kind);
        row.bytes = bytes;
        draft.tensors.insert(format!("blk.64.{name}"), row);
    }
    draft
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(5)
}

#[test]
fn inspect_bonsai25_mtp_checks_exact_head_layouts_and_missing_bindings() -> crate::Result<()> {
    let base = model_index();
    let mut draft = with_mtp(&base);
    check_header(&base, 141, 1, 0)?;
    check_header(&draft, 141, 16, 1)?;
    compare_metadata(&base, &draft, deadline())?;
    compare_trunk(&base, &draft, deadline())?;
    let layout = draft_layout(&draft)?;
    assert_eq!(layout.len(), 15);
    assert_eq!(layout["blk.64.attn_k.weight"]["typeId"], 2);
    assert_eq!(layout["blk.64.attn_k.weight"]["bytes"], 2_949_120);
    assert_eq!(layout["blk.64.attn_k_norm.weight"]["typeId"], 0);
    assert_eq!(layout["blk.64.attn_k_norm.weight"]["bytes"], 1024);
    draft.tensors.insert(
        "blk.64.attn_q_norm.weight".into(),
        IndexedTensor {
            bytes: 512,
            ..tensor_with_shape(&[256], 1)
        },
    );
    assert!(draft_layout(&draft).is_err());
    draft = with_mtp(&base);
    draft.tensors.remove("blk.64.nextn.eh_proj.weight");
    assert!(draft_layout(&draft).is_err_and(|error| {
        error.contains("Missing required GGUF tensor blk.64.nextn.eh_proj.weight")
    }));
    draft
        .tensors
        .insert(TOKEN_EMBEDDING.into(), tensor_with_shape(&[1, 5120], 142));
    assert!(compare_trunk(&base, &draft, deadline()).is_err());
    Ok(())
}

#[test]
fn inspect_bonsai25_mtp_diagnoses_wrong_shape_encoding_and_payload() -> crate::Result<()> {
    let base = model_index();
    let key = "blk.64.attn_k.weight";
    // Q4_K occupies exactly the same number of bytes here, but the reserved
    // artifact uses Q4_0. The old PQ2/Q8_0 alternatives must fail too.
    for kind in [0, 1, 8, 12, 30, 142] {
        let mut draft = with_mtp(&base);
        let row = draft.tensors.get_mut(key).ok_or("Missing test tensor.")?;
        row.type_id = kind;
        let error = draft_layout(&draft).err().ok_or("Wrong kind admitted.")?;
        assert!(error.contains("expected dimensions [5120, 1024], typeId 2, 2949120 bytes"));
        assert!(error.contains(&format!(
            "found dimensions [5120, 1024], typeId {kind}, 2949120 bytes"
        )));
    }
    let mut draft = with_mtp(&base);
    let row = draft.tensors.get_mut(key).ok_or("Missing test tensor.")?;
    row.dimensions = vec![1024, 5120];
    assert!(draft_layout(&draft).is_err_and(|error| {
        error.contains("found dimensions [1024, 5120], typeId 2, 2949120 bytes")
    }));
    let mut draft = with_mtp(&base);
    let row = draft.tensors.get_mut(key).ok_or("Missing test tensor.")?;
    row.bytes = 2_949_121;
    assert!(draft_layout(&draft).is_err_and(|error| {
        error.contains("found dimensions [5120, 1024], typeId 2, 2949121 bytes")
    }));
    Ok(())
}

#[test]
fn inspect_bonsai25_mtp_rejects_changed_tokenizers_and_signs() -> crate::Result<()> {
    let mut base = model_index();
    let mut draft = with_mtp(&base);
    draft.metadata.insert(
        "tokenizer.ggml.tokens".into(),
        IndexValue::Metadata(MetadataValue::Array(MetadataArray::String(vec![
            "xyz".into(),
        ]))),
    );
    assert!(compare_metadata(&base, &draft, deadline()).is_err());
    for (index, signs) in [(&mut base, vec![1, 1]), (&mut draft, vec![1, -1])] {
        index.metadata.insert(
            SIGN_WIDTHS.into(),
            IndexValue::Metadata(MetadataValue::Array(MetadataArray::U32(vec![2]))),
        );
        index.metadata.insert(
            SIGN_VALUES.into(),
            IndexValue::Metadata(MetadataValue::Array(MetadataArray::I32(signs))),
        );
    }
    assert!(compare_transforms(&base, &draft).is_err());
    Ok(())
}

#[test]
fn inspect_bonsai25_mtp_checks_shared_bytes_and_expiry() -> crate::Result<()> {
    let bytes = vec![42; 64 * 1024 + 1];
    compare_payloads(
        &mut Cursor::new(&bytes),
        &mut Cursor::new(&bytes),
        u64::try_from(bytes.len()).map_err(|error| error.to_string())?,
        deadline(),
    )?;
    for draft in [&b""[..], &b"!"[..]] {
        assert!(
            compare_payloads(
                &mut Cursor::new(b"*"),
                &mut Cursor::new(draft),
                1,
                deadline()
            )
            .is_err()
        );
    }
    assert!(
        compare_payloads(
            &mut Cursor::new(b"*"),
            &mut Cursor::new(b"*"),
            1,
            Instant::now()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn inspect_bonsai25_mtp_rejects_caller_digest_override() {
    let report = super::super::run(json!({
        "operation": "inspect-bonsai25-mtp",
        "baseModelPath": "invalid.ignored",
        "mtpModelPath": "invalid.ignored",
        "expectedSha256": "0".repeat(64)
    }));
    assert!(report.is_err_and(|error| error.contains("unknown field")));
}

#[test]
fn inspect_bonsai25_mtp_preflights_reserved_file_before_base_digest() -> crate::Result<()> {
    let path = std::env::temp_dir().join(format!(
        "Bonsai-MtpGguf-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&path).map_err(|error| error.to_string())?;
    let directory = crate::fs_guard::TempDirGuard::new(path);
    let base = directory.join("base.gguf");
    let draft = directory.join("reserved.gguf");
    let input = json!({
        "operation": "inspect-bonsai25-mtp",
        "baseModelPath": base,
        "mtpModelPath": draft,
        "timeoutSeconds": 5
    });
    // Both are absent. A draft-specific rejection proves the baseline digest
    // reader was not invoked before the reserved artifact's preflight.
    assert!(crate::gguf::run(input.clone()).is_err_and(|error| error.contains("reserved.gguf")));
    fs::write(&draft, b"bad length").map_err(|error| error.to_string())?;
    let lock = pin(bonsai_cpu_policy::BONSAI_2_5_LOCK)?;
    let expected = count(&lock["mtpReserved"]["pq2-mtp"], "bytes")?;
    assert!(crate::gguf::run(input).is_err_and(|error| {
        error.contains("reserved.gguf")
            && error.contains(&format!("expected {expected} GGUF bytes"))
    }));
    // Matching length is never a positive admission verdict. It permits only
    // the subsequent locked-file digest/index verification.
    let small_pin = json!({"bytes": 10, "sha256": "0".repeat(64)});
    preflight(&draft, &small_pin, deadline())?;
    assert!(preflight(&draft, &small_pin, Instant::now()).is_err());
    assert!(
        inspect(
            &draft,
            &json!({"bytes": 10, "sha256": "0".repeat(64), "tensorCount": 15}),
            deadline()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn inspect_bonsai25_mtp_rejects_mismatched_base_length_before_hashing_when_draft_length_matches()
-> crate::Result<()> {
    let path = std::env::temp_dir().join(format!(
        "Bonsai-MtpBasePreflight-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&path).map_err(|error| error.to_string())?;
    let directory = crate::fs_guard::TempDirGuard::new(path);
    let base = directory.join("base.gguf");
    let draft = directory.join("reserved.gguf");
    let lock = pin(bonsai_cpu_policy::BONSAI_2_5_LOCK)?;
    let expected_draft = count(&lock["mtpReserved"]["pq2-mtp"], "bytes")?;
    let expected_base = count(&lock["variants"]["pq2"], "bytes")?;

    let draft_file = fs::File::create(&draft).map_err(|error| error.to_string())?;
    draft_file
        .set_len(expected_draft)
        .map_err(|error| error.to_string())?;
    drop(draft_file);

    let input = json!({
        "operation": "inspect-bonsai25-mtp",
        "baseModelPath": base,
        "mtpModelPath": draft,
        "timeoutSeconds": 5
    });
    assert!(crate::gguf::run(input.clone()).is_err_and(|error| {
        error.contains("base.gguf")
            && !error.contains("reserved.gguf")
            && !error.contains("SHA-256")
    }));

    let wrong_base = b"bad base length";
    fs::write(&base, wrong_base).map_err(|error| error.to_string())?;
    let error = crate::gguf::run(input)
        .err()
        .ok_or("Mismatched base length was admitted.")?;
    assert!(error.contains("base.gguf"));
    assert!(error.contains(&format!(
        "expected {expected_base} GGUF bytes, found {}",
        wrong_base.len()
    )));
    assert!(!error.contains("SHA-256"));
    Ok(())
}
