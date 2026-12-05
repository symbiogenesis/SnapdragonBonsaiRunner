//! Independent wire fixtures exercised through the maintenance request boundary.

use std::{fs, path::Path};

use serde_json::{Value, json};

#[derive(Clone, Copy)]
struct Fixture {
    index: u16,
    count: u16,
    total_tensors: i32,
    architecture: Option<&'static str>,
    tensor: Option<(&'static str, u32, &'static [u8])>,
}

const FIRST: Fixture = Fixture {
    index: 0,
    count: 2,
    total_tensors: 2,
    architecture: Some("qwen4exp"),
    tensor: Some(("token_embd.weight", 0, &[1; 8])),
};
const LAST: Fixture = Fixture {
    index: 1,
    architecture: None,
    tensor: Some(("output.weight", 1, &[2; 4])),
    ..FIRST
};

fn text(bytes: &mut Vec<u8>, value: &str) -> crate::Result<()> {
    let length = u64::try_from(value.len()).map_err(|error| error.to_string())?;
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
    Ok(())
}

fn key(bytes: &mut Vec<u8>, name: &str, type_id: u32) -> crate::Result<()> {
    text(bytes, name)?;
    bytes.extend_from_slice(&type_id.to_le_bytes());
    Ok(())
}

fn wire(fixture: Fixture) -> crate::Result<Vec<u8>> {
    wire_with_layout(fixture, true)
}

const CHAT_TEMPLATE: &str = "{{ messages }}\n";

fn description() -> String {
    "意".repeat(180)
}

fn wire_with_layout(fixture: Fixture, split: bool) -> crate::Result<Vec<u8>> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&u64::from(fixture.tensor.is_some()).to_le_bytes());
    let metadata_count = 3 * u64::from(split) + 6 * u64::from(fixture.architecture.is_some());
    bytes.extend_from_slice(&metadata_count.to_le_bytes());
    if split {
        key(&mut bytes, "split.no", 2)?;
        bytes.extend_from_slice(&fixture.index.to_le_bytes());
        key(&mut bytes, "split.count", 2)?;
        bytes.extend_from_slice(&fixture.count.to_le_bytes());
        key(&mut bytes, "split.tensors.count", 5)?;
        bytes.extend_from_slice(&fixture.total_tensors.to_le_bytes());
    }
    if let Some(architecture) = fixture.architecture {
        key(&mut bytes, "general.architecture", 8)?;
        text(&mut bytes, architecture)?;
        key(&mut bytes, "general.description", 8)?;
        text(&mut bytes, &description())?;
        key(&mut bytes, "qwen4exp.expert_count", 4)?;
        bytes.extend_from_slice(&256_u32.to_le_bytes());
        key(&mut bytes, "tokenizer.chat_template", 8)?;
        text(&mut bytes, CHAT_TEMPLATE)?;
        key(&mut bytes, "tokenizer.ggml.tokens", 9)?;
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        text(&mut bytes, "first")?;
        text(&mut bytes, "second")?;
        key(&mut bytes, "tokenizer.ggml.token_type", 9)?;
        bytes.extend_from_slice(&5_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&1_i32.to_le_bytes());
        bytes.extend_from_slice(&3_i32.to_le_bytes());
    }
    if let Some((name, type_id, tensor)) = fixture.tensor {
        text(&mut bytes, name)?;
        bytes.extend_from_slice(&1_u32.to_le_bytes()); // One dimension.
        bytes.extend_from_slice(&2_u64.to_le_bytes()); // Two elements.
        bytes.extend_from_slice(&type_id.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes()); // At the start of this shard's data.
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(tensor);
    }
    Ok(bytes)
}

fn request(directory: &Path, first: Fixture, last: Fixture) -> crate::Result<Value> {
    let mut shards = Vec::new();
    for (i, fixture) in [first, last].into_iter().enumerate() {
        let bytes = wire(fixture)?;
        let path = directory.join(format!("shard-{i}.gguf"));
        fs::write(&path, &bytes).map_err(|error| error.to_string())?;
        shards.push(json!({
            "modelPath": path,
            "expectedBytes": bytes.len(),
            "expectedSha256": crate::identity::sha256(&bytes).to_ascii_uppercase()
        }));
    }
    Ok(json!({"operation": "inspect-split", "shards": shards, "timeoutSeconds": 5}))
}

fn standalone_request(path: &Path, bytes: &[u8]) -> crate::Result<Value> {
    fs::write(path, bytes).map_err(|error| error.to_string())?;
    Ok(json!({
        "operation": "inspect-index",
        "modelPath": path,
        "expectedBytes": bytes.len(),
        "expectedSha256": crate::identity::sha256(bytes),
        "timeoutSeconds": 5
    }))
}

fn test_dir() -> crate::Result<crate::fs_guard::TempDirGuard> {
    let path = std::env::temp_dir().join(format!(
        "Bonsai-SplitGguf-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&path).map_err(|error| error.to_string())?;
    Ok(crate::fs_guard::TempDirGuard::new(path))
}

fn rejects(request: Value, message: &str) -> crate::Result<()> {
    match crate::gguf::run(request) {
        Err(error) if error.contains(message) => Ok(()),
        Err(error) => Err(format!("Expected '{message}', got '{error}'.")),
        Ok(_) => Err(format!("Expected rejection '{message}', got a report.")),
    }
}

#[test]
fn inspect_split_reconciles_inventory_and_accepts_metadata_only_first_shard() -> crate::Result<()> {
    let directory = test_dir()?;
    let input = request(directory.as_ref(), FIRST, LAST)?;
    let report = crate::gguf::run(input.clone())?;
    let first_len = wire(FIRST)?.len();
    let last_len = wire(LAST)?.len();
    assert_eq!(report["Architecture"], "qwen4exp");
    assert_eq!(report["Dialect"], "Stock");
    assert_eq!(report["TensorCount"], 2);
    assert_eq!(report["TotalBytes"], first_len + last_len);
    assert_eq!(report["Shards"][0]["Index"], 0);
    assert_eq!(report["Shards"][1]["Index"], 1);
    assert_eq!(report["Shards"][0]["TensorCount"], 1);
    assert_eq!(
        report["Metadata"]["split.no"],
        json!({"TypeId": 2, "Value": 0})
    );
    assert_eq!(
        report["Metadata"]["split.tensors.count"],
        json!({"TypeId": 5, "Value": 2})
    );
    assert_eq!(
        report["Shards"][0]["Sha256"],
        crate::identity::sha256(&wire(FIRST)?)
    );
    assert_eq!(
        report["Shards"][0]["ModelPath"],
        input["shards"][0]["modelPath"]
    );
    assert_eq!(
        report["Tensors"],
        json!({
            "token_embd.weight": {"Shard":0,"TypeId":0,"Dimensions":[2],"Offset":first_len - 8,"Bytes":8},
            "output.weight": {"Shard":1,"TypeId":1,"Dimensions":[2],"Offset":last_len - 4,"Bytes":4}
        })
    );

    let first = Fixture {
        tensor: None,
        total_tensors: 1,
        ..FIRST
    };
    let last = Fixture {
        total_tensors: 1,
        ..LAST
    };
    let report = crate::gguf::run(request(directory.as_ref(), first, last)?)?;
    assert_eq!(report["Shards"][0]["TensorCount"], 0);
    assert_eq!(report["TensorCount"], 1);
    assert_eq!(report["Tensors"]["output.weight"]["Shard"], 1);
    Ok(())
}

#[test]
fn inspect_index_reports_verified_text_metadata_compactly() -> crate::Result<()> {
    let directory = test_dir()?;
    let path = directory.as_ref().join("standalone.gguf");
    let bytes = wire_with_layout(FIRST, false)?;
    let input = standalone_request(&path, &bytes)?;
    let report = crate::gguf::run(input.clone())?;
    assert_eq!(report["Architecture"], "qwen4exp");
    assert_eq!(report["TensorCount"], 1);
    assert_eq!(report["Shards"][0]["Sha256"], input["expectedSha256"]);
    assert_eq!(
        report["Tensors"]["token_embd.weight"]["Offset"],
        bytes.len() - 8
    );
    let description = description();
    assert_eq!(
        report["Metadata"],
        json!({
            "general.architecture": {"TypeId": 8, "Value": "qwen4exp"},
            "general.description": {"TypeId": 8, "Bytes": description.len(), "Sha256": crate::identity::sha256(description.as_bytes())},
            "qwen4exp.expert_count": {"TypeId": 4, "Value": 256},
            "tokenizer.chat_template": {"TypeId": 8, "Bytes": CHAT_TEMPLATE.len(), "Sha256": crate::identity::sha256(CHAT_TEMPLATE.as_bytes())},
            "tokenizer.ggml.tokens": {"TypeId": 9, "ElementTypeId": 8, "Count": 2},
            "tokenizer.ggml.token_type": {"TypeId": 9, "ElementTypeId": 5, "Count": 2}
        })
    );

    let mut wrong_identity = input;
    wrong_identity["expectedSha256"] = json!("0".repeat(64));
    rejects(wrong_identity, "length or SHA-256 differs")?;
    rejects(
        standalone_request(&path, &wire(FIRST)?)?,
        "split.count must equal 1",
    )?;
    let one_part = Fixture {
        count: 1,
        total_tensors: 1,
        ..FIRST
    };
    let report = crate::gguf::run(standalone_request(&path, &wire(one_part)?)?)?;
    assert_eq!(report["TensorCount"], 1);
    Ok(())
}

#[test]
fn inspect_split_rejects_incomplete_or_mixed_shard_sets() -> crate::Result<()> {
    let directory = test_dir()?;
    let input = request(directory.as_ref(), LAST, FIRST)?;
    rejects(input, "out-of-order split.no")?;

    for (first, last, diagnostic) in [
        (
            FIRST,
            Fixture { count: 3, ..LAST },
            "split.count must equal 2",
        ),
        (
            FIRST,
            Fixture {
                total_tensors: 3,
                ..LAST
            },
            "initial architecture or tensor total",
        ),
        (
            FIRST,
            Fixture {
                architecture: Some("qwen35"),
                ..LAST
            },
            "initial architecture or tensor total",
        ),
        (
            Fixture {
                total_tensors: 3,
                ..FIRST
            },
            Fixture {
                total_tensors: 3,
                ..LAST
            },
            "declares 3 tensors but contains 2",
        ),
        (
            FIRST,
            Fixture {
                tensor: Some(("token_embd.weight", 1, &[2; 4])),
                ..LAST
            },
            "occurs in more than one shard",
        ),
    ] {
        rejects(request(directory.as_ref(), first, last)?, diagnostic)?;
    }
    Ok(())
}

#[test]
fn inspect_split_requires_exact_identity_before_parsing() -> crate::Result<()> {
    let directory = test_dir()?;
    let original = request(directory.as_ref(), FIRST, LAST)?;

    let mut input = original.clone();
    input["shards"][0]["expectedBytes"] = json!(1);
    rejects(input, "length or SHA-256 differs")?;

    let mut input = original.clone();
    input["shards"][0]["expectedSha256"] = json!("0".repeat(64));
    rejects(input, "length or SHA-256 differs")?;

    let mut input = original.clone();
    assert!(
        input["shards"][0]
            .as_object_mut()
            .ok_or("Missing shard pin.")?
            .remove("expectedSha256")
            .is_some()
    );
    rejects(input, "missing field `expectedSha256`")?;

    let mut input = original.clone();
    input["shards"][0] = original["shards"][1].clone();
    rejects(input, "shard paths must be distinct")?;

    let malformed = Fixture {
        tensor: Some(("output.weight", 1, &[2; 3])),
        ..LAST
    };
    rejects(
        request(directory.as_ref(), FIRST, malformed)?,
        "Invalid GGUF header or index",
    )
}
