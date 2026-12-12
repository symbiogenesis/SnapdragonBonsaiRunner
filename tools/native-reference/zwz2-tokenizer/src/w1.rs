//! Render the sealed W1 packet in assessment custody without loading a graph.
use super::{
    File, Path, Representation, Result, SwiftChatSession, Value, digest, ids_digest, json,
    pinned_bytes,
};

const MANIFEST_SHA: &str = "5c48ad30e276c625c81b1229279b4fedcc989a74d70cc5d212a0798c6e16160d";
const RESERVED_OUTPUT: usize = 1024;

fn read_packet_file(path: &Path, limit: u64, pin: &str) -> Result<Value> {
    let bytes = pinned_bytes(path, limit, pin)?;
    Ok(serde_json::from_slice(
        bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes),
    )?)
}

fn helper_sha256() -> Result<String> {
    let mut helper = File::open(std::env::current_exe()?)?;
    let bytes = helper.metadata()?.len();
    if !(1..=256 * 1024 * 1024).contains(&bytes) {
        return Err("Helper image size outside bounds.".into());
    }
    Ok(const_hex::encode(bonsai_native_hash::hash_reader(
        &mut helper,
        bytes,
        &mut vec![0; 256 * 1024],
        &mut || Ok(()),
    )?))
}

// Match swift_model_check site-sensitivity's prompt_tokens_sha256 domain.
fn sensitivity_sha256(tokens: &[u32]) -> Result<String> {
    let mut bytes = b"prism-site-sensitivity-tokens-v1\0".to_vec();
    bytes.extend_from_slice(&u64::try_from(tokens.len())?.to_le_bytes());
    bytes.extend(tokens.iter().flat_map(|id| id.to_le_bytes()));
    digest(&bytes)
}

pub(super) fn prepare(model: &Path, directory: &Path, result: &mut Value) -> Result<()> {
    let manifest = read_packet_file(&directory.join("manifest.json"), 4096, MANIFEST_SHA)?;
    if manifest["schemaVersion"] != 1 {
        return Err("Invalid W1 manifest version.".into());
    }
    let mut tasks = Vec::with_capacity(60);
    for split in ["fit", "development", "heldout"] {
        let pin = manifest[format!("{split}Sha256")]
            .as_str()
            .ok_or("Missing split pin.")?;
        let input = read_packet_file(
            &directory.join(format!("{split}.json")),
            4 * 1024 * 1024,
            pin,
        )?;
        let rows = input.as_array().ok_or("Missing W1 source inventory.")?;
        if rows.len() != 20 {
            return Err("Unexpected W1 task count.".into());
        }
        for row in rows {
            let raw = row["request"].as_str().ok_or("Missing W1 request.")?;
            let mut request: Value = serde_json::from_str(raw)?;
            tasks.push((split, digest(raw.as_bytes())?, request["messages"].take()));
        }
    }
    let pq2 = Representation::Bonsai25Pq2;
    let session = SwiftChatSession::load(model, 128 * 1024 * 1024)?;
    let mut rows = Vec::with_capacity(tasks.len());
    for (split, task, messages) in tasks {
        let prepared = session.prepare_with_thinking(&messages, RESERVED_OUTPUT, false)?;
        let tokens = prepared.tokenization.token_ids;
        rows.push(json!({
            "split":split,
            "taskSha256":task,
            "renderedSha256":digest(prepared.rendered.as_bytes())?,
            "tokenIdsSha256":ids_digest(&tokens)?,
            "sensitivityTokensSha256":sensitivity_sha256(&tokens)?,
            "tokenCount":tokens.len()
        }));
    }
    result["manifestSha256"] = json!(MANIFEST_SHA);
    result["helperSha256"] = json!(helper_sha256()?);
    result["modelSha256"] = json!(pq2.model_sha256());
    result["modelBytes"] = json!(pq2.model_bytes());
    result["templateSha256"] = json!(session.template_sha256());
    result["enableThinking"] = json!(false);
    result["reservedOutputTokens"] = json!(RESERVED_OUTPUT);
    result["cases"] = json!(rows);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitivity_digest_binds_count_and_order() -> Result<()> {
        let mut source = b"prism-site-sensitivity-tokens-v1\0".to_vec();
        source.extend([2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 5, 4, 3, 2]);
        let expected = digest(&source)?;
        assert_eq!(sensitivity_sha256(&[1, 0x0203_0405])?, expected);
        assert_ne!(sensitivity_sha256(&[0x0203_0405, 1])?, expected);
        Ok(())
    }
}
