//! Bounded framing of multi-site FFN recovery JSON shared by tools and launcher.
//! Embedded artifacts borrow their original bytes, preserving exact replay pins.

use super::{
    ArtifactError, MAX_FFN_COMPENSATION_BYTES, MAX_FFN_RECOVERY_SET_BYTES, parse_sha256_hex,
};
use serde::{Deserialize, Serialize, de};
use serde_json::value::RawValue;

/// Distinguishes the set from a one-site compensation artifact or a replay.
pub const KIND: &str = "experimental-structured-ffn-recovery-set-v1";

/// The frozen geometry and site inventory for a multi-site composition.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RecoverySet<'a> {
    /// Schema 3 retains schema-2 site artifacts unchanged.
    pub schema_version: u32,
    /// Must equal [`KIND`].
    pub kind: &'a str,
    /// SHA-256 of the exact compacted plan file used by the omitted arm.
    pub compacted_plan_sha256: &'a str,
    /// Ordered by increasing physical layer.
    #[serde(borrow, deserialize_with = "read_sites")]
    pub sites: Vec<RecoverySite<'a>>,
}

/// A single site from a separate compensated replay.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RecoverySite<'a> {
    /// Original artifact file digest.
    pub artifact_sha256: &'a str,
    /// Independent one-site replay receipt digest.
    pub replay_receipt_sha256: &'a str,
    /// Exact JSON object bytes, including original coefficient spelling.
    #[serde(borrow)]
    pub artifact: &'a RawValue,
}

// Stop on the 65th element instead of allocating a Vec for an arbitrary array.
fn read_sites<'de, D: de::Deserializer<'de>>(d: D) -> Result<Vec<RecoverySite<'de>>, D::Error> {
    struct Sites;
    impl<'de> de::Visitor<'de> for Sites {
        type Value = Vec<RecoverySite<'de>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("2..=64 FFN recovery sites")
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut sites = Vec::new();
            while let Some(site) = seq.next_element()? {
                if sites.len() == 64 {
                    return Err(de::Error::custom("too many FFN recovery sites"));
                }
                sites.push(site);
            }
            Ok(sites)
        }
    }
    d.deserialize_seq(Sites)
}

/// Verify the set envelope, individual byte bounds, digest pins and uniqueness.
/// Site semantics and factor validation belong to the planner and Prism.
///
/// # Errors
/// Rejects malformed, oversized, duplicate or changed members.
pub fn decode(bytes: &[u8]) -> Result<RecoverySet<'_>, ArtifactError> {
    let invalid = ArtifactError::Identity;
    if u64::try_from(bytes.len()).map_err(|_| invalid)? > MAX_FFN_RECOVERY_SET_BYTES
        || !bytes.starts_with(b"{")
    {
        return Err(invalid);
    }
    let set: RecoverySet<'_> = serde_json::from_slice(bytes).map_err(|_| invalid)?;
    if set.schema_version != 3 || set.kind != KIND || set.sites.len() < 2 {
        return Err(invalid);
    }
    parse_sha256_hex(set.compacted_plan_sha256)?;
    let mut seen = std::collections::BTreeSet::new();
    for site in &set.sites {
        let payload = site.artifact.get().as_bytes();
        if u64::try_from(payload.len()).map_err(|_| invalid)? > MAX_FFN_COMPENSATION_BYTES
            || !payload.starts_with(b"{")
            || !seen.insert(parse_sha256_hex(site.replay_receipt_sha256)?)
            || !seen.insert(parse_sha256_hex(site.artifact_sha256)?)
        {
            return Err(invalid);
        }
        let mut hash = bonsai_native_hash::Hasher::new().map_err(|_| invalid)?;
        hash.update(payload).map_err(|_| invalid)?;
        if hash.finish().map_err(|_| invalid)? != parse_sha256_hex(site.artifact_sha256)? {
            return Err(invalid);
        }
    }
    Ok(set)
}

/// Check framing without materializing a large JSON tree. Returns `None` for
/// a bounded single-site artifact, which still needs full schema-2 admission.
///
/// # Errors
/// Rejects an unsupported schema, invalid set or out-of-bounds payload.
pub fn classify(bytes: &[u8]) -> Result<Option<RecoverySet<'_>>, ArtifactError> {
    #[derive(Deserialize)]
    struct Header {
        #[serde(rename = "schemaVersion")]
        version: u32,
    }
    let len = u64::try_from(bytes.len()).map_err(|_| ArtifactError::Identity)?;
    if len <= MAX_FFN_COMPENSATION_BYTES
        && serde_json::from_slice::<Header>(bytes).is_ok_and(|header| header.version == 2)
    {
        return Ok(None);
    }
    decode(bytes).map(Some)
}

#[cfg(test)]
mod tests {
    use super::{KIND, classify};
    use serde_json::json;
    use sha2::{Digest, Sha256};

    #[test]
    fn recovery_set_frames_exact_bytes_and_bounds_members() -> Result<(), Box<dyn std::error::Error>>
    {
        let member = |n: u8| {
            let artifact = json!({"schemaVersion":2, "site":{"layer":n}});
            json!({"artifactSha256":const_hex::encode(Sha256::digest(artifact.to_string().as_bytes())),
                "replayReceiptSha256":format!("{n:064x}"), "artifact":artifact})
        };
        let mut set = json!({"schemaVersion":3,"kind":KIND,"compactedPlanSha256":"a".repeat(64),
            "sites":[member(1),member(2)]});
        let payload = serde_json::to_vec(&set)?;
        let parsed = classify(&payload)?.ok_or("missing set")?;
        assert_eq!(parsed.sites.len(), 2);
        assert!(classify(br#"{"schemaVersion":2}"#)?.is_none());
        set["sites"][0]["artifact"]["site"]["layer"] = json!(3);
        assert!(classify(&serde_json::to_vec(&set)?).is_err());
        for members in [
            vec![member(1)],
            vec![member(1); 2],
            (0..65).map(member).collect(),
        ] {
            set["sites"] = json!(members);
            assert!(classify(&serde_json::to_vec(&set)?).is_err());
        }
        Ok(())
    }
}
