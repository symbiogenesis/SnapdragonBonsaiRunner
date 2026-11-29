//! Shared input syntax for explicit development configuration.

#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep shared configuration helpers explicitly crate scoped"
)]

use std::ffi::OsString;

pub(super) fn parse_decimal_u16(value: Option<OsString>) -> Option<u16> {
    let value = value?;
    let value = value.to_str()?;
    if value.is_empty() || value.len() > 5 || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

pub(super) fn is_lower_hex(bytes: &[u8], length: usize) -> bool {
    bytes.len() == length
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

pub(super) fn is_valid_bearer_key(bytes: &[u8]) -> bool {
    is_lower_hex(bytes, 64)
}
