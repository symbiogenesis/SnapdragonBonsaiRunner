//! Measured F64 diagnostics on exact F32 logits produced by the W2/W8 forward
//! schedule. No autoregressive quality or W3 correction/state claim is implied.

use super::{BONSAI_LOGIT_BYTES, NumericalTolerances, Result, require_sha256};
use serde::Serialize;
use std::io::Read as _;
use std::path::Path;
use std::time::Instant;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Comparison {
    token_count: usize,
    max_logit_abs_error: f64,
    min_logit_cosine: Option<f64>,
}

impl Comparison {
    pub(super) fn within_tolerances(
        &self,
        tolerances: Option<NumericalTolerances>,
    ) -> Option<bool> {
        let tolerances = tolerances?;
        if tolerances.max_logit_abs_error.is_none() && tolerances.min_logit_cosine.is_none() {
            return None;
        }
        Some(
            tolerances
                .max_logit_abs_error
                .is_none_or(|limit| self.max_logit_abs_error <= limit)
                && tolerances
                    .min_logit_cosine
                    .is_none_or(|floor| self.min_logit_cosine.is_some_and(|value| value >= floor)),
        )
    }
}

fn checkpoint(deadline: Instant) -> Result<()> {
    if Instant::now() >= deadline {
        return Err("Aggregate deadline expired during forward logit comparison.".into());
    }
    crate::startup_cancel::checkpoint()
}

fn read_pinned_logits(path: &Path, digest: &str, deadline: Instant) -> Result<Vec<u8>> {
    require_sha256(digest, "forward logits digest")?;
    checkpoint(deadline)?;
    let mut file =
        bonsai_artifacts::open_locked_file_sequential(path).map_err(|error| error.to_string())?;
    if file.metadata().map_err(|error| error.to_string())?.len() != BONSAI_LOGIT_BYTES {
        return Err("Forward logits byte length differs from the active base.".into());
    }
    let len =
        usize::try_from(BONSAI_LOGIT_BYTES).map_err(|_| "Logit bytes exceed address space.")?;
    let mut bytes = vec![0; len];
    for chunk in bytes.chunks_mut(64 * 1024) {
        checkpoint(deadline)?;
        file.read_exact(chunk).map_err(|error| error.to_string())?;
    }
    let mut surplus = [0_u8; 1];
    if file.read(&mut surplus).map_err(|error| error.to_string())? != 0
        || crate::identity::sha256(&bytes) != digest
    {
        return Err("Forward logits bytes differ from the verified producer receipt.".into());
    }
    checkpoint(deadline)?;
    Ok(bytes)
}

fn metrics(left: &[u8], right: &[u8], deadline: Instant) -> Result<(f64, Option<f64>)> {
    if left.is_empty() || left.len() != right.len() || !left.len().is_multiple_of(4) {
        return Err("Expected equal nonempty aligned F32 logit arrays.".into());
    }
    let mut max_error = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut dot = 0.0_f64;
    for (index, (a, b)) in left.chunks_exact(4).zip(right.chunks_exact(4)).enumerate() {
        if index.is_multiple_of(16 * 1024) {
            checkpoint(deadline)?;
        }
        let a = f64::from(f32::from_le_bytes([a[0], a[1], a[2], a[3]]));
        let b = f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if !a.is_finite() || !b.is_finite() {
            return Err("Non-finite F32 value in verified forward logits.".into());
        }
        max_error = max_error.max((a - b).abs());
        norm_a += a * a;
        norm_b += b * b;
        dot += a * b;
    }
    checkpoint(deadline)?;
    let cosine = (norm_a > 0.0 && norm_b > 0.0)
        .then(|| (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0));
    Ok((max_error, cosine))
}

pub(super) fn compare_runs(
    left_dir: &Path,
    left_digests: &[String],
    right_dir: &Path,
    right_digests: &[String],
    deadline: Instant,
) -> Result<Comparison> {
    if left_digests.is_empty() || left_digests.len() != right_digests.len() {
        return Err("Forward logit comparisons require the same nonempty sequence length.".into());
    }
    let mut max_error = 0.0_f64;
    let mut min_cosine = Some(1.0_f64);
    for (position, (left, right)) in left_digests.iter().zip(right_digests).enumerate() {
        let name = format!("logits-{position}.f32le");
        let left = read_pinned_logits(&left_dir.join(&name), left, deadline)?;
        let right = read_pinned_logits(&right_dir.join(name), right, deadline)?;
        let (error, cosine) = metrics(&left, &right, deadline)?;
        max_error = max_error.max(error);
        min_cosine = min_cosine.zip(cosine).map(|(a, b)| a.min(b));
    }
    Ok(Comparison {
        token_count: left_digests.len(),
        max_logit_abs_error: max_error,
        min_logit_cosine: min_cosine,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn forward_logit_metrics_measure_f32_error_and_reject_invalid_coordinates() -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(30);
        let (error, cosine) = metrics(&bytes(&[1.0, 0.0]), &bytes(&[0.0, 1.0]), deadline)?;
        assert_eq!(error, 1.0);
        assert_eq!(cosine, Some(0.0));
        let (error, cosine) = metrics(&bytes(&[-2.0, 2.0]), &bytes(&[-1.0, 1.0]), deadline)?;
        assert_eq!(error, 1.0);
        assert!(cosine.is_some_and(|cosine| (cosine - 1.0).abs() < 1e-12));
        assert_eq!(metrics(&bytes(&[0.0]), &bytes(&[1.0]), deadline)?.1, None);
        assert!(metrics(&bytes(&[f32::NAN]), &bytes(&[0.0]), deadline).is_err());
        assert!(metrics(&bytes(&[1.0, 2.0]), &bytes(&[1.0]), deadline).is_err());
        assert!(metrics(&bytes(&[1.0]), &bytes(&[1.0]), Instant::now()).is_err());
        Ok(())
    }
}
