//! Rank-constrained ridge regression in the fit-row span.

use std::time::Instant;

use super::solver::{FitRow, Solution, charge, narrow};

// Fit rows are admitted at the public entry point (at most 64), so both
// eigensystems stay small even for the full 5,120-coordinate activations.
fn gram_eigen(
    n: usize,
    width: usize,
    dot: impl Fn(usize, usize) -> f64,
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut gram = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            charge(work, width, deadline)?;
            let energy = dot(i, j);
            gram[i * n + j] = energy;
            gram[j * n + i] = energy;
        }
    }
    charge(work, 16 * n * n * n, deadline)?;
    let eigen = crate::dense_linalg::symmetric_eigen_psd_f64(&gram, n)?;
    charge(work, 0, deadline)?;
    Ok(eigen)
}

fn tolerance(n: usize) -> crate::Result<f64> {
    Ok(f64::from(u32::try_from(n).map_err(|error| error.to_string())?) * f64::EPSILON)
}

pub(super) fn fit(
    rows: &[FitRow<'_>],
    rank: usize,
    ridge: f64,
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<Solution> {
    let n = rows.len();
    let input_width = rows[0].input.len();
    let output_width = rows[0].target.len();
    let (spectrum, modes) = gram_eigen(
        n,
        input_width,
        |i, j| {
            rows[i]
                .input
                .iter()
                .zip(rows[j].input)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        },
        deadline,
        work,
    )?;
    // For XX' = U diag(s) U', the right singular vectors of
    // Z = diag(sqrt(s/(s+ridge))) U'Y maximize the ridge objective gain.
    // Numerical null modes of X cannot contribute a learnable correction.
    let threshold = spectrum[0] * tolerance(n)?;
    let mut targets = Vec::new();
    for (&s, mode) in spectrum
        .iter()
        .zip(&modes)
        .take_while(|(s, _)| **s > threshold)
    {
        let weight = (s / (s + ridge)).sqrt();
        let mut target = vec![0.0; output_width];
        for (row, &u) in rows.iter().zip(mode) {
            charge(work, output_width, deadline)?;
            let scale = weight * u;
            for (value, &y) in target.iter_mut().zip(&row.target) {
                *value += scale * y;
            }
        }
        targets.push(target);
    }
    if targets.is_empty() {
        return Err("Fit inputs have no recoverable FFN direction.".into());
    }
    let (gains, left) = gram_eigen(
        targets.len(),
        output_width,
        |i, j| targets[i].iter().zip(&targets[j]).map(|(a, b)| a * b).sum(),
        deadline,
        work,
    )?;
    let gain_threshold = gains[0] * tolerance(targets.len())?;
    let mut a = Vec::new();
    let mut b = Vec::new();
    for (&gain, q) in gains
        .iter()
        .zip(left)
        .take(rank)
        .take_while(|(gain, _)| **gain > gain_threshold)
    {
        // Z' q / sigma is a unit output factor. The dual ridge input
        // factor is X'U diag(1/sqrt(s*(s+ridge))) q sigma.
        let sigma = gain.sqrt();
        let mut output = vec![0.0; output_width];
        let mut coefficients = vec![0.0; n];
        for (i, &q_i) in q.iter().enumerate() {
            charge(work, output_width + n, deadline)?;
            let scale = q_i / sigma;
            for (value, &y) in output.iter_mut().zip(&targets[i]) {
                *value += scale * y;
            }
            let s = spectrum[i];
            let scale = (q_i * sigma) / (s.sqrt() * (s + ridge).sqrt());
            for (coefficient, &u) in coefficients.iter_mut().zip(&modes[i]) {
                *coefficient += scale * u;
            }
        }
        let mut input = vec![0.0; input_width];
        for (row, coefficient) in rows.iter().zip(coefficients) {
            charge(work, input_width, deadline)?;
            for (value, &x) in input.iter_mut().zip(row.input) {
                *value += coefficient * f64::from(x);
            }
        }
        charge(work, (input_width + output_width) * 2, deadline)?;
        a.push(narrow(input)?);
        b.push(narrow(output)?);
    }
    if a.is_empty() {
        return Err("Fit targets have no recoverable FFN direction.".into());
    }
    Ok(Solution { a, b, work: *work })
}
