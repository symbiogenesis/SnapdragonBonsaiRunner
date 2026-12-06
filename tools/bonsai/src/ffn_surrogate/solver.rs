//! Deterministic output-subspace ridge fitting with bounded scalar work.
#![expect(
    clippy::suboptimal_flops,
    reason = "The declared scalar fitter retains explicit multiplication/addition rounding in its reductions and triangular recurrences."
)]

use std::time::Instant;

use super::{FitMethod, Row, Split};

pub(super) struct FitRow<'a> {
    pub(super) input: &'a [f32],
    pub(super) target: Vec<f64>,
}

pub(super) const MAX_WORK: u64 = 300_000_000;

pub(super) fn charge(work: &mut u64, cells: usize, deadline: Instant) -> crate::Result<()> {
    *work = work
        .checked_add(u64::try_from(cells).map_err(|error| error.to_string())?)
        .ok_or("Surrogate work counter overflow.")?;
    if *work > MAX_WORK || Instant::now() >= deadline {
        return Err("Surrogate time/work budget exhausted; no artifact published.".into());
    }
    Ok(())
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn basis(
    rows: &[FitRow<'_>],
    rank: usize,
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<Vec<Vec<f64>>> {
    charge(work, rows.len() * rows[0].target.len() * 2, deadline)?;
    let mut residuals: Vec<Vec<_>> = rows.iter().map(|row| row.target.clone()).collect();
    let largest_energy = residuals
        .iter()
        .map(|row| dot(row, row))
        .fold(0.0_f64, f64::max);
    if largest_energy == 0.0 {
        return Err("Teacher fit targets have no nonzero output subspace.".into());
    }
    let mut result: Vec<Vec<f64>> = Vec::new();
    for _ in 0..rank {
        charge(work, residuals.len() * rows[0].target.len(), deadline)?;
        // Strict comparison keeps the earlier row in an exact tie.
        let mut pivot = 0;
        let mut energy = dot(&residuals[0], &residuals[0]);
        for (index, row) in residuals.iter().enumerate().skip(1) {
            let candidate = dot(row, row);
            if candidate > energy {
                pivot = index;
                energy = candidate;
            }
        }
        if energy <= largest_energy * 1e-20 {
            break;
        }
        let mut direction = residuals[pivot].clone();
        // Reorthogonalization controls cancellation after dependent targets.
        for previous in &result {
            let projection = dot(&direction, previous);
            for (value, &basis) in direction.iter_mut().zip(previous) {
                *value -= projection * basis;
            }
            charge(work, direction.len() * 2, deadline)?;
        }
        let norm = dot(&direction, &direction).sqrt();
        if !norm.is_finite() || norm <= largest_energy.sqrt() * 1e-10 {
            break;
        }
        for value in &mut direction {
            *value /= norm;
        }
        charge(work, direction.len() * 2, deadline)?;
        for row in &mut residuals {
            let projection = dot(row, &direction);
            for (value, &basis) in row.iter_mut().zip(&direction) {
                *value -= projection * basis;
            }
            charge(work, row.len() * 2, deadline)?;
        }
        result.push(direction);
    }
    if result.is_empty() {
        return Err("Teacher output subspace is numerically degenerate.".into());
    }
    Ok(result)
}

pub(super) struct Solution {
    pub(super) a: Vec<Vec<f32>>,
    pub(super) b: Vec<Vec<f32>>,
    pub(super) work: u64,
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "F64 fitted factors are exported as F32 and rejected if narrowing becomes nonfinite."
)]
pub(super) fn narrow(values: Vec<f64>) -> crate::Result<Vec<f32>> {
    let values: Vec<_> = values.into_iter().map(|value| value as f32).collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err("Exported factors must be finite F32.".into());
    }
    Ok(values)
}

pub(super) fn fit(
    rows: &[&Row],
    rank: usize,
    ridge: f64,
    method: FitMethod,
    deadline: Instant,
) -> crate::Result<Solution> {
    let mut work = 0;
    charge(&mut work, rows.len() * rows[0].target.len(), deadline)?;
    let rows: Vec<_> = rows
        .iter()
        .map(|row| FitRow {
            input: &row.input,
            target: row.target.iter().copied().map(f64::from).collect(),
        })
        .collect();
    fit_data(&rows, rank, ridge, method, deadline, &mut work)
}

pub(super) fn fit_data(
    rows: &[FitRow<'_>],
    rank: usize,
    ridge: f64,
    method: FitMethod,
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<Solution> {
    charge(work, 0, deadline)?;
    if method == FitMethod::ReducedRank {
        return super::reduced_rank::fit(rows, rank, ridge, deadline, work);
    }
    let output_basis = basis(rows, rank, deadline, work)?;
    let mut gram = vec![vec![0.0; rows.len()]; rows.len()];
    let mut row = 0;
    while row < rows.len() {
        let mut column = 0;
        while column <= row {
            let value = rows[row]
                .input
                .iter()
                .zip(rows[column].input)
                .map(|(&left, &right)| f64::from(left) * f64::from(right))
                .sum::<f64>();
            gram[row][column] = value;
            gram[column][row] = value;
            charge(work, rows[row].input.len(), deadline)?;
            column += 1;
        }
        gram[row][row] += ridge;
        charge(work, 1, deadline)?;
        row += 1;
    }
    let n = rows.len();
    let n_u128 = u128::try_from(n).map_err(|error| error.to_string())?;
    let chol_work = usize::try_from(n_u128 * (n_u128 + 1) * (n_u128 + 2) / 6)
        .map_err(|_| "Surrogate work counter overflow.")?;
    charge(work, chol_work, deadline)?;
    let chol = crate::dense_linalg::CholeskyFactor::from_rows_f64(
        &gram,
        "Ridge system is not numerically positive definite.",
    )?;
    charge(work, 0, deadline)?;
    let solve_work = n
        .checked_mul(n.saturating_add(1))
        .ok_or("Surrogate work counter overflow.")?;
    let mut a = Vec::with_capacity(output_basis.len());
    let mut b = Vec::with_capacity(output_basis.len());
    for direction in output_basis {
        let mut coefficients = Vec::with_capacity(rows.len());
        for row in rows {
            coefficients.push(
                row.target
                    .iter()
                    .zip(&direction)
                    .map(|(&value, &basis)| value * basis)
                    .sum(),
            );
            charge(work, direction.len(), deadline)?;
        }
        charge(work, solve_work, deadline)?;
        chol.solve_in_place_f64(&mut coefficients)?;
        charge(work, 0, deadline)?;
        let mut input_factor = vec![0.0; rows[0].input.len()];
        for (row, &coefficient) in rows.iter().zip(&coefficients) {
            for (value, &input) in input_factor.iter_mut().zip(row.input) {
                *value += coefficient * f64::from(input);
            }
            charge(work, input_factor.len(), deadline)?;
        }
        charge(work, (input_factor.len() + direction.len()) * 2, deadline)?;
        a.push(narrow(input_factor)?);
        b.push(narrow(direction)?);
    }
    Ok(Solution { a, b, work: *work })
}

pub(super) fn prediction(
    input: &[f32],
    a: &[Vec<f32>],
    b: &[Vec<f32>],
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<Vec<f64>> {
    let mut prediction = vec![0.0; b[0].len()];
    for (input_factor, output_factor) in a.iter().zip(b) {
        let scalar = input_factor
            .iter()
            .zip(input)
            .map(|(&factor, &input)| f64::from(factor) * f64::from(input))
            .sum::<f64>();
        for (value, &factor) in prediction.iter_mut().zip(output_factor) {
            *value += scalar * f64::from(factor);
        }
        charge(work, input.len() + prediction.len(), deadline)?;
    }
    Ok(prediction)
}

pub(super) fn diagnostics(
    rows: &[Row],
    a: &[Vec<f32>],
    b: &[Vec<f32>],
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<serde_json::Value> {
    let mut totals = [
        (
            0_u32,
            0.0,
            0.0,
            crate::calibration_metrics::RowMetricsAccumulator::new(),
        ),
        (
            0_u32,
            0.0,
            0.0,
            crate::calibration_metrics::RowMetricsAccumulator::new(),
        ),
    ];
    for row in rows {
        let prediction = prediction(&row.input, a, b, deadline, work)?;
        let target: Vec<f64> = row.target.iter().copied().map(f64::from).collect();
        let squared_error = prediction
            .iter()
            .zip(&target)
            .map(|(&value, &target)| (value - target).powi(2))
            .sum::<f64>();
        let energy = target.iter().map(|&value| value.powi(2)).sum::<f64>();
        charge(work, row.target.len() * 2, deadline)?;
        let total = &mut totals[usize::from(row.split == Split::Development)];
        total.0 += 1;
        total.1 += squared_error;
        total.2 += energy;
        total.3.record_pair(&target, &prediction)?;
    }
    let mut result = serde_json::Map::new();
    for (name, (count, error, energy, replay)) in ["fit", "development"].into_iter().zip(totals) {
        if !error.is_finite() || !energy.is_finite() {
            return Err("Nonfinite exported-factor diagnostics.".into());
        }
        let cells = f64::from(count)
            * f64::from(u32::try_from(rows[0].target.len()).map_err(|error| error.to_string())?);
        let summary = replay.finish();
        result.insert(
            name.into(),
            serde_json::json!({
                "rows": count,
                "meanSquaredError": error / cells,
                "zeroBranchMeanSquaredError": energy / cells,
                "relativeSquaredError": if energy > 0.0 { Some(error / energy) } else { None },
                "worstRowRelativeL2Error": summary.worst_row_relative_l2_error,
                "meanCosineSimilarity": summary.mean_cosine_similarity,
                "minCosineSimilarity": summary.min_cosine_similarity,
                "meanOutputEnergyEntropy": summary.mean_candidate_energy_entropy,
                "meanOutputCoordinateCoverage": summary.mean_candidate_coordinate_coverage
            }),
        );
    }
    Ok(result.into())
}
