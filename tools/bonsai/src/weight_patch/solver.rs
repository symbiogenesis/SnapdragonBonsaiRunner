//! Bounded primal-dual fitting with preconditioned restarted PDLP, active-set
//! coordinate polishing, AlphaEdit preserve null-space projection, and an
//! independently evaluated numerical gap certificate.
#![expect(
    clippy::suboptimal_flops,
    reason = "The PDLP/PDHG recurrences and conservative error bounds retain explicit multiplication/addition rounding."
)]

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// LP solver algorithm mode for sparse weight-patch fitting.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum SolverMode {
    /// Pock-Chambolle diagonally preconditioned, restarted PDLP with adaptive
    /// primal-dual balancing and active-set coordinate polishing.
    #[default]
    PdlpPreconditioned,
    /// Legacy unpreconditioned Chambolle-Pock PDHG baseline.
    VanillaPdhg,
}

#[derive(Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) lambda: f64,
    pub(crate) target_penalty: f64,
    pub(crate) preserve_penalty: f64,
    pub(crate) delta: f64,
    pub(crate) epsilon: f64,
    pub(crate) max_iterations: u32,
    pub(crate) relative_gap_tolerance: f64,
    pub(crate) budget: Duration,
    pub(crate) solver_mode: SolverMode,
    pub(crate) null_space_preserve_ridge: Option<f64>,
}

pub(crate) struct Row<'a> {
    pub(crate) target: bool,
    pub(crate) activation: &'a [f32],
}

pub(crate) struct Certificate {
    pub(crate) primal: f64,
    pub(crate) dual: f64,
    pub(crate) relative_gap: f64,
    pub(crate) dual_gradient_max: f64,
    pub(crate) dual_weights: Vec<f64>,
}

/// Exact diagnostics from AlphaEdit preserve null-space projection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NullSpaceDiagnostics {
    pub(crate) projected: bool,
    pub(crate) preserve_rows: usize,
    pub(crate) max_preserve_dot_before: f64,
    pub(crate) max_preserve_dot_after: f64,
}

pub(crate) struct Solution {
    pub(crate) factors: Vec<f32>,
    pub(crate) certificate: Certificate,
    pub(crate) iterations: u32,
    pub(crate) status: &'static str,
    pub(crate) solver_mode: SolverMode,
    pub(crate) restarts: u32,
    pub(crate) active_support_count: usize,
    pub(crate) polished: bool,
    pub(crate) null_space_projected: bool,
    pub(crate) null_space_diagnostics: Option<NullSpaceDiagnostics>,
}

fn dot(row: &[f32], values: &[f64]) -> f64 {
    row.iter()
        .zip(values)
        .map(|(&left, &right)| f64::from(left) * right)
        .sum()
}

fn transpose(rows: &[Row<'_>], dual: &[f64], output: &mut [f64]) {
    output.fill(0.0);
    for (row, &weight) in rows.iter().zip(dual) {
        if weight == 0.0 {
            continue;
        }
        for (value, &activation) in output.iter_mut().zip(row.activation) {
            *value += weight * f64::from(activation);
        }
    }
}

fn shrink(value: f64, threshold: f64) -> f64 {
    value.signum() * (value.abs() - threshold).max(0.0)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Export is explicitly F32; each rounded value is checked and recertified."
)]
fn exported(values: &[f64]) -> Result<Vec<f32>, String> {
    values
        .iter()
        .map(|&value| {
            let rounded = value as f32;
            if !rounded.is_finite() {
                return Err("The fit produced a nonfinite F32 coefficient.".into());
            }
            Ok(rounded)
        })
        .collect()
}

fn certificate_with_offsets(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    factors: &[f32],
    dual: &[f64],
    controls: Controls,
    gradient: &mut [f64],
) -> Result<Certificate, String> {
    let values: Vec<_> = factors.iter().copied().map(f64::from).collect();
    let width = u32::try_from(values.len()).map_err(|error| error.to_string())?;
    let steps = 2.0 * f64::from(width) + 4.0;
    let dot_gamma = steps * f64::EPSILON / (1.0 - steps * f64::EPSILON);
    let mut primal =
        controls.lambda * values.iter().map(|value| value.abs()).sum::<f64>() * (1.0 + dot_gamma);
    for (index, row) in rows.iter().enumerate() {
        let push = dot(row.activation, &values);
        let absolute = row
            .activation
            .iter()
            .zip(&values)
            .map(|(&activation, value)| (f64::from(activation) * value).abs())
            .sum::<f64>();
        let custom_offset = offsets.map(|vals| vals[index]);
        let dot_error = match custom_offset {
            Some(off) => dot_gamma * (absolute + off.abs()),
            None => dot_gamma * absolute,
        };
        primal += if row.target {
            let target_offset = custom_offset.unwrap_or(controls.delta);
            controls.target_penalty * (push + target_offset + dot_error).max(0.0)
        } else {
            let center = custom_offset.unwrap_or(0.0);
            controls.preserve_penalty
                * ((push - center).abs() + dot_error - controls.epsilon).max(0.0)
        };
    }
    let terms = u32::try_from(rows.len()).map_err(|error| error.to_string())?;
    let arithmetic_steps = 2.0 * f64::from(terms) + 4.0;
    let gamma = arithmetic_steps * f64::EPSILON / (1.0 - arithmetic_steps * f64::EPSILON);
    primal *= 1.0 + gamma;
    let gradient_bound = |weights: &[f64], gradient: &mut [f64]| {
        transpose(rows, weights, gradient);
        let mut absolute_sums = vec![0.0; gradient.len()];
        for (row, &weight) in rows.iter().zip(weights) {
            if weight == 0.0 {
                continue;
            }
            for (sum, &activation) in absolute_sums.iter_mut().zip(row.activation) {
                *sum += (f64::from(activation) * weight).abs();
            }
        }
        gradient
            .iter()
            .zip(absolute_sums)
            .enumerate()
            .filter(|(idx, _)| support_mask.is_none_or(|mask| mask[*idx]))
            .map(|(_, (value, absolute))| value.abs() + gamma * absolute)
            .fold(0.0, f64::max)
    };
    let maximum = gradient_bound(dual, gradient);
    // A small inward margin keeps the evaluated dual inside the L-infinity ball,
    // backing off slightly if large-magnitude cancellations shift the rounded dot product.
    let mut margin = 1.0 - 64.0 * f64::EPSILON;
    let mut dual_weights = Vec::new();
    let mut dual_gradient_max = f64::INFINITY;
    for _ in 0..4 {
        let scale = (controls.lambda / maximum.max(controls.lambda)).min(1.0) * margin;
        dual_weights = dual.iter().map(|value| value * scale).collect();
        dual_gradient_max = gradient_bound(&dual_weights, gradient);
        if dual_gradient_max <= controls.lambda {
            break;
        }
        margin *= (controls.lambda / dual_gradient_max) * (1.0 - 1e-12);
    }
    if dual_gradient_max > controls.lambda {
        return Err("The rounded dual is outside its conservative feasibility bound.".into());
    }
    let contributions: Vec<_> = rows
        .iter()
        .zip(&dual_weights)
        .enumerate()
        .map(|(index, (row, &value))| {
            let custom_offset = offsets.map(|vals| vals[index]);
            if row.target {
                let target_offset = custom_offset.unwrap_or(controls.delta);
                target_offset * value
            } else {
                let center = custom_offset.unwrap_or(0.0);
                -center * value - controls.epsilon * value.abs()
            }
        })
        .collect();
    let absolute = contributions.iter().map(|value| value.abs()).sum::<f64>();
    let lower = contributions.iter().sum::<f64>() - gamma * absolute;
    let lower = if lower > 0.0 {
        lower
    } else {
        dual_weights.fill(0.0);
        dual_gradient_max = 0.0;
        0.0
    };
    let relative_gap = (primal - lower).max(0.0) / (1.0 + primal.abs() + lower.abs());
    if !primal.is_finite() || !lower.is_finite() || !relative_gap.is_finite() {
        return Err("The LP numerical certificate became nonfinite.".into());
    }
    if lower > primal + 1e-10 * (1.0 + primal.abs()) {
        return Err("The evaluated dual bound exceeds the primal objective.".into());
    }
    Ok(Certificate {
        primal,
        dual: lower,
        relative_gap,
        dual_gradient_max,
        dual_weights,
    })
}

/// Re-evaluate the solver's numerical gap on the actual coefficients after
/// storage-dtype round trip. The dual belongs to the same solved operator,
/// offsets, mask and controls; a second feasibility projection is conservative.
pub(crate) fn recertify_stored_factors(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    factors: &[f32],
    solved: &Solution,
    controls: Controls,
) -> Result<Certificate, String> {
    let width = solved.factors.len();
    if factors.len() != width
        || rows.len() != solved.certificate.dual_weights.len()
        || rows.iter().any(|row| row.activation.len() != width)
        || offsets.is_some_and(|offsets| offsets.len() != rows.len())
        || support_mask.is_some_and(|mask| mask.len() != width)
        || factors.iter().enumerate().any(|(idx, factor)| {
            !factor.is_finite() || (*factor != 0.0 && support_mask.is_some_and(|mask| !mask[idx]))
        })
    {
        return Err("Stored LP factors differ from the solved geometry or support mask.".into());
    }
    certificate_with_offsets(
        rows,
        offsets,
        support_mask,
        factors,
        &solved.certificate.dual_weights,
        controls,
        &mut vec![0.0; width],
    )
}

fn masked_dot(row: &[f32], values: &[f64], support_mask: Option<&[bool]>) -> f64 {
    row.iter()
        .zip(values)
        .enumerate()
        .filter(|(j, _)| support_mask.is_none_or(|mask| mask[*j]))
        .map(|(_, (&left, &right))| f64::from(left) * right)
        .sum()
}

/// Projects `values` onto the null space of nonzero preserve rows `H_P` via
/// `v <- v - H_P^T (H_P H_P^T + ridge * I)^{-1} (H_P v)`.
pub(crate) fn project_preserve_null_space(
    rows: &[Row<'_>],
    values: &mut [f64],
    support_mask: Option<&[bool]>,
    ridge: f64,
) -> Result<NullSpaceDiagnostics, String> {
    if !ridge.is_finite() || ridge < 0.0 {
        return Err("AlphaEdit nullSpacePreserveRidge must be finite and nonnegative.".into());
    }
    if let Some(mask) = support_mask
        && mask.len() != values.len()
    {
        return Err("AlphaEdit supportMask width must match values width.".into());
    }
    let preserve_rows: Vec<&[f32]> = rows
        .iter()
        .filter(|row| !row.target)
        .map(|row| row.activation)
        .collect();
    if preserve_rows.is_empty() {
        return Ok(NullSpaceDiagnostics {
            projected: false,
            preserve_rows: 0,
            max_preserve_dot_before: 0.0,
            max_preserve_dot_after: 0.0,
        });
    }
    let max_preserve_dot_before = preserve_rows
        .iter()
        .map(|row| masked_dot(row, values, support_mask).abs())
        .fold(0.0, f64::max);

    let active_preserve: Vec<&[f32]> = preserve_rows
        .iter()
        .copied()
        .filter(|row| {
            row.iter()
                .enumerate()
                .any(|(j, &v)| support_mask.is_none_or(|mask| mask[j]) && v != 0.0)
        })
        .collect();
    if active_preserve.is_empty() {
        return Ok(NullSpaceDiagnostics {
            projected: false,
            preserve_rows: preserve_rows.len(),
            max_preserve_dot_before,
            max_preserve_dot_after: max_preserve_dot_before,
        });
    }

    let m_p = active_preserve.len();
    let mut gram = vec![0.0_f64; m_p * m_p];
    for i in 0..m_p {
        for j in i..m_p {
            let entry: f64 = active_preserve[i]
                .iter()
                .zip(active_preserve[j])
                .enumerate()
                .filter(|(idx, _)| support_mask.is_none_or(|mask| mask[*idx]))
                .map(|(_, (&a, &b))| f64::from(a) * f64::from(b))
                .sum();
            if !entry.is_finite() {
                return Err("Nonfinite entry in AlphaEdit preserve Gram matrix.".into());
            }
            gram[i * m_p + j] = entry;
            gram[j * m_p + i] = entry;
        }
        gram[i * m_p + i] += ridge;
    }
    let chol = crate::dense_linalg::CholeskyFactor::from_row_major_f64(
        &gram,
        m_p,
        "AlphaEdit preserve Gram matrix is not numerically positive definite; supply a positive nullSpacePreserveRidge.",
    )?;

    let mut coeffs: Vec<f64> = active_preserve
        .iter()
        .map(|row| masked_dot(row, values, support_mask))
        .collect();
    chol.solve_in_place_f64(&mut coeffs)?;

    for (row, &weight) in active_preserve.iter().zip(&coeffs) {
        if !weight.is_finite() {
            return Err("Nonfinite projection weight in AlphaEdit preserve projection.".into());
        }
        for (j, (dst, &act)) in values.iter_mut().zip(*row).enumerate() {
            if support_mask.is_some_and(|mask| !mask[j]) {
                continue;
            }
            *dst -= weight * f64::from(act);
            if !dst.is_finite() {
                return Err("Nonfinite coefficient after AlphaEdit preserve projection.".into());
            }
        }
    }

    let max_preserve_dot_after = preserve_rows
        .iter()
        .map(|row| masked_dot(row, values, support_mask).abs())
        .fold(0.0, f64::max);

    Ok(NullSpaceDiagnostics {
        projected: true,
        preserve_rows: preserve_rows.len(),
        max_preserve_dot_before,
        max_preserve_dot_after,
    })
}

/// Exact 1D global minimizer of the convex piecewise-linear objective along coordinate `coord`.
fn solve_1d_coordinate(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    row_dots: &[f64],
    coord: usize,
    current_x: f64,
    controls: Controls,
    kinks: &mut Vec<(f64, f64)>,
) -> f64 {
    kinks.clear();
    kinks.push((0.0, 2.0 * controls.lambda));
    let mut slope = -controls.lambda;

    for (i, row) in rows.iter().enumerate() {
        let h = f64::from(row.activation[coord]);
        if h == 0.0 {
            continue;
        }
        let c = row_dots[i] - h * current_x;
        let abs_h = h.abs();
        if row.target {
            let target_offset = offsets.map_or(controls.delta, |vals| vals[i]);
            let kink = -(c + target_offset) / h;
            if kink.is_finite() {
                if h < 0.0 {
                    slope += controls.target_penalty * h;
                }
                kinks.push((kink, controls.target_penalty * abs_h));
            }
        } else {
            let center = offsets.map_or(0.0, |vals| vals[i]);
            let b1 = (-controls.epsilon - c + center) / h;
            let b2 = (controls.epsilon - c + center) / h;
            if b1.is_finite() && b2.is_finite() {
                slope -= controls.preserve_penalty * abs_h;
                let jump = controls.preserve_penalty * abs_h;
                kinks.push((b1, jump));
                kinks.push((b2, jump));
            }
        }
    }

    kinks.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut left_opt = kinks[0].0;
    let mut found_left = false;
    let mut right_opt = kinks[kinks.len() - 1].0;
    let slope_tol =
        1e-13 * (controls.lambda + controls.target_penalty + controls.preserve_penalty).max(1.0);

    let mut idx = 0;
    while idx < kinks.len() {
        let x_pos = kinks[idx].0;
        let mut total_jump = 0.0_f64;
        while idx < kinks.len() && (kinks[idx].0 - x_pos).abs() <= 1e-15 * (1.0 + x_pos.abs()) {
            total_jump += kinks[idx].1;
            idx += 1;
        }
        slope += total_jump;
        if !found_left && slope >= -slope_tol {
            left_opt = x_pos;
            found_left = true;
        }
        if found_left && slope > slope_tol {
            right_opt = x_pos;
            break;
        }
    }

    if !found_left {
        return kinks[kinks.len() - 1].0;
    }
    if (left_opt..=right_opt).contains(&0.0) || left_opt.abs() <= 1e-15 {
        return 0.0;
    }
    if (left_opt..=right_opt).contains(&current_x) {
        return current_x;
    }
    left_opt
}

fn polish_active_set(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    controls: Controls,
    base_values: &[f64],
    base_dual: &[f64],
    base_cert: &Certificate,
    started: Instant,
    gradient: &mut [f64],
) -> Result<Option<(Vec<f64>, Certificate)>, String> {
    let cap = 2 * rows.len().max(16);
    let mut active: Vec<usize> = base_values
        .iter()
        .enumerate()
        .filter(|&(j, &v)| v.abs() > 0.0 && support_mask.is_none_or(|mask| mask[j]))
        .map(|(j, _)| j)
        .collect();
    if active.is_empty() {
        return Ok(None);
    }

    let mut candidate = base_values.to_vec();
    if active.len() > cap {
        active.sort_by(|&left, &right| {
            candidate[right]
                .abs()
                .total_cmp(&candidate[left].abs())
                .then_with(|| left.cmp(&right))
        });
        for &dropped in &active[cap..] {
            candidate[dropped] = 0.0;
        }
        active.truncate(cap);
    }
    active.sort_unstable();

    let mut row_dots: Vec<f64> = rows
        .iter()
        .map(|row| dot(row.activation, &candidate))
        .collect();
    let mut kinks = Vec::with_capacity(1 + 2 * rows.len());

    for _sweep in 0..16 {
        if started.elapsed() >= controls.budget {
            break;
        }
        let mut max_delta = 0.0_f64;
        for &coord in &active {
            let old_x = candidate[coord];
            let new_x =
                solve_1d_coordinate(rows, offsets, &row_dots, coord, old_x, controls, &mut kinks);
            let new_x = if new_x.abs() <= 1e-15 { 0.0 } else { new_x };
            let delta = new_x - old_x;
            if delta.abs() > 1e-15 && new_x.is_finite() {
                for (row_dot, row) in row_dots.iter_mut().zip(rows) {
                    let h = f64::from(row.activation[coord]);
                    if h != 0.0 {
                        *row_dot += h * delta;
                    }
                }
                candidate[coord] = new_x;
                max_delta = max_delta.max(delta.abs());
            }
        }
        if max_delta <= 1e-12 {
            break;
        }
    }

    let factors = exported(&candidate)?;
    let polished_cert = certificate_with_offsets(
        rows,
        offsets,
        support_mask,
        &factors,
        base_dual,
        controls,
        gradient,
    )?;
    if polished_cert.primal < base_cert.primal
        && polished_cert.relative_gap <= base_cert.relative_gap
        && polished_cert.dual_gradient_max <= controls.lambda
    {
        Ok(Some((candidate, polished_cert)))
    } else {
        Ok(None)
    }
}

fn solve_vanilla_pdhg(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    controls: Controls,
    norm: f64,
    cells: u64,
    started: Instant,
) -> Result<(Vec<f64>, Vec<f64>, u32, &'static str), String> {
    const MAX_CELL_VISITS: u64 = 500_000_000;
    let width = rows[0].activation.len();
    let mut values = vec![0.0; width];
    let mut extrapolated = values.clone();
    let mut dual = vec![0.0; rows.len()];
    let mut gradient = values.clone();
    let mut iterations = 0;
    let mut status = "iteration-limit";
    let step = 0.99 / norm;

    for iteration in 1..=controls.max_iterations {
        if started.elapsed() >= controls.budget {
            status = "time-limit";
            break;
        }
        if cells.saturating_mul(u64::from(iteration)).saturating_mul(4) > MAX_CELL_VISITS {
            status = "work-limit";
            break;
        }
        for (i, (row, value)) in rows.iter().zip(&mut dual).enumerate() {
            let next = *value + step * dot(row.activation, &extrapolated);
            *value = if row.target {
                let target_offset = offsets.map_or(controls.delta, |vals| vals[i]);
                (next + step * target_offset).clamp(0.0, controls.target_penalty)
            } else {
                let center = offsets.map_or(0.0, |vals| vals[i]);
                shrink(next - step * center, step * controls.epsilon)
                    .clamp(-controls.preserve_penalty, controls.preserve_penalty)
            };
        }
        transpose(rows, &dual, &mut gradient);
        for (j, ((value, extrapolated), &grad)) in values
            .iter_mut()
            .zip(&mut extrapolated)
            .zip(&gradient)
            .enumerate()
        {
            if support_mask.is_some_and(|mask| !mask[j]) {
                *value = 0.0;
                *extrapolated = 0.0;
                continue;
            }
            let previous = *value;
            *value = shrink(previous - step * grad, step * controls.lambda);
            *extrapolated = 2.0 * *value - previous;
        }
        iterations = iteration;
        if iteration % 25 == 0 || iteration == controls.max_iterations {
            let factors = exported(&values)?;
            let evaluated = certificate_with_offsets(
                rows,
                offsets,
                support_mask,
                &factors,
                &dual,
                controls,
                &mut gradient,
            )?;
            if evaluated.relative_gap <= controls.relative_gap_tolerance {
                status = "converged";
                break;
            }
        }
    }
    Ok((values, dual, iterations, status))
}

fn evaluate_pdlp_candidate<'a>(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    values: &'a [f64],
    dual: &'a [f64],
    avg_values: &'a [f64],
    avg_dual: &'a [f64],
    epoch_iters: u32,
    controls: Controls,
    gradient: &mut [f64],
) -> Result<(&'a [f64], &'a [f64], Certificate), String> {
    let cur_factors = exported(values)?;
    let cur_cert = certificate_with_offsets(
        rows,
        offsets,
        support_mask,
        &cur_factors,
        dual,
        controls,
        gradient,
    )?;

    let use_avg = if epoch_iters > 1 {
        let avg_factors = exported(avg_values)?;
        let avg_cert = certificate_with_offsets(
            rows,
            offsets,
            support_mask,
            &avg_factors,
            avg_dual,
            controls,
            gradient,
        )?;
        let avg_better = avg_cert.relative_gap < cur_cert.relative_gap
            || (avg_cert.relative_gap == cur_cert.relative_gap
                && avg_cert.primal < cur_cert.primal);
        if avg_better { Some(avg_cert) } else { None }
    } else {
        None
    };

    Ok(match use_avg {
        Some(avg_cert) => (avg_values, avg_dual, avg_cert),
        None => (values, dual, cur_cert),
    })
}

fn update_best_pdlp_candidate(
    cand_values: &[f64],
    cand_dual: &[f64],
    cand_cert: Certificate,
    best_values: &mut [f64],
    best_dual: &mut [f64],
    best_cert: &mut Option<Certificate>,
) {
    let is_new_best = best_cert.as_ref().is_none_or(|prev| {
        cand_cert.relative_gap < prev.relative_gap
            || (cand_cert.relative_gap == prev.relative_gap && cand_cert.primal < prev.primal)
    });
    if is_new_best {
        best_values.copy_from_slice(cand_values);
        best_dual.copy_from_slice(cand_dual);
        *best_cert = Some(cand_cert);
    }
}

struct PdlpState {
    values: Vec<f64>,
    dual: Vec<f64>,
    best_cert: Certificate,
    iterations: u32,
    restarts: u32,
    status: &'static str,
}

fn solve_pdlp_preconditioned(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    controls: Controls,
    cells: u64,
    started: Instant,
) -> Result<PdlpState, String> {
    const MAX_CELL_VISITS: u64 = 500_000_000;
    const CHECK_INTERVAL: u32 = 25;
    const STEP_SAFETY: f64 = 0.95;

    let width = rows[0].activation.len();
    let m = rows.len();

    // Iterative L-inf Ruiz equilibration followed by Pock-Chambolle diagonal scaling
    // on H_tilde = diag(d_r) * H * diag(d_c) preserves ||Sigma^{1/2} H T^{1/2}||_2 <= STEP_SAFETY.
    let mut d_r = vec![1.0_f64; m];
    let mut d_c = vec![1.0_f64; width];
    let mut row_inf = vec![0.0_f64; m];
    let mut col_inf = vec![0.0_f64; width];
    for _ruiz in 0..8 {
        row_inf.fill(0.0);
        col_inf.fill(0.0);
        for (i, row) in rows.iter().enumerate() {
            let dr = d_r[i];
            for (j, &val) in row.activation.iter().enumerate() {
                if support_mask.is_some_and(|mask| !mask[j]) {
                    continue;
                }
                let scaled = (dr * f64::from(val) * d_c[j]).abs();
                if scaled > row_inf[i] {
                    row_inf[i] = scaled;
                }
                if scaled > col_inf[j] {
                    col_inf[j] = scaled;
                }
            }
        }
        for (dr, &r_norm) in d_r.iter_mut().zip(&row_inf) {
            if r_norm > 1e-12 {
                *dr /= r_norm.sqrt();
            }
        }
        for (dc, &c_norm) in d_c.iter_mut().zip(&col_inf) {
            if c_norm > 1e-12 {
                *dc /= c_norm.sqrt();
            }
        }
    }

    let mut col_l1_tilde = vec![0.0_f64; width];
    let mut row_l1_tilde = vec![0.0_f64; m];
    for (i, row) in rows.iter().enumerate() {
        let dr = d_r[i];
        let mut r_sum = 0.0_f64;
        for (j, &val) in row.activation.iter().enumerate() {
            if support_mask.is_some_and(|mask| !mask[j]) {
                continue;
            }
            let a = (dr * f64::from(val) * d_c[j]).abs();
            col_l1_tilde[j] += a;
            r_sum += a;
        }
        row_l1_tilde[i] = r_sum;
    }
    let max_col_l1 = col_l1_tilde.iter().copied().fold(0.0_f64, f64::max);
    let max_row_l1 = row_l1_tilde.iter().copied().fold(0.0_f64, f64::max);
    let col_eps = (max_col_l1 * 1e-12).max(1e-12);
    let row_eps = (max_row_l1 * 1e-12).max(1e-12);

    let mut omega = 1.0_f64;
    let mut tau = vec![0.0_f64; width];
    let mut sigma = vec![0.0_f64; m];
    let update_steps = |omega: f64, tau: &mut [f64], sigma: &mut [f64]| {
        for (j, dst) in tau.iter_mut().enumerate() {
            *dst = if support_mask.is_some_and(|mask| !mask[j]) || col_l1_tilde[j] == 0.0 {
                0.0
            } else {
                STEP_SAFETY * omega * (d_c[j] * d_c[j]) / col_l1_tilde[j].max(col_eps)
            };
        }
        for (i, dst) in sigma.iter_mut().enumerate() {
            *dst = STEP_SAFETY * (d_r[i] * d_r[i]) / (omega * row_l1_tilde[i].max(row_eps));
        }
    };
    update_steps(omega, &mut tau, &mut sigma);

    let mut values = vec![0.0_f64; width];
    let mut extrapolated = vec![0.0_f64; width];
    let mut dual = vec![0.0_f64; m];
    let mut gradient = vec![0.0_f64; width];

    let mut anchor_values = values.clone();
    let mut anchor_dual = dual.clone();
    let mut avg_values = values.clone();
    let mut avg_dual = dual.clone();
    let mut epoch_iters = 0_u32;
    let mut restarts = 0_u32;
    let mut last_restart_gap: Option<f64> = None;
    let mut prev_check_gap: Option<f64> = None;

    let mut best_values = values.clone();
    let mut best_dual = dual.clone();
    let mut best_cert: Option<Certificate> = None;
    let mut iterations = 0_u32;
    let mut last_checked_iter = 0_u32;
    let mut status = "iteration-limit";

    for iteration in 1..=controls.max_iterations {
        if started.elapsed() >= controls.budget {
            status = "time-limit";
            break;
        }
        if cells.saturating_mul(u64::from(iteration)).saturating_mul(4) > MAX_CELL_VISITS {
            status = "work-limit";
            break;
        }

        for (i, (row, value)) in rows.iter().zip(&mut dual).enumerate() {
            let s_i = sigma[i];
            let push = dot(row.activation, &extrapolated);
            *value = if row.target {
                let target_offset = offsets.map_or(controls.delta, |vals| vals[i]);
                (*value + s_i * (push + target_offset)).clamp(0.0, controls.target_penalty)
            } else {
                let center = offsets.map_or(0.0, |vals| vals[i]);
                shrink(*value + s_i * (push - center), s_i * controls.epsilon)
                    .clamp(-controls.preserve_penalty, controls.preserve_penalty)
            };
        }
        transpose(rows, &dual, &mut gradient);
        for (j, (((value, ext), &grad), &t_j)) in values
            .iter_mut()
            .zip(&mut extrapolated)
            .zip(&gradient)
            .zip(&tau)
            .enumerate()
        {
            if t_j == 0.0 || support_mask.is_some_and(|mask| !mask[j]) {
                *value = 0.0;
                *ext = 0.0;
                continue;
            }
            let previous = *value;
            let next = shrink(previous - t_j * grad, t_j * controls.lambda);
            *value = next;
            *ext = 2.0 * next - previous;
        }

        epoch_iters += 1;
        let inv_t = 1.0 / f64::from(epoch_iters);
        for (avg, &cur) in avg_values.iter_mut().zip(&values) {
            *avg += (cur - *avg) * inv_t;
        }
        for (avg, &cur) in avg_dual.iter_mut().zip(&dual) {
            *avg += (cur - *avg) * inv_t;
        }

        iterations = iteration;
        if iteration % CHECK_INTERVAL == 0 || iteration == controls.max_iterations {
            last_checked_iter = iteration;
            let (cand_values, cand_dual, cand_cert) = evaluate_pdlp_candidate(
                rows,
                offsets,
                support_mask,
                &values,
                &dual,
                &avg_values,
                &avg_dual,
                epoch_iters,
                controls,
                &mut gradient,
            )?;
            let cand_gap = cand_cert.relative_gap;
            update_best_pdlp_candidate(
                cand_values,
                cand_dual,
                cand_cert,
                &mut best_values,
                &mut best_dual,
                &mut best_cert,
            );
            let best_gap = best_cert.as_ref().map_or(f64::INFINITY, |c| c.relative_gap);
            if best_gap <= controls.relative_gap_tolerance {
                status = "converged";
                break;
            }

            if iteration < controls.max_iterations {
                let ref_gap = *last_restart_gap.get_or_insert(cand_gap);
                let sufficient = cand_gap <= 0.25 * ref_gap;
                let oscillating = epoch_iters >= 2 * CHECK_INTERVAL
                    && prev_check_gap
                        .is_some_and(|prev| cand_gap > prev && cand_gap <= 0.9 * ref_gap);
                let periodic = epoch_iters >= 100;

                if sufficient || oscillating || periodic {
                    let (restart_values, restart_dual, restart_gap) = if cand_gap > best_gap {
                        (best_values.as_slice(), best_dual.as_slice(), best_gap)
                    } else {
                        (cand_values, cand_dual, cand_gap)
                    };
                    let mut dv_sq = 0.0_f64;
                    for j in 0..width {
                        if support_mask.is_some_and(|mask| !mask[j]) {
                            continue;
                        }
                        let dv = cand_values[j] - anchor_values[j];
                        dv_sq += (col_l1_tilde[j].max(col_eps) / (d_c[j] * d_c[j])) * dv * dv;
                    }
                    let mut dy_sq = 0.0_f64;
                    for i in 0..m {
                        let dy = cand_dual[i] - anchor_dual[i];
                        dy_sq += (row_l1_tilde[i].max(row_eps) / (d_r[i] * d_r[i])) * dy * dy;
                    }
                    let dv_norm = dv_sq.sqrt();
                    let dy_norm = dy_sq.sqrt();
                    if dv_norm > 1e-12 && dy_norm > 1e-12 {
                        let omega_target = (dv_norm / dy_norm).clamp(1e-6, 1e6);
                        omega = (0.5 * omega_target.ln() + 0.5 * omega.ln())
                            .exp()
                            .clamp(1e-6, 1e6);
                        update_steps(omega, &mut tau, &mut sigma);
                    }

                    let next_v = restart_values.to_vec();
                    let next_y = restart_dual.to_vec();
                    values.copy_from_slice(&next_v);
                    extrapolated.copy_from_slice(&next_v);
                    dual.copy_from_slice(&next_y);
                    anchor_values.copy_from_slice(&next_v);
                    anchor_dual.copy_from_slice(&next_y);
                    avg_values.copy_from_slice(&next_v);
                    avg_dual.copy_from_slice(&next_y);
                    epoch_iters = 0;
                    last_restart_gap = Some(restart_gap);
                    prev_check_gap = None;
                    restarts += 1;
                } else {
                    prev_check_gap = Some(cand_gap);
                }
            }
        }
    }

    if iterations > 0 && iterations != last_checked_iter {
        let (cand_values, cand_dual, cand_cert) = evaluate_pdlp_candidate(
            rows,
            offsets,
            support_mask,
            &values,
            &dual,
            &avg_values,
            &avg_dual,
            epoch_iters,
            controls,
            &mut gradient,
        )?;
        update_best_pdlp_candidate(
            cand_values,
            cand_dual,
            cand_cert,
            &mut best_values,
            &mut best_dual,
            &mut best_cert,
        );
    }

    let final_cert = match best_cert {
        Some(cert) => cert,
        None => {
            let factors = exported(&best_values)?;
            certificate_with_offsets(
                rows,
                offsets,
                support_mask,
                &factors,
                &best_dual,
                controls,
                &mut gradient,
            )?
        }
    };

    Ok(PdlpState {
        values: best_values,
        dual: best_dual,
        best_cert: final_cert,
        iterations,
        restarts,
        status,
    })
}

/// Solves the L1 plus target/preservation hinge LP with optional per-row offsets
/// and optional active-coordinate mask. No held-out rows enter this routine.
/// The returned certificate evaluates rounded F32 factors.
pub(crate) fn solve_lp_with_offsets(
    rows: &[Row<'_>],
    offsets: Option<&[f64]>,
    support_mask: Option<&[bool]>,
    controls: Controls,
) -> Result<Solution, String> {
    let started = Instant::now();
    let width = rows.first().ok_or("The fit has no rows.")?.activation.len();
    if width == 0
        || rows.iter().any(|row| {
            row.activation.len() != width || row.activation.iter().any(|value| !value.is_finite())
        })
    {
        return Err("LP rows must have matching finite nonempty activations.".into());
    }
    if let Some(offs) = offsets {
        if offs.len() != rows.len() || offs.iter().any(|value| !value.is_finite()) {
            return Err("LP row offsets must match row count and be finite.".into());
        }
    }
    if let Some(mask) = support_mask {
        if mask.len() != width {
            return Err("LP support mask width must match activation width.".into());
        }
    }
    let cells = u64::try_from(width)
        .ok()
        .and_then(|w| u64::try_from(rows.len()).ok()?.checked_mul(w))
        .ok_or("LP shape overflows its work bound.")?;

    let norm = rows
        .iter()
        .flat_map(|row| row.activation.iter().enumerate())
        .filter(|&(j, _)| support_mask.is_none_or(|mask| mask[j]))
        .map(|(_, &value)| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt();
    let mut gradient = vec![0.0; width];
    // A zero operator has a known optimum at the zero patch, but cannot supply
    // the requested activation-dependent correction.
    if norm == 0.0 {
        let factors = vec![0.0; width];
        let dual: Vec<f64> = rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let custom_offset = offsets.map(|vals| vals[index]);
                if row.target {
                    let target_offset = custom_offset.unwrap_or(controls.delta);
                    if target_offset > 0.0 {
                        controls.target_penalty
                    } else {
                        0.0
                    }
                } else {
                    let center = custom_offset.unwrap_or(0.0);
                    if center.abs() > controls.epsilon {
                        -center.signum() * controls.preserve_penalty
                    } else {
                        0.0
                    }
                }
            })
            .collect();
        return Ok(Solution {
            certificate: certificate_with_offsets(
                rows,
                offsets,
                support_mask,
                &factors,
                &dual,
                controls,
                &mut gradient,
            )?,
            factors,
            iterations: 0,
            status: "no-op",
            solver_mode: controls.solver_mode,
            restarts: 0,
            active_support_count: 0,
            polished: false,
            null_space_projected: false,
            null_space_diagnostics: None,
        });
    }
    if !norm.is_finite() {
        return Err("LP operator norm is not finite.".into());
    }

    let (mut values, dual, iterations, mut status, restarts, mut polished, initial_cert) =
        match controls.solver_mode {
            SolverMode::VanillaPdhg => {
                let (v, d, iters, st) = solve_vanilla_pdhg(
                    rows,
                    offsets,
                    support_mask,
                    controls,
                    norm,
                    cells,
                    started,
                )?;
                (v, d, iters, st, 0, false, None)
            }
            SolverMode::PdlpPreconditioned => {
                let state = solve_pdlp_preconditioned(
                    rows,
                    offsets,
                    support_mask,
                    controls,
                    cells,
                    started,
                )?;
                (
                    state.values,
                    state.dual,
                    state.iterations,
                    state.status,
                    state.restarts,
                    false,
                    Some(state.best_cert),
                )
            }
        };

    if controls.solver_mode == SolverMode::PdlpPreconditioned
        && iterations >= 2
        && started.elapsed() < controls.budget
    {
        let base_cert = match initial_cert {
            Some(c) => c,
            None => {
                let f = exported(&values)?;
                certificate_with_offsets(
                    rows,
                    offsets,
                    support_mask,
                    &f,
                    &dual,
                    controls,
                    &mut gradient,
                )?
            }
        };
        if status == "converged" || base_cert.relative_gap <= 0.05 {
            if let Some((polished_vals, polished_cert)) = polish_active_set(
                rows,
                offsets,
                support_mask,
                controls,
                &values,
                &dual,
                &base_cert,
                started,
                &mut gradient,
            )? {
                values = polished_vals;
                polished = true;
                if polished_cert.relative_gap <= controls.relative_gap_tolerance {
                    status = "converged";
                }
            }
        }
    }

    let mut null_space_projected = false;
    let mut null_space_diagnostics = None;
    if let Some(ridge) = controls.null_space_preserve_ridge {
        let diag = project_preserve_null_space(rows, &mut values, support_mask, ridge)?;
        null_space_projected = diag.projected;
        null_space_diagnostics = Some(diag);
    }

    let factors = exported(&values)?;
    let certificate = certificate_with_offsets(
        rows,
        offsets,
        support_mask,
        &factors,
        &dual,
        controls,
        &mut gradient,
    )?;
    if null_space_projected {
        if certificate.relative_gap <= controls.relative_gap_tolerance {
            status = "converged";
        } else if status == "converged" {
            status = "null-space-projected";
        }
    }
    if status == "converged" && factors.iter().all(|value| *value == 0.0) {
        status = "no-op";
    }
    let active_support_count = factors.iter().filter(|&&value| value != 0.0).count();
    Ok(Solution {
        factors,
        certificate,
        iterations,
        status,
        solver_mode: controls.solver_mode,
        restarts,
        active_support_count,
        polished,
        null_space_projected,
        null_space_diagnostics,
    })
}

/// Clean crate-internal helper for solving the L1 sparse hinge LP.
pub(crate) fn solve_lp(rows: &[Row<'_>], controls: Controls) -> Result<Solution, String> {
    solve_lp_with_offsets(rows, None, None, controls)
}

/// PDLP/PDHG solves the L1 plus target/preservation hinge objective. No held-out rows
/// enter this routine. The returned certificate evaluates rounded F32 factors.
pub(super) fn solve(rows: &[Row<'_>], controls: Controls) -> Result<Solution, String> {
    solve_lp(rows, controls)
}

#[cfg(test)]
mod tests;
