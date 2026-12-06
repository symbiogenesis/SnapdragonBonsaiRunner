//! Replay exported factors using the scalar consumer's declared F32 rounding.

use super::{Request, Split, Totals, Value, WIDTH, solver};
use serde_json::json;
use std::time::{Duration, Instant};

pub(crate) fn check_replay_factors(
    artifact: &mut Value,
    packet: &mut Value,
) -> crate::Result<Value> {
    if artifact["kind"] != "experimental-structured-ffn-compensation-v2"
        || artifact["schemaVersion"] != 2
        || artifact["factorApplicationArithmetic"] != super::APPLICATION_ARITHMETIC
        || artifact["developmentScreen"]["passed"] != true
        || artifact["exportedFactorF64DevelopmentScreen"]["passed"] != true
        || artifact["sourceOrderF32DevelopmentScreen"]["passed"] != true
        || artifact["factors"]["layout"] != "rank-major-f32-le"
        || artifact["enabled"] != false
        || artifact["qualification"] != "unqualified-research-only"
        || artifact["behaviorQualified"] != false
        || artifact["studentExecution"]["executionProfile"] != super::STUDENT_PROFILE
        || ["source", "site", "omission"]
            .iter()
            .any(|key| artifact[*key] != packet[*key])
        || packet["studentExecution"]["graphIdentity"]
            == artifact["studentExecution"]["graphIdentity"]
    {
        return Err("Replay disagrees with the frozen artifact's source, site, profile or development screen.".into());
    }
    let rank = artifact["rank"]
        .as_u64()
        .and_then(|r| usize::try_from(r).ok())
        .filter(|r| (1..=16).contains(r))
        .ok_or("Invalid frozen recovery rank.")?;
    let mut factor = |name: &str| -> crate::Result<Vec<Vec<f32>>> {
        let rows: Vec<Vec<f32>> = serde_json::from_value(artifact["factors"][name].take())
            .map_err(|_| "Invalid frozen recovery factor.")?;
        if rows.len() != rank
            || rows
                .iter()
                .any(|row| row.len() != WIDTH || row.iter().any(|v| !v.is_finite()))
        {
            return Err("Invalid frozen recovery shape or coefficient.".into());
        }
        Ok(rows)
    };
    let factors = solver::Solution {
        a: factor("a")?,
        b: factor("b")?,
        work: 0,
    };
    if artifact["factors"]["aSha256"] != super::super::factor_hash(&factors.a)?
        || artifact["factors"]["bSha256"] != super::super::factor_hash(&factors.b)?
    {
        return Err(
            "Frozen compensation factor digest disagrees with its F32 coefficients.".into(),
        );
    }
    let mut work = 0;
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut totals = [Totals::default(); 2];
    let rows = packet["rows"]
        .as_array_mut()
        .ok_or("Missing compensated replay rows.")?;
    if !(3..=64).contains(&rows.len()) {
        return Err("Invalid compensated replay row count.".into());
    }
    for row in rows.iter_mut() {
        let mut vector = |key: &str| -> crate::Result<Vec<f32>> {
            let v: Vec<f32> =
                serde_json::from_value(row.get_mut(key).ok_or("Missing replay vector.")?.take())
                    .map_err(|_| "Invalid compensated replay vector.")?;
            if v.len() != WIDTH || v.iter().any(|v| !v.is_finite()) {
                return Err("Invalid replay vector width or value.".into());
            }
            Ok(v)
        };
        let input = vector("input")?;
        let retained = vector("retainedBranch")?;
        let actual = vector("compensatedBranch")?;
        let teacher = vector("teacherTarget")?;
        let original = vector("originalPrefixTeacherTarget")?;
        if row["sharedInputSha256"] != super::vector_hash(&input)? {
            return Err("Replay input differs from its F32 payload digest.".into());
        }
        let expected = branch(&input, &retained, &factors, deadline, &mut work)?;
        if expected
            .iter()
            .zip(&actual)
            .any(|(left, right)| left.to_bits() != right.to_bits())
        {
            return Err(
                "Replay differs from source-order F32 application of the frozen factors.".into(),
            );
        }
        let split = match row["split"].as_str() {
            Some("fit") => 0,
            Some("development") => 1,
            _ => return Err("Invalid compensated replay split.".into()),
        };
        record_row(&mut totals[split], &teacher, &retained, &original, &actual)?;
        solver::charge(&mut work, WIDTH * 6, deadline)?;
    }
    if totals[0].rows < 2 || totals[1].rows == 0 {
        return Err("Compensated replay requires fit and development observations.".into());
    }
    Ok(json!({
        "bitwiseVerifiedCompensatedRows":rows.len(),
        "developmentScreen":super::screen(&totals),
        "diagnostics":super::summarize(&totals)?,
    }))
}

#[expect(
    clippy::suboptimal_flops,
    reason = "The scalar consumer rounds every F32 product, input-order dot addition and rank-order retained-branch addition separately; FMA changes the profile."
)]
fn branch(
    input: &[f32],
    retained: &[f32],
    solution: &solver::Solution,
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<Vec<f32>> {
    let mut output = retained.to_vec();
    solver::charge(work, output.len(), deadline)?;
    for (a, b) in solution.a.iter().zip(&solution.b) {
        let mut dot = 0.0_f32;
        for (&factor, &value) in a.iter().zip(input) {
            dot += factor * value;
        }
        if !dot.is_finite() {
            return Err(
                "Nonfinite source-order F32 compensation dot; no artifact published.".into(),
            );
        }
        for (value, &factor) in output.iter_mut().zip(b) {
            *value += dot * factor;
        }
        solver::charge(work, input.len() + output.len() * 2, deadline)?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(
                "Nonfinite source-order F32 compensated branch; no artifact published.".into(),
            );
        }
    }
    Ok(output)
}

pub(super) fn diagnostics(
    request: &Request,
    solution: &solver::Solution,
    deadline: Instant,
    work: &mut u64,
) -> crate::Result<([Totals; 2], Value)> {
    let mut totals = [Totals::default(); 2];
    for row in &request.rows {
        let output = branch(&row.input, &row.retained_branch, solution, deadline, work)?;
        let total = &mut totals[usize::from(row.split == Split::Development)];
        record_row(
            total,
            &row.teacher_target,
            &row.retained_branch,
            &row.original_prefix_teacher_target,
            &output,
        )?;
        solver::charge(work, WIDTH * 6, deadline)?;
    }
    let result = super::summarize(&totals)?;
    Ok((totals, result))
}

// Shared reductions for fit diagnostics and independently re-read replay
// observations. Replay measures actual F32 arithmetic on that replay's inputs.
fn record_row(
    total: &mut Totals,
    teacher: &[f32],
    retained: &[f32],
    original: &[f32],
    output: &[f32],
) -> crate::Result<()> {
    total.rows += 1;
    let mut teacher_vec = Vec::with_capacity(teacher.len());
    let mut output_vec = Vec::with_capacity(output.len());
    for (((&teacher, &retained), &original), &output) in
        teacher.iter().zip(retained).zip(original).zip(output)
    {
        let teacher = f64::from(teacher);
        let retained = f64::from(retained);
        let original = f64::from(original);
        let output = f64::from(output);
        teacher_vec.push(teacher);
        output_vec.push(output);
        total.teacher_energy += teacher.powi(2);
        total.original_teacher_energy += original.powi(2);
        total.uncompensated_error += (teacher - retained).powi(2);
        total.compensated_error += (teacher - output).powi(2);
        total.prefix_drift += (teacher - original).powi(2);
        total.original_prefix_error += (output - original).powi(2);
    }
    total.replay_metrics.record_pair(&teacher_vec, &output_vec)
}

pub(super) fn combined_screen(algebraic: &Value, application: &Value) -> crate::Result<Value> {
    let mut result = algebraic.clone();
    let reasons = result["rejectionReasons"]
        .as_array_mut()
        .ok_or("Missing algebraic rejection reasons.")?;
    for reason in application["rejectionReasons"]
        .as_array()
        .ok_or("Missing source-order F32 rejection reasons.")?
    {
        let reason = reason
            .as_str()
            .ok_or("Malformed source-order F32 reason.")?;
        reasons.push(format!("source-order-f32-{reason}").into());
    }
    result["passed"] = (algebraic["passed"] == true && application["passed"] == true).into();
    result["requireExportedFactorF64Screen"] = true.into();
    result["requireSourceOrderF32Screen"] = true.into();
    result["factorApplicationArithmetic"] = super::APPLICATION_ARITHMETIC.into();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solution(a: Vec<Vec<f32>>, b: Vec<Vec<f32>>) -> solver::Solution {
        solver::Solution { a, b, work: 0 }
    }

    #[test]
    fn application_rejects_f64_pass_when_f32_dot_cancels() -> crate::Result<()> {
        let solution = solution(
            vec![vec![16_777_216.0, 1.0, -16_777_216.0]],
            vec![vec![1.0]],
        );
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut work = 0;
        let f64_output =
            solver::prediction(&[1.0; 3], &solution.a, &solution.b, deadline, &mut work)?;
        let f32_output = branch(&[1.0; 3], &[0.0], &solution, deadline, &mut work)?;
        assert_eq!(f64_output, [1.0]);
        assert_eq!(f32_output, [0.0]);
        let fit = Totals {
            teacher_energy: 1.0,
            original_teacher_energy: 1.0,
            ..Totals::default()
        };
        let algebraic = super::super::screen(&[fit; 2]);
        let application = super::super::screen(&[
            fit,
            Totals {
                uncompensated_error: 1.0,
                compensated_error: 1.0,
                ..fit
            },
        ]);
        let result = combined_screen(&algebraic, &application)?;
        assert_eq!(algebraic["passed"], true);
        assert_eq!(result["passed"], false);
        assert_eq!(result["requireSourceOrderF32Screen"], true);
        assert!(
            result["rejectionReasons"]
                .as_array()
                .ok_or("Missing reasons.")?
                .iter()
                .any(|reason| reason
                    == "source-order-f32-development-relative-squared-error-exceeds-limit")
        );
        Ok(())
    }

    #[test]
    fn application_rounds_each_rank_into_retained_branch() -> crate::Result<()> {
        let solution = solution(
            vec![vec![1.0], vec![1.0]],
            vec![vec![1.0], vec![-16_777_216.0]],
        );
        let output = branch(
            &[1.0],
            &[16_777_216.0],
            &solution,
            Instant::now() + Duration::from_secs(1),
            &mut 0,
        )?;
        assert_eq!(output, [0.0]);
        Ok(())
    }

    #[test]
    fn finite_factors_cannot_publish_nonfinite_f32_application() {
        let deadline = Instant::now() + Duration::from_secs(1);
        let dot_overflow = solution(vec![vec![f32::MAX]], vec![vec![1.0]]);
        assert!(branch(&[2.0], &[0.0], &dot_overflow, deadline, &mut 0).is_err());
        let branch_overflow = solution(vec![vec![1.0]], vec![vec![f32::MAX]]);
        assert!(branch(&[2.0], &[0.0], &branch_overflow, deadline, &mut 0).is_err());
        let transient_overflow = solution(
            vec![vec![1.0], vec![-1.0]],
            vec![vec![f32::MAX], vec![f32::MAX]],
        );
        assert!(branch(&[1.0], &[f32::MAX], &transient_overflow, deadline, &mut 0).is_err());
    }

    #[test]
    fn application_obeys_original_work_and_time_limits() {
        let solution = solution(vec![vec![1.0]], vec![vec![1.0]]);
        assert!(branch(&[1.0], &[0.0], &solution, Instant::now(), &mut 0).is_err());
        let mut work = solver::MAX_WORK;
        assert!(
            branch(
                &[1.0],
                &[0.0],
                &solution,
                Instant::now() + Duration::from_secs(1),
                &mut work
            )
            .is_err()
        );
    }
}
