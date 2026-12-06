//! Analytic optima exercise both the primal objective and dual feasibility.

use super::*;

fn controls() -> Controls {
    Controls {
        lambda: 1.0,
        target_penalty: 2.0,
        preserve_penalty: 2.0,
        delta: 1.0,
        epsilon: 0.0,
        max_iterations: 5_000,
        relative_gap_tolerance: 1e-6,
        budget: Duration::from_secs(2),
        solver_mode: SolverMode::PdlpPreconditioned,
        null_space_preserve_ridge: None,
    }
}

#[test]
fn separated_rows_recover_known_l1_optimum() -> Result<(), String> {
    let rows = [
        Row {
            target: true,
            activation: &[1.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 1.0],
        },
    ];
    let solution = solve(&rows, controls())?;
    assert_eq!(solution.status, "converged");
    assert!((f64::from(solution.factors[0]) + 1.0).abs() < 1e-5);
    assert!(solution.factors[1].abs() < 1e-6);
    assert!((solution.certificate.primal - 1.0).abs() < 1e-5);
    assert!((solution.certificate.dual - 1.0).abs() < 1e-5);
    assert!(solution.certificate.dual_gradient_max <= 1.0);
    Ok(())
}

#[test]
fn stored_lp_recertification_detects_changed_factors_and_mask() -> Result<(), String> {
    let rows = [
        Row {
            target: true,
            activation: &[1.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 1.0],
        },
    ];
    let selected = controls();
    let mask = [true, false];
    let solved = solve_lp_with_offsets(&rows, None, Some(&mask), selected)?;
    let repeated =
        recertify_stored_factors(&rows, None, Some(&mask), &solved.factors, &solved, selected)?;
    assert!(repeated.relative_gap <= selected.relative_gap_tolerance);
    let rounded_away =
        recertify_stored_factors(&rows, None, Some(&mask), &[0.0, 0.0], &solved, selected)?;
    assert!(rounded_away.relative_gap > selected.relative_gap_tolerance);
    assert!(
        recertify_stored_factors(&rows, None, Some(&mask), &[-1.0, 0.25], &solved, selected,)
            .is_err()
    );
    Ok(())
}

#[test]
fn conflicting_rows_use_slack_and_can_prefer_no_patch() -> Result<(), String> {
    let rows = [
        Row {
            target: true,
            activation: &[1.0],
        },
        Row {
            target: false,
            activation: &[1.0],
        },
    ];
    let solution = solve(&rows, controls())?;
    assert_eq!(solution.status, "no-op");
    assert!((solution.certificate.primal - 2.0).abs() < 1e-6);
    assert!((solution.certificate.dual - 2.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn weak_target_penalty_prefers_zero_to_a_costly_edit() -> Result<(), String> {
    let rows = [Row {
        target: true,
        activation: &[1.0],
    }];
    let mut selected = controls();
    selected.target_penalty = 0.5;
    let solution = solve(&rows, selected)?;
    assert_eq!(solution.status, "no-op");
    assert!((solution.certificate.primal - 0.5).abs() < 1e-6);
    assert!(solution.certificate.relative_gap <= selected.relative_gap_tolerance);
    Ok(())
}

#[test]
fn zero_operator_reports_no_op_with_the_known_slack_objective() -> Result<(), String> {
    let rows = [Row {
        target: true,
        activation: &[0.0, 0.0],
    }];
    let solution = solve(&rows, controls())?;
    assert_eq!(solution.status, "no-op");
    assert!((solution.certificate.primal - 2.0).abs() < 1e-6);
    assert!((solution.certificate.dual - 2.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn exhaustion_and_bad_inputs_never_become_certified_fits() -> Result<(), String> {
    let rows = [Row {
        target: true,
        activation: &[1.0],
    }];
    let mut selected = controls();
    selected.max_iterations = 1;
    assert_ne!(solve(&rows, selected)?.status, "converged");
    assert!(solve(&[], selected).is_err());
    assert!(
        solve(
            &[Row {
                target: true,
                activation: &[f32::NAN]
            }],
            selected
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn pdlp_preconditioned_beats_vanilla_on_multiscale_outliers() -> Result<(), String> {
    let width = 64;
    let mut t0 = vec![0.0_f32; width];
    t0[0] = 1000.0;
    t0[1] = 1.0;
    t0[2] = 0.5;
    let mut t1 = vec![0.0_f32; width];
    t1[0] = 1000.0;
    t1[3] = 1.0;
    t1[4] = -0.5;
    let mut p0 = vec![0.0_f32; width];
    p0[0] = 1000.0;
    let mut p1 = vec![0.0_f32; width];
    p1[2] = 1.0;
    p1[5] = 0.5;
    let mut p2 = vec![0.0_f32; width];
    p2[4] = 1.0;

    let rows = [
        Row {
            target: true,
            activation: &t0,
        },
        Row {
            target: true,
            activation: &t1,
        },
        Row {
            target: false,
            activation: &p0,
        },
        Row {
            target: false,
            activation: &p1,
        },
        Row {
            target: false,
            activation: &p2,
        },
    ];

    let mut pdlp_controls = controls();
    pdlp_controls.lambda = 0.5;
    pdlp_controls.target_penalty = 10.0;
    pdlp_controls.preserve_penalty = 10.0;
    pdlp_controls.epsilon = 0.01;
    pdlp_controls.max_iterations = 400;
    pdlp_controls.relative_gap_tolerance = 1e-4;
    pdlp_controls.solver_mode = SolverMode::PdlpPreconditioned;

    let mut vanilla_controls = pdlp_controls;
    vanilla_controls.solver_mode = SolverMode::VanillaPdhg;

    let pdlp_sol = solve(&rows, pdlp_controls)?;
    let vanilla_sol = solve(&rows, vanilla_controls)?;

    assert_eq!(pdlp_sol.status, "converged");
    assert!(pdlp_sol.certificate.relative_gap <= pdlp_controls.relative_gap_tolerance);
    assert!(pdlp_sol.certificate.dual_gradient_max <= pdlp_controls.lambda);
    assert!(
        pdlp_sol.iterations < vanilla_sol.iterations
            || (pdlp_sol.iterations <= vanilla_sol.iterations
                && pdlp_sol.certificate.relative_gap < vanilla_sol.certificate.relative_gap),
        "pdlp=({}, {}) vanilla=({}, {})",
        pdlp_sol.iterations,
        pdlp_sol.certificate.relative_gap,
        vanilla_sol.iterations,
        vanilla_sol.certificate.relative_gap,
    );
    assert!(
        pdlp_sol.certificate.relative_gap * 10.0 < vanilla_sol.certificate.relative_gap
            || vanilla_sol.status != "converged",
        "Expected vanilla to lag dramatically on 1000x multiscale matrix: pdlp=({}, {}), vanilla=({}, {}, {})",
        pdlp_sol.iterations,
        pdlp_sol.certificate.relative_gap,
        vanilla_sol.status,
        vanilla_sol.iterations,
        vanilla_sol.certificate.relative_gap,
    );
    Ok(())
}

#[test]
fn pdlp_recovers_ultra_wide_sparse_basic_solution() -> Result<(), String> {
    let m = 12_usize;
    let n = 1024_usize;
    let mut buffers = vec![vec![0.0_f32; n]; m];
    for (i, row) in buffers.iter_mut().enumerate() {
        for (j, val) in row.iter_mut().enumerate() {
            let phase = (i * 37 + j * 13) % 29;
            if phase < 5 {
                let sign = if (i + j) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                *val = sign
                    * (0.25 + 0.1 * f32::from(u8::try_from(phase).map_err(|e| e.to_string())?));
            }
        }
        // Give each target row a clean dominant sparse signal coordinate and preserve rows orthogonal protection.
        if i < 4 {
            row[i * 17 + 3] = 2.5;
        } else {
            row[(i - 4) * 17 + 3] = 0.0;
            row[500 + i] = 1.5;
        }
    }
    let rows: Vec<Row<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| Row {
            target: i < 4,
            activation: buf.as_slice(),
        })
        .collect();

    let mut cfg = controls();
    cfg.lambda = 1.0;
    cfg.target_penalty = 10.0;
    cfg.preserve_penalty = 10.0;
    cfg.epsilon = 0.01;
    cfg.max_iterations = 4_000;
    cfg.relative_gap_tolerance = 1e-4;
    cfg.solver_mode = SolverMode::PdlpPreconditioned;

    let sol = solve(&rows, cfg)?;
    assert_eq!(sol.status, "converged");
    assert!(sol.certificate.relative_gap <= cfg.relative_gap_tolerance);
    assert!(sol.certificate.dual_gradient_max <= cfg.lambda);
    let nnz = sol.factors.iter().filter(|&&v| v != 0.0).count();
    assert_eq!(nnz, sol.active_support_count);
    assert!(
        nnz <= m + 2,
        "Expected basic sparse recovery nnz <= {}, got {nnz}",
        m + 2
    );
    Ok(())
}

#[test]
fn alpha_edit_null_space_projection_zeros_preserve_rows() -> Result<(), String> {
    let rows = [
        Row {
            target: true,
            activation: &[1.0, 1.0, 0.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 1.0, 0.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 0.0, 1.0, 0.0],
        },
    ];
    let mut cfg = controls();
    cfg.lambda = 0.5;
    cfg.target_penalty = 10.0;
    cfg.preserve_penalty = 10.0;
    cfg.epsilon = 0.05;
    cfg.relative_gap_tolerance = 1e-4;
    cfg.null_space_preserve_ridge = Some(1e-9);

    let sol = solve(&rows, cfg)?;
    assert!(sol.null_space_projected);
    let diag = sol
        .null_space_diagnostics
        .ok_or("Missing null-space diagnostics.")?;
    assert!(diag.projected);
    assert_eq!(diag.preserve_rows, 2);
    assert!(
        diag.max_preserve_dot_after < 1e-6,
        "Preserve dot {} should be << epsilon {}",
        diag.max_preserve_dot_after,
        cfg.epsilon
    );
    let target_push = dot(
        rows[0].activation,
        &sol.factors
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>(),
    );
    assert!(
        target_push < -0.5,
        "Target push {target_push} should remain strongly negative"
    );
    for preserve_row in &rows[1..] {
        let p_dot = dot(
            preserve_row.activation,
            &sol.factors
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>(),
        );
        assert!(p_dot.abs() < 1e-6, "Exported F32 preserve dot {p_dot}");
    }
    assert!(sol.certificate.dual_gradient_max <= cfg.lambda);
    Ok(())
}

#[test]
fn active_set_polishing_respects_max_iterations_one() -> Result<(), String> {
    let rows = [
        Row {
            target: true,
            activation: &[1.0, 0.5],
        },
        Row {
            target: false,
            activation: &[0.0, 1.0],
        },
    ];
    let mut cfg = controls();
    cfg.max_iterations = 1;
    let sol = solve(&rows, cfg)?;
    assert_ne!(sol.status, "converged");
    assert!(!sol.polished);
    assert_eq!(sol.iterations, 1);
    Ok(())
}

#[test]
fn support_mask_with_alpha_edit_null_space_has_zero_leakage_and_valid_duality() -> Result<(), String>
{
    let rows = [
        Row {
            target: true,
            activation: &[1.0, 1.0, 2.0, 3.0],
        },
        Row {
            target: false,
            activation: &[0.0, 1.0, 5.0, 7.0],
        },
        Row {
            target: false,
            activation: &[0.0, 0.0, 4.0, 0.0],
        },
    ];
    let mask = [true, true, false, false];
    let mut cfg = controls();
    cfg.lambda = 0.5;
    cfg.target_penalty = 10.0;
    cfg.preserve_penalty = 10.0;
    cfg.epsilon = 0.05;
    cfg.relative_gap_tolerance = 1e-4;
    cfg.null_space_preserve_ridge = Some(1e-9);

    let sol = solve_lp_with_offsets(&rows, None, Some(&mask), cfg)?;
    assert!(sol.null_space_projected);
    assert_eq!(sol.factors[2], 0.0);
    assert_eq!(sol.factors[3], 0.0);
    assert!(
        sol.certificate.dual <= sol.certificate.primal + 1e-10,
        "weak duality violated: dual={} > primal={}",
        sol.certificate.dual,
        sol.certificate.primal
    );
    assert!(sol.certificate.dual_gradient_max <= cfg.lambda);
    Ok(())
}

#[test]
fn pdlp_early_work_limit_before_check_interval_returns_nonzero_progress() -> Result<(), String> {
    let width = 1_000;
    let m = 25_000;
    let mut target_act = vec![0.0_f32; width];
    target_act[0] = 1.0;
    let preserve_act = vec![0.0_f32; width];
    let rows: Vec<Row<'_>> = (0..m)
        .map(|i| Row {
            target: i == 0,
            activation: if i == 0 { &target_act } else { &preserve_act },
        })
        .collect();
    let mut cfg = controls();
    cfg.lambda = 0.1;
    cfg.target_penalty = 10.0;
    cfg.max_iterations = 100;
    cfg.solver_mode = SolverMode::PdlpPreconditioned;

    let sol = solve(&rows, cfg)?;
    assert_eq!(sol.status, "work-limit");
    assert!(
        sol.iterations > 0 && sol.iterations < 25,
        "expected early halt before CHECK_INTERVAL=25, got {}",
        sol.iterations
    );
    assert!(
        sol.factors.iter().any(|&v| v != 0.0),
        "expected non-zero primal progress on early exit"
    );
    Ok(())
}

#[test]
fn zero_operator_with_mixed_offsets_satisfies_exact_duality() -> Result<(), String> {
    let rows = [
        Row {
            target: true,
            activation: &[0.0, 0.0],
        },
        Row {
            target: true,
            activation: &[0.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 0.0],
        },
        Row {
            target: false,
            activation: &[0.0, 0.0],
        },
    ];
    let offsets = [2.0, -3.0, 1.5, -2.5, 0.1];
    let mut cfg = controls();
    cfg.target_penalty = 4.0;
    cfg.preserve_penalty = 3.0;
    cfg.epsilon = 0.5;

    let sol = solve_lp_with_offsets(&rows, Some(&offsets), None, cfg)?;
    assert_eq!(sol.status, "no-op");
    let expected_primal = 4.0 * 2.0 + 3.0 * (1.5 - 0.5) + 3.0 * (2.5 - 0.5);
    assert!((sol.certificate.primal - expected_primal).abs() < 1e-10);
    assert!(sol.certificate.dual <= sol.certificate.primal + 1e-10);
    assert!((sol.certificate.primal - sol.certificate.dual).abs() < 1e-8);
    assert!(sol.certificate.relative_gap < 1e-10);
    Ok(())
}
