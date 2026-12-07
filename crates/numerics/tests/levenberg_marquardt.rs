//! The Levenberg-Marquardt family (D79 geometry move) against analytic least-squares optima.
use std::cell::Cell;

use numerics::dense::solve_backward_checked;
use numerics::nonlinear::levenberg_marquardt::{
    bounded_least_squares, bounded_least_squares_with_jacobian, damped_descent, separable_odr_step,
    BoundedOptions, BoundedSolution, BoundedStop, Criterion, DescentOptions, JacobianFault,
    OdrSample, Trial,
};

fn rosenbrock(x: &[f64]) -> Vec<f64> {
    vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
}

#[test]
fn bounded_reaches_the_rosenbrock_minimum() {
    let s = bounded_least_squares(
        &rosenbrock,
        &[-1.2, 1.0],
        &[-5.0; 2],
        &[5.0; 2],
        &BoundedOptions::default(),
    );
    assert!(
        (s.x[0] - 1.0).abs() < 1e-6 && (s.x[1] - 1.0).abs() < 1e-6,
        "{:?}",
        s.x
    );
    assert_eq!(s.columns.len(), 2);
}

#[test]
fn bounded_holds_an_active_bound() {
    // x <= 0.5: the minimum of (1-x)^2 + 100 (y-x^2)^2 there is (0.5, 0.25).
    let s = bounded_least_squares(
        &rosenbrock,
        &[-1.2, 1.0],
        &[-5.0, -5.0],
        &[0.5, 5.0],
        &BoundedOptions::default(),
    );
    assert!(
        (s.x[0] - 0.5).abs() < 1e-12 && (s.x[1] - 0.25).abs() < 1e-6,
        "{:?}",
        s.x
    );
}

#[test]
fn bounded_fits_a_line_exactly() {
    let t = [0.0, 1.0, 2.0, 3.0];
    let line = |p: &[f64]| {
        t.iter()
            .map(|ti| p[0] + p[1] * ti - (2.0 - 0.5 * ti))
            .collect::<Vec<_>>()
    };
    let s = bounded_least_squares(
        &line,
        &[0.0, 0.0],
        &[-10.0; 2],
        &[10.0; 2],
        &BoundedOptions::default(),
    );
    assert!((s.x[0] - 2.0).abs() < 1e-8 && (s.x[1] + 0.5).abs() < 1e-8);
}

/// Caller-side Marquardt step for the descent driver on Rosenbrock with the analytic Jacobian.
fn descend(options: &DescentOptions) -> [f64; 2] {
    let cost = |x: &[f64; 2]| rosenbrock(x).iter().map(|r| r * r).sum::<f64>();
    let start = [-1.2, 1.0];
    let result = damped_descent(
        start,
        cost(&start),
        |x: &[f64; 2]| {
            let j = [[-20.0 * x[0], 10.0], [-1.0, 0.0]];
            let r = rosenbrock(x);
            let mut normal = [0.0; 4];
            let mut gradient = [0.0; 2];
            for k in 0..2 {
                for a in 0..2 {
                    gradient[a] += j[k][a] * r[k];
                    for b in 0..2 {
                        normal[2 * a + b] += j[k][a] * j[k][b];
                    }
                }
            }
            (normal, gradient)
        },
        |x: &[f64; 2], (normal, gradient): &([f64; 4], [f64; 2]), damping| {
            let mut system = *normal;
            system[0] += damping * normal[0].max(1e-6);
            system[3] += damping * normal[3].max(1e-6);
            let step = solve_backward_checked(&system, 2, &[-gradient[0], -gradient[1]], 1e-10)?;
            let next = [x[0] + step[0], x[1] + step[1]];
            Some(Trial {
                cost: cost(&next),
                step_norm: step[0].hypot(step[1]),
                state: next,
            })
        },
        options,
    );
    result.state
}

#[test]
fn the_descent_presets_reach_the_rosenbrock_minimum() {
    for options in [
        DescentOptions::SPLINE_ODR,
        DescentOptions::CAMERA_RETRACTION,
    ] {
        let x = descend(&options);
        assert!(
            (x[0] - 1.0).abs() < 1e-7 && (x[1] - 1.0).abs() < 1e-7,
            "{options:?}: {x:?}"
        );
    }
}

#[test]
fn separable_odr_fits_the_principal_axis() {
    // samples (0,h), (1,-h), (2,-h), (3,h): centered, uncorrelated, var x > var y -> the orthogonal line is y = 0 and
    // every orthogonal distance is h.
    let h = 0.1;
    let samples = [[0.0, h], [1.0, -h], [2.0, -h], [3.0, h]];
    // line point(u) = (px + u dx, py + u dy), z = [px, py, dx, dy]
    let point = |z: &[f64], u: f64| [z[0] + u * z[2], z[1] + u * z[3]];
    let cost = |s: &(Vec<f64>, Vec<f64>)| {
        samples
            .iter()
            .zip(&s.1)
            .map(|(p, &u)| {
                let q = point(&s.0, u);
                (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)
            })
            .sum::<f64>()
    };
    let start = (vec![0.0, 0.3, 1.0, 0.1], vec![0.0, 1.0, 2.0, 3.0]);
    let start_cost = cost(&start);
    let result = damped_descent(
        start,
        start_cost,
        |s: &(Vec<f64>, Vec<f64>)| {
            samples
                .iter()
                .zip(&s.1)
                .map(|(p, &u)| {
                    let q = point(&s.0, u);
                    OdrSample {
                        gap: vec![q[0] - p[0], q[1] - p[1]],
                        tangent: vec![s.0[2], s.0[3]],
                        rows: vec![vec![1.0, 0.0, u, 0.0], vec![0.0, 1.0, 0.0, u]],
                    }
                })
                .collect::<Vec<_>>()
        },
        |s, lin, damping| {
            let (dz, du) = separable_odr_step(lin, 4, damping, 1e-10)?;
            let next = (
                s.0.iter().zip(&dz).map(|(a, b)| a + b).collect::<Vec<_>>(),
                s.1.iter().zip(&du).map(|(a, b)| a + b).collect::<Vec<_>>(),
            );
            let step_norm = dz.iter().chain(&du).map(|v| v * v).sum::<f64>().sqrt();
            Some(Trial {
                cost: cost(&next),
                step_norm,
                state: next,
            })
        },
        &DescentOptions::SPLINE_ODR,
    );
    assert!((result.cost - 4.0 * h * h).abs() < 1e-10, "{}", result.cost);
    let z = &result.state.0;
    assert!((z[3] / z[2]).abs() < 1e-6, "{z:?}");
}

/// The analytic Jacobian of [`rosenbrock`], one column per parameter.
fn rosenbrock_columns(x: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![-20.0 * x[0], -1.0], vec![10.0, 0.0]]
}

/// Both Jacobian options on one problem, each with its residual-evaluation count.
fn both<F, J>(
    residuals: &F,
    columns: &J,
    start: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: &BoundedOptions,
) -> ((BoundedSolution, usize), (BoundedSolution, usize))
where
    F: Fn(&[f64]) -> Vec<f64>,
    J: Fn(&[f64]) -> Vec<Vec<f64>>,
{
    let count = Cell::new(0);
    let counted = |x: &[f64]| {
        count.set(count.get() + 1);
        residuals(x)
    };
    let analytic =
        bounded_least_squares_with_jacobian(&counted, columns, start, lower, upper, options);
    let analytic_count = count.replace(0);
    let differenced = bounded_least_squares(&counted, start, lower, upper, options);
    ((analytic, analytic_count), (differenced, count.get()))
}

#[test]
fn the_analytic_jacobian_reaches_the_same_rosenbrock_minima() {
    for upper in [[5.0, 5.0], [0.5, 5.0]] {
        let ((a, _), (d, _)) = both(
            &rosenbrock,
            &rosenbrock_columns,
            &[-1.2, 1.0],
            &[-5.0; 2],
            &upper,
            &BoundedOptions::default(),
        );
        for k in 0..2 {
            assert!(
                (a.x[k] - d.x[k]).abs() < 1e-6,
                "{upper:?}: {:?} {:?}",
                a.x,
                d.x
            );
        }
        assert_eq!(a.columns, rosenbrock_columns(&a.x));
    }
}

#[test]
fn the_analytic_jacobian_costs_fewer_evaluations() {
    let ((a, analytic), (d, differenced)) = both(
        &rosenbrock,
        &rosenbrock_columns,
        &[-1.2, 1.0],
        &[-5.0; 2],
        &[5.0; 2],
        &BoundedOptions::default(),
    );
    assert!((a.x[0] - 1.0).abs() < 1e-6 && (d.x[0] - 1.0).abs() < 1e-6);
    // Finite differences add 2 probes per parameter per linearization to the same trials (pinned counts).
    assert!(
        (analytic, differenced) == (44, 144),
        "analytic {analytic}, differenced {differenced}"
    );
}

#[test]
fn the_analytic_jacobian_is_tighter_next_to_a_bound() {
    // min (x - a)^2 + (x^2 + 1)^2 over x >= 0 with a = 3e-6: the minimum x* solves 2x^3 + 3x - a = 0, x* ~ 1e-6,
    // closer to the bound than the difference step, so the differences there are one-sided (O(h) error) while the
    // residual x^2 + 1 ~ 1 turns that error into a gradient error.
    let a = 3e-6;
    let mut exact = 1e-6_f64;
    for _ in 0..50 {
        exact -= (2.0 * exact.powi(3) + 3.0 * exact - a) / (6.0 * exact * exact + 3.0);
    }
    let residuals = |x: &[f64]| vec![x[0] - a, x[0] * x[0] + 1.0];
    let columns = |x: &[f64]| vec![vec![1.0, 2.0 * x[0]]];
    let options = BoundedOptions {
        gradient_tolerance: 0.0,
        function_tolerance: 0.0,
        step_tolerance: 0.0,
        ..BoundedOptions::default()
    };
    let ((analytic, _), (differenced, _)) =
        both(&residuals, &columns, &[0.5], &[0.0], &[2.0], &options);
    let (analytic_error, differenced_error) = (
        (analytic.x[0] - exact).abs(),
        (differenced.x[0] - exact).abs(),
    );
    // The analytic path stops at the cost's rounding (|dx| ~ sqrt(eps) here); the one-sided differences, ~h off,
    // land on the bound itself.
    assert!(
        analytic_error < 1e-8 && differenced_error > 100.0 * analytic_error,
        "analytic {analytic_error:e}, differenced {differenced_error:e}"
    );
}

/// The tensor-product surface `S(u, v) = (u, v, u^2 v)`.
fn surface(u: f64, v: f64) -> [f64; 3] {
    [u, v, u * u * v]
}

/// The foot point of `p` on [`surface`] over `[0, 1]^2`, with the surface's two parameter tangents as the Jacobian.
fn closest_point(p: [f64; 3], start: [f64; 2]) -> BoundedSolution {
    let residuals = |x: &[f64]| {
        let s = surface(x[0], x[1]);
        (0..3).map(|k| s[k] - p[k]).collect::<Vec<_>>()
    };
    let tangents = |x: &[f64]| {
        vec![
            vec![1.0, 0.0, 2.0 * x[0] * x[1]],
            vec![0.0, 1.0, x[0] * x[0]],
        ]
    };
    let options = BoundedOptions {
        gradient_tolerance: 0.0,
        function_tolerance: 0.0,
        step_tolerance: 0.0,
        ..BoundedOptions::default()
    };
    bounded_least_squares_with_jacobian(
        &residuals, &tangents, &start, &[0.0; 2], &[1.0; 2], &options,
    )
}

#[test]
fn closest_point_inversion_recovers_an_interior_foot_point() {
    // p = S(u0, v0) + 0.005 n: the foot point of p along the unit normal n is (u0, v0).
    let (u0, v0) = (0.3, 0.6);
    let normal = [-2.0 * u0 * v0, -u0 * u0, 1.0];
    let length = normal.iter().map(|c| c * c).sum::<f64>().sqrt();
    let s = surface(u0, v0);
    let p = [0, 1, 2].map(|k| s[k] + 0.005 * normal[k] / length);
    let solution = closest_point(p, [0.5, 0.5]);
    assert!(
        (solution.x[0] - u0).abs() < 1e-12 && (solution.x[1] - v0).abs() < 1e-12,
        "{:?}",
        solution.x
    );
}

#[test]
fn closest_point_inversion_stops_on_the_boundary() {
    // p lies beyond the u = 1 edge: the foot point is on that edge, the gradient pushes outward in u and vanishes in v.
    let solution = closest_point([1.4, 0.5, 0.2], [0.5, 0.5]);
    let gradient: Vec<f64> = solution
        .columns
        .iter()
        .map(|c| c.iter().zip(&solution.residuals).map(|(a, b)| a * b).sum())
        .collect();
    assert_eq!(solution.x[0], 1.0, "{:?}", solution.x);
    assert!(gradient[0] < 0.0, "{gradient:?}");
    assert!(gradient[1].abs() < 1e-12, "{gradient:?}");
    // On u = 1 the distance is (v - 0.5)^2 + (v - 0.2)^2 + const in v: minimum at v = 0.35.
    assert!((solution.x[1] - 0.35).abs() < 1e-12, "{:?}", solution.x);
}

#[test]
fn a_malformed_jacobian_is_refused_by_name() {
    let start = [-1.2, 1.0];
    let refuse = |columns: fn(&[f64]) -> Vec<Vec<f64>>| {
        let s = bounded_least_squares_with_jacobian(
            &rosenbrock,
            &columns,
            &start,
            &[-5.0; 2],
            &[5.0; 2],
            &BoundedOptions::default(),
        );
        assert_eq!(s.x, start);
        s.stop
    };
    assert_eq!(
        refuse(|_| vec![vec![1.0, 0.0]]),
        BoundedStop::Jacobian(JacobianFault::ColumnCount {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        refuse(|_| vec![vec![1.0, 0.0], vec![1.0]]),
        BoundedStop::Jacobian(JacobianFault::ColumnLength {
            column: 1,
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        refuse(|_| vec![vec![1.0, 0.0], vec![0.0, f64::NAN]]),
        BoundedStop::Jacobian(JacobianFault::NonFinite { column: 1, row: 1 })
    );
}

#[test]
fn the_stop_reason_names_convergence_and_the_evaluation_ceiling() {
    let run = |options: &BoundedOptions| {
        bounded_least_squares_with_jacobian(
            &rosenbrock,
            &rosenbrock_columns,
            &[-1.2, 1.0],
            &[-5.0; 2],
            &[5.0; 2],
            options,
        )
        .stop
    };
    assert!(matches!(
        run(&BoundedOptions::default()),
        BoundedStop::Converged(_)
    ));
    let ceiling = BoundedOptions {
        max_evaluations: 3,
        ..BoundedOptions::default()
    };
    assert_eq!(run(&ceiling), BoundedStop::MaxEvaluations);
    // The finite-difference entry reports through the same loop.
    let s = bounded_least_squares(&rosenbrock, &[-1.2, 1.0], &[-5.0; 2], &[5.0; 2], &ceiling);
    assert_eq!(s.stop, BoundedStop::MaxEvaluations);
    let line = |p: &[f64]| vec![p[0] - 2.0];
    let s = bounded_least_squares(&line, &[0.0], &[-10.0], &[10.0], &BoundedOptions::default());
    assert!(
        matches!(s.stop, BoundedStop::Converged(Criterion::Gradient)),
        "{:?}",
        s.stop
    );
}

#[test]
fn the_surface_tangents_match_central_differences() {
    let tangents = |u: f64, v: f64| [[1.0, 0.0, 2.0 * u * v], [0.0, 1.0, u * u]];
    let h = 1e-5;
    for (u, v) in [(0.1, 0.9), (0.3, 0.6), (0.8, 0.2), (1.0, 1.0)] {
        let analytic = tangents(u, v);
        let probes = [
            (surface(u + h, v), surface(u - h, v)),
            (surface(u, v + h), surface(u, v - h)),
        ];
        for (j, (plus, minus)) in probes.iter().enumerate() {
            for k in 0..3 {
                let differenced = (plus[k] - minus[k]) / (2.0 * h);
                assert!(
                    (differenced - analytic[j][k]).abs() <= 1e-6 * analytic[j][k].abs().max(1.0),
                    "({u}, {v}) column {j} entry {k}: {differenced} vs {}",
                    analytic[j][k]
                );
            }
        }
    }
}
