use super::*;

#[test]
fn partition_of_unity_and_non_negativity_across_nonuniform_cubic_basis() {
    let basis = BSplineBasis::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0],
    )
    .expect("valid cubic knot vector");
    assert_eq!(basis.count(), 8);
    assert!(basis.is_clamped(false));
    assert!(basis.is_clamped(true));
    assert_eq!(
        basis.spans().collect::<Vec<_>>(),
        vec![[0.0, 0.2], [0.2, 0.5], [0.5, 0.8], [0.8, 1.0]]
    );

    for step in 0..=40 {
        let u = f64::from(step) / 40.0;
        let (first, vals) = basis.eval(u).expect("in domain");
        let (first_d, ders) = basis.eval_derivatives(u, 3).expect("derivatives in domain");
        assert_eq!(first, first_d);
        let sum: f64 = vals.iter().sum();
        assert!((sum - 1.0).abs() < 1e-15, "sum {sum} at u={u}");
        assert!(vals.iter().all(|&v| v >= -1e-15));
        for (a, b) in vals.iter().zip(&ders[0]) {
            assert!((a - b).abs() < 1e-15);
        }
        // Derivative sums vanish because sum_j N_j(u) == 1 identically.
        for (k, row) in ders.iter().enumerate().skip(1).take(3) {
            let dsum: f64 = row.iter().sum();
            assert!(dsum.abs() < 1e-12, "order {k} sum {dsum} at u={u}");
        }
    }
}

#[test]
fn higher_order_derivatives_match_finite_differences() {
    let basis = BSplineBasis::new(3, vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0])
        .expect("valid cubic basis");
    let coeffs = [1.2, -0.5, 0.8, 2.1, -1.4, 0.3];

    let eval_f = |u: f64| -> f64 {
        let (first, vals) = basis.eval(u).expect("in domain");
        vals.iter()
            .enumerate()
            .map(|(j, &n)| n * coeffs[first + j])
            .sum()
    };

    for &u in &[0.12, 0.45, 0.83] {
        let (first, ders) = basis.eval_derivatives(u, 4).expect("in domain");
        let analytical: Vec<f64> = (0..=4)
            .map(|k| {
                ders[k]
                    .iter()
                    .enumerate()
                    .map(|(j, &dk)| dk * coeffs[first + j])
                    .sum()
            })
            .collect();

        let h = 1e-3;
        let back2 = eval_f(u - 2.0 * h);
        let back1 = eval_f(u - h);
        let center = eval_f(u);
        let fwd1 = eval_f(u + h);
        let fwd2 = eval_f(u + 2.0 * h);

        // 4th-order stencils are algebraically exact for cubic polynomials (up to rounding).
        let d1_fd = (back2 - 8.0 * back1 + 8.0 * fwd1 - fwd2) / (12.0 * h);
        let d2_fd = (-back2 + 16.0 * back1 - 30.0 * center + 16.0 * fwd1 - fwd2) / (12.0 * h * h);
        let d3_fd = (fwd2 - 2.0 * fwd1 + 2.0 * back1 - back2) / (2.0 * h * h * h);

        assert!((analytical[0] - center).abs() < 1e-14);
        assert!(
            (analytical[1] - d1_fd).abs() < 1e-10,
            "d1 mismatch at {u}: {} vs {d1_fd}",
            analytical[1]
        );
        assert!(
            (analytical[2] - d2_fd).abs() < 1e-7,
            "d2 mismatch at {u}: {} vs {d2_fd}",
            analytical[2]
        );
        assert!(
            (analytical[3] - d3_fd).abs() < 1e-4,
            "d3 mismatch at {u}: {} vs {d3_fd}",
            analytical[3]
        );
        // Fourth derivative of a cubic polynomial is identically zero.
        assert!(analytical[4].abs() < 1e-15);
    }
}

#[test]
fn greville_abscissae_reproduce_the_identity_function_exactly() {
    let basis = BSplineBasis::new(
        3,
        vec![
            -1.0, -1.0, -1.0, -1.0, -0.2, 0.3, 0.3, 1.5, 2.0, 2.0, 2.0, 2.0,
        ],
    )
    .expect("valid basis");
    let greville = basis.greville_abscissae();
    assert_eq!(greville.len(), basis.count());

    for step in 0..=30 {
        let u = -1.0 + 3.0 * f64::from(step) / 30.0;
        let (first, pairs) = basis.eval_value_and_slope(u).expect("in domain");
        let val: f64 = pairs
            .iter()
            .enumerate()
            .map(|(j, &[n, _])| n * greville[first + j])
            .sum();
        let slope: f64 = pairs
            .iter()
            .enumerate()
            .map(|(j, &[_, dn])| dn * greville[first + j])
            .sum();
        assert!(
            (val - u).abs() < 1e-14,
            "linear reproduction at u={u}: {val}"
        );
        assert!((slope - 1.0).abs() < 1e-13, "unit slope at u={u}: {slope}");
    }
}

#[test]
fn rational_quarter_circle_reproduces_radius_and_derivatives() {
    let basis = BSplineBasis::clamped_from_breaks(2, None, &[0.0, 1.0]).expect("quadratic bezier");
    let radius = 0.05;
    let pts = [[radius, 0.0], [radius, radius], [0.0, radius]];
    let weights = [1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0];

    let eval_pt = |u: f64| -> [f64; 2] {
        let (first, rders) = basis
            .eval_rational_derivatives(u, &weights, 0)
            .expect("rational eval");
        let mut p = [0.0, 0.0];
        for (j, &r) in rders[0].iter().enumerate() {
            p[0] += r * pts[first + j][0];
            p[1] += r * pts[first + j][1];
        }
        p
    };

    for &u in &[0.15, 0.5, 0.85] {
        let (first, rders) = basis
            .eval_rational_derivatives(u, &weights, 2)
            .expect("rational ders");
        let mut pos = [0.0; 2];
        let mut d1 = [0.0; 2];
        let mut d2 = [0.0; 2];
        for j in 0..=2 {
            let pt = pts[first + j];
            for c in 0..2 {
                pos[c] += rders[0][j] * pt[c];
                d1[c] += rders[1][j] * pt[c];
                d2[c] += rders[2][j] * pt[c];
            }
        }
        let r = pos[0].hypot(pos[1]);
        assert!((r - radius).abs() < 1e-15, "off circle at {u}: {r}");
        // Tangent is orthogonal to radius vector on a circle: pos . d1 == 0.
        let dot = pos[0] * d1[0] + pos[1] * d1[1];
        assert!(dot.abs() < 1e-15, "non-orthogonal tangent at {u}: {dot}");

        let h = 1e-5;
        let pm = eval_pt(u - h);
        let p0 = eval_pt(u);
        let pp = eval_pt(u + h);
        for c in 0..2 {
            let fd1 = (pp[c] - pm[c]) / (2.0 * h);
            let fd2 = (pp[c] - 2.0 * p0[c] + pm[c]) / (h * h);
            assert!((d1[c] - fd1).abs() < 1e-7);
            assert!((d2[c] - fd2).abs() < 1e-4);
        }
    }
}

#[test]
fn boehm_knot_insertion_preserves_curve_identically() {
    let basis =
        BSplineBasis::clamped_from_breaks(3, Some(2), &[0.0, 0.4, 1.0]).expect("C^2 cubic basis");
    let controls = [[0.0, 0.0], [0.2, 0.5], [0.6, 0.4], [0.8, -0.2], [1.0, 0.1]];
    assert_eq!(basis.count(), controls.len());

    let (refined1, op1) = basis.insert_knot(0.25).expect("insert 0.25");
    let c1 = op1.apply_points(&controls).expect("apply op1");
    let (refined2, op2) = refined1.insert_knot(0.7).expect("insert 0.7");
    let c2 = op2.apply_points(&c1).expect("apply op2");
    assert_eq!(refined2.count(), controls.len() + 2);

    for step in 0..=25 {
        let u = f64::from(step) / 25.0;
        let (f0, v0) = basis.eval(u).expect("orig eval");
        let (f2, v2) = refined2.eval(u).expect("refined eval");
        let mut p0 = [0.0; 2];
        let mut p2 = [0.0; 2];
        for (j, &n) in v0.iter().enumerate() {
            p0[0] += n * controls[f0 + j][0];
            p0[1] += n * controls[f0 + j][1];
        }
        for (j, &n) in v2.iter().enumerate() {
            p2[0] += n * c2[f2 + j][0];
            p2[1] += n * c2[f2 + j][1];
        }
        assert!(
            (p0[0] - p2[0]).abs() < 1e-14 && (p0[1] - p2[1]).abs() < 1e-14,
            "knot insertion changed curve at u={u}: {p0:?} vs {p2:?}"
        );
    }
}

#[test]
fn common_spans_and_error_refusals() {
    let a = BSplineBasis::new(2, vec![0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0]).expect("valid a");
    let b = BSplineBasis::new(1, vec![0.0, 0.0, 0.5, 1.0, 1.0]).expect("valid b");
    assert_eq!(
        a.common_spans(&b).expect("same domain"),
        vec![[0.0, 0.3], [0.3, 0.5], [0.5, 1.0]]
    );

    let shifted = BSplineBasis::new(1, vec![1.0, 1.0, 2.0, 2.0]).expect("shifted");
    assert!(matches!(
        a.common_spans(&shifted),
        Err(BSplineError::Invalid(_))
    ));
    assert!(matches!(
        b.eval(f64::NAN),
        Err(BSplineError::OutOfDomain(_))
    ));
    assert!(matches!(b.eval(-0.01), Err(BSplineError::OutOfDomain(_))));
    // Mistakes, each refused: decreasing knots, too few of them, a non-finite one, a domain without width.
    for (degree, knots) in [
        (1, vec![0.0, 0.0, 0.5, 0.4, 1.0, 1.0]),
        (2, vec![0.0, 0.0, 0.0, 1.0, 1.0]),
        (1, vec![0.0, 0.0, f64::NAN, 1.0]),
        (1, vec![0.0, 1.0, 1.0, 2.0]),
        (1, vec![1.0; 6]),
    ] {
        assert!(matches!(
            BSplineBasis::new(degree, knots),
            Err(BSplineError::Invalid(_))
        ));
    }
    assert!(matches!(
        b.eval_rational_derivatives(0.5, &[1.0, 0.0, 1.0], 1),
        Err(BSplineError::Invalid(_))
    ));
    let clamped_err = b
        .insert_knot(0.0)
        .expect_err("inserting at a clamped endpoint must refuse explicitly");
    assert!(matches!(clamped_err, BSplineError::Invalid(_)));
    assert!(
        clamped_err.to_string().contains("clamped endpoint"),
        "expected clamped endpoint explanation, got {clamped_err}"
    );
}

/// `(degree, knots with zero-support functions, the same knots without them, dead functions before the live ones)`.
fn redundant() -> [(usize, Vec<f64>, Vec<f64>, usize); 3] {
    [
        // zero-width first and last domain spans
        (
            2,
            vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.3, 0.5, 0.5, 1.0, 1.0, 1.0],
            1,
        ),
        // several of them at one end
        (
            1,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 1.0],
            vec![0.0, 0.0, 0.25, 1.0, 1.0],
            3,
        ),
        // a floating end whose last domain span has zero width
        (
            1,
            vec![0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 2.0],
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            0,
        ),
    ]
}

#[test]
fn a_zero_support_function_is_never_live_and_changes_no_other() {
    for (degree, knots, plain, dead) in redundant() {
        let with = BSplineBasis::new(degree, knots).unwrap();
        let without = BSplineBasis::new(degree, plain).unwrap();
        assert_eq!(with.domain(), without.domain());
        assert!(with.spans().eq(without.spans()));
        for step in 0..=20 {
            let u = f64::from(step) / 20.0;
            let (first, got) = with.eval_derivatives(u, 2).unwrap();
            let (plain_first, want) = without.eval_derivatives(u, 2).unwrap();
            assert_eq!((first, got), (plain_first + dead, want), "u = {u}");
            let (first, values) = with.eval(u).unwrap();
            for (j, &value) in values.iter().enumerate() {
                let support = [
                    with.knots()[first + j],
                    with.knots()[first + j + degree + 1],
                ];
                assert!(support[0] < support[1], "function {} is dead", first + j);
                assert!(value.is_finite());
            }
            assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
    }
}

#[test]
fn an_interior_break_past_full_multiplicity_takes_its_right_trace() {
    // Degree 1 with 0.5 three times: function 2 = [0.5, 0.5, 0.5] is dead, function 3 starts at 0.5 with value 1.
    let basis = BSplineBasis::new(1, vec![0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0]).unwrap();
    assert_eq!(basis.eval(0.5).unwrap(), (3, vec![1.0, 0.0]));
    assert_eq!(basis.eval(0.25).unwrap(), (0, vec![0.5, 0.5]));
    assert_eq!(basis.eval(1.0).unwrap(), (3, vec![0.0, 1.0]));
    // sum_i g_i N_i(u) = u holds with the dead function in the list.
    let greville = basis.greville_abscissae();
    for u in [0.0, 0.2, 0.5, 0.8, 1.0] {
        let (first, values) = basis.eval(u).unwrap();
        let sum: f64 = values
            .iter()
            .enumerate()
            .map(|(j, v)| v * greville[first + j])
            .sum();
        assert!((sum - u).abs() < 1e-15);
    }
}

#[test]
fn knot_insertion_preserves_a_curve_with_zero_support_functions() {
    for (degree, knots, _, _) in redundant() {
        let basis = BSplineBasis::new(degree, knots).unwrap();
        let controls: Vec<f64> = (0u32..)
            .take(basis.count())
            .map(|i| f64::from(i * i) - 1.5)
            .collect();
        let (refined, insertion) = basis.insert_knot(0.7).unwrap();
        let moved = insertion.apply_scalars(&controls).unwrap();
        let curve = |basis: &BSplineBasis, controls: &[f64], u: f64| -> f64 {
            let (first, values) = basis.eval(u).unwrap();
            values
                .iter()
                .enumerate()
                .map(|(j, v)| v * controls[first + j])
                .sum()
        };
        for step in 0..=20 {
            let u = f64::from(step) / 20.0;
            let (a, b) = (curve(&basis, &controls, u), curve(&refined, &moved, u));
            assert!((a - b).abs() < 1e-13, "{a} {b} at {u}");
        }
    }
}
