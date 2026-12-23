//! The principal logarithm near its cut, on defective blocks, on widely spread poles and under a dense similarity.

use numerics::dense::logm;

fn expect(input: &[f64], expected: &[f64], n: usize) {
    let actual = logm(input, n).unwrap();
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= 4e-13 * want.abs().max(1.0),
            "entry {i}: {got} != {want}"
        );
    }
}

#[test]
fn the_principal_angle_spans_both_sides_of_the_negative_axis() {
    for theta in [-3.141_592_64_f64, -2.5, 0.6, 2.5, 3.141_592_64] {
        let (s, c) = theta.sin_cos();
        expect(&[c, -s, s, c], &[0.0, -theta, theta, 0.0], 2);
    }
}

#[test]
fn repeated_defective_eigenvalues_do_not_need_eigenvectors() {
    let d = 0.03_f64;
    let log = d.ln();
    // d*(I+N), N^3=0, even with large superdiagonals.
    for k in [0.25, 16.0, 1024.0] {
        expect(
            &[d, d * k, 0.0, 0.0, d, d * k, 0.0, 0.0, d],
            &[log, k, -0.5 * k * k, 0.0, log, k, 0.0, 0.0, log],
            3,
        );
    }
}

#[test]
fn small_generators_and_widely_separated_positive_poles_are_retained() {
    let delta = 2.0_f64.powi(-48);
    let result = logm(&[1.0 + delta, delta, 0.0, 1.0], 2).unwrap();
    assert!((result[0] - delta.ln_1p()).abs() <= 4.0 * f64::EPSILON * delta);
    assert!((result[1] - delta.ln_1p()).abs() <= 4.0 * f64::EPSILON * delta);
    expect(
        &[1e-100, 0.0, 0.0, 1e100],
        &[1e-100_f64.ln(), 0.0, 0.0, 1e100_f64.ln()],
        2,
    );
}

#[test]
fn singular_and_negative_real_modes_have_no_real_principal_log_even_in_pairs() {
    for matrix in [
        [-1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 2.0, 2.0, 4.0],
        [-2.0, 3.0, 0.0, 2.0],
    ] {
        assert!(logm(&matrix, 2)
            .unwrap_err()
            .to_string()
            .contains("principal"));
    }
    assert!(logm(&[f64::NAN], 1).is_err());
    assert!(logm(&[1.0], 2).is_err());
    assert!(logm(&[], 0).unwrap().is_empty());
}

#[test]
fn a_dense_similarity_keeps_a_rotation_and_a_repeated_jordan_chain() {
    let d = 0.37_f64;
    let theta = 2.2_f64;
    let (s, c) = theta.sin_cos();
    let root = faer::mat![
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, d, 3.0 * d],
        [0.0, 0.0, 0.0, d],
    ];
    let exact = faer::mat![
        [0.0, -theta, 0.0, 0.0],
        [theta, 0.0, 0.0, 0.0],
        [0.0, 0.0, d.ln(), 3.0],
        [0.0, 0.0, 0.0, d.ln()],
    ];
    let q = faer::mat![
        [0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let flatten = |m: &faer::Mat<f64>| {
        (0..4)
            .flat_map(|i| (0..4).map(move |j| m[(i, j)]))
            .collect::<Vec<_>>()
    };
    expect(
        &flatten(&(&q * root * q.transpose())),
        &flatten(&(&q * exact * q.transpose())),
        4,
    );
}

#[test]
fn the_exponential_of_the_principal_log_restores_the_matrix() {
    // A real 3x3 with a complex pair and a positive real mode, none on the cut.
    let a = [0.9, -0.4, 0.1, 0.5, 0.8, -0.2, 0.05, 0.1, 1.3];
    let log = logm(&a, 3).unwrap();
    let back = numerics::dense::expm(&log, 3).unwrap();
    for (got, want) in back.iter().zip(a) {
        assert!((got - want).abs() <= 1e-13, "{back:?}");
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)] // small counts; the reference's own names
fn a_large_map_of_exactly_repeated_rotations_converges() {
    // Q diag(R(theta), R(theta), ..) Q^T, Q = I - 2 v v^T a dense reflection: the logarithm is Q diag(theta J, ..) Q^T.
    let (n, theta) = (100, 0.7_f64);
    let (s, c) = theta.sin_cos();
    let raw: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let size = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    let q = |i: usize, j: usize| f64::from(i == j) - 2.0 * raw[i] * raw[j] / (size * size);
    let similar = |diagonal: f64, off: f64| -> Vec<f64> {
        let entry = |i: usize, j: usize| {
            (0..n)
                .map(|k| {
                    let mate = k ^ 1;
                    let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
                    q(i, k) * (diagonal * q(j, k) + sign * off * q(j, mate))
                })
                .sum()
        };
        (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| entry(i, j))
            .collect()
    };
    let log = logm(&similar(c, s), n).unwrap();
    let exact = similar(0.0, theta);
    let worst = log
        .iter()
        .zip(&exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-12, "{worst:e}");
}
