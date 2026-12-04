use super::{local_spikes, reconcile, resample, spatial_outliers, Deviation, Ladder, Reach};

/// A 5 x 7 structured grid `(key, x)` with `value = f(key, x)`.
fn grid(f: impl Fn(f64, f64) -> f64) -> Vec<[f64; 3]> {
    (0..5)
        .flat_map(|k| (0..7).map(move |i| (f64::from(k) * 100.0, f64::from(i) * 10.0)))
        .map(|(k, x)| [k, x, f(k, x)])
        .collect()
}

#[test]
fn resampling_a_linear_field_is_exact_and_keeps_reference_order() {
    let rows = grid(|k, x| 3.0 * x - 0.5 * k + 7.0);
    let source: Vec<_> = rows.iter().map(|r| [r[0], r[1]]).collect();
    let column: Vec<_> = rows.iter().map(|r| r[2]).collect();
    let reference = [
        [300.0, 55.0],
        [0.0, 12.5],
        [100.0, 60.0],
        [200.0, 0.0],
        [400.0, 33.3],
    ];
    let (values, reach) = resample(&source, &[&column], &reference, 1e-6, 0.0).unwrap();
    assert!(reach.iter().all(|&r| r == Reach::Solved));
    for (&[k, x], &y) in reference.iter().zip(&values[0]) {
        assert!((y - (3.0 * x - 0.5 * k + 7.0)).abs() < 1e-12, "{k} {x} {y}");
    }
}

#[test]
fn retains_reference_order_and_only_extrapolates_below_within_budget() {
    let source = [[5., 4.], [5.000_000_1, 2.], [5., 2.], [7., 2.]];
    let reference = [[5., 5.], [5., 3.], [7., 2.], [5., 1.], [5., 0.9], [5., 4.]];
    let (values, status) = resample(
        &source,
        &[&[10., 2., 6., 20.], &[12., 0., 4., 30.]],
        &reference,
        1e-6,
        1.,
    )
    .unwrap();
    assert_eq!(
        status,
        [
            Reach::AboveSourceRange,
            Reach::Solved,
            Reach::KeyNotSolved,
            Reach::Extrapolated,
            Reach::BelowSourceRange,
            Reach::Solved
        ]
    );
    assert_eq!((values[0][1], values[1][1]), (7., 7.));
    assert_eq!((values[0][3], values[1][3]), (1., -3.));
    assert_eq!((values[0][5], values[1][5]), (10., 12.));
    for col in values {
        assert!([0, 2, 4].into_iter().all(|i| col[i].is_nan()));
    }
}

#[test]
fn resampling_refuses_an_empty_reference_and_a_negative_budget() {
    let source = [[0., 0.], [0., 1.]];
    assert!(resample(&source, &[&[0., 1.]], &[], 0., 0.).is_err());
    assert!(resample(&source, &[&[0., 1.]], &[[0., 0.5]], 0., -1.).is_err());
    assert!(resample(&source, &[&[0.]], &[[0., 0.5]], 0., 0.).is_err());
}

#[test]
fn snapping_ties_to_the_even_rung() {
    let ladder = Ladder {
        step: 20.,
        offset: 10.,
    };
    assert_eq!(
        [0., 20., 40., 60.].map(|t| ladder.snap(t)),
        [10., 10., 50., 50.]
    );
}

#[test]
fn reconciliation_uses_shared_cells_and_only_removes_the_high_side() {
    let ladder = Ladder {
        step: 20.,
        offset: 10.,
    };
    let a = [[1.000_000_000_49, 11., 30.], [1.000_000_000_51, 9., 30.]];
    let b = [[1., 10., 4.], [1., 9., 8.], [1., 11., 90.]];
    let (a, b) = reconcile(&a, &b, ladder, 0.25);
    assert_eq!(a, [false, true]);
    assert_eq!(b, [true, true, false]);
}

#[test]
fn a_planted_spike_is_found_and_a_smooth_field_has_none() {
    // A linear field rises 0.2 per step: a window clipped at an end, or holding the spike, reads a step off,
    // so the tolerance sits above that bias and far below the planted spike.
    let smooth = grid(|k, x| 1.0 + 0.01 * k + 0.02 * x);
    assert!(local_spikes(&smooth, 1e-6, 2, Deviation::Absolute(0.5))
        .unwrap()
        .iter()
        .all(|&m| !m));
    assert!(local_spikes(&smooth, 1e-6, 2, Deviation::Factor(2.0))
        .unwrap()
        .iter()
        .all(|&m| !m));
    let mut spiked = smooth.clone();
    spiked[2 * 7 + 3][2] *= 10.0;
    let expect: Vec<_> = (0..spiked.len()).map(|i| i == 2 * 7 + 3).collect();
    assert_eq!(
        local_spikes(&spiked, 1e-6, 2, Deviation::Absolute(0.5)).unwrap(),
        expect
    );
    assert_eq!(
        local_spikes(&spiked, 1e-6, 2, Deviation::Factor(2.0)).unwrap(),
        expect
    );
}

#[test]
fn the_end_points_of_a_key_are_never_spikes() {
    let mut rows = grid(|_, x| x);
    rows[0][2] = 1e6;
    rows[6][2] = -1e6;
    let mask = local_spikes(&rows, 1e-6, 2, Deviation::Absolute(6.0)).unwrap();
    assert!(!mask[0] && !mask[6]);
}

#[test]
fn the_multiplicative_test_refuses_a_nonpositive_quantity_and_a_factor_at_most_one() {
    let rows = grid(|_, x| x);
    assert!(local_spikes(&rows, 0., 2, Deviation::Factor(2.0)).is_err());
    assert!(local_spikes(&grid(|_, x| x + 1.0), 0., 2, Deviation::Factor(1.0)).is_err());
}

#[test]
fn a_planted_outlier_is_flagged_and_a_smooth_field_is_clean() {
    let smooth = grid(|k, x| 0.001 * k + 0.05 * x);
    assert!(spatial_outliers(&smooth, 1.0, 6)
        .unwrap()
        .iter()
        .all(|&m| !m));
    let mut spiked = smooth.clone();
    spiked[17][2] += 5.0;
    spiked[3][2] = f64::NAN;
    let mask = spatial_outliers(&spiked, 1.0, 6).unwrap();
    let expect: Vec<_> = (0..spiked.len()).map(|i| i == 17).collect();
    assert_eq!(mask, expect);
}

#[test]
fn a_coincident_other_row_does_not_displace_self_exclusion() {
    let rows = [[0., 0., 1.], [0., 0., 100.], [1., 0., 1.], [2., 0., 1.]];
    assert_eq!(
        spatial_outliers(&rows, 60., 2).unwrap(),
        [false, true, false, false]
    );
}

#[test]
fn spatial_outliers_refuse_a_vacuous_neighborhood_and_a_deleting_tolerance() {
    let rows = [[0., 0., 1.], [1., 0., 2.]];
    assert!(spatial_outliers(&rows, 0.1, 2).is_err());
    assert!(spatial_outliers(&rows, 0.1, 0).is_err());
    assert!(spatial_outliers(&rows, -1., 1).is_err());
    assert!(spatial_outliers(&[[0., 0., 0.], [1., 0., 10.], [2., 0., 20.]], 0.0, 1).is_err());
}
