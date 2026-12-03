//! Fourier-series synthesis uses the positive phase on both axes.

use numerics::spectral::{DftError, dft2_bins, synthesize_fourier_2d, synthesize_real_fourier_2d};
use std::f64::consts::TAU;

const ABS_TOL: f64 = 1e-12; // Absolute tolerance on the dimensionless field.

fn close(actual: [f64; 2], expected: [f64; 2]) {
    let error = (actual[0] - expected[0]).hypot(actual[1] - expected[1]);
    assert!(error < ABS_TOL, "{actual:?} != {expected:?}");
}

#[test]
fn signed_space_time_line_keeps_its_complex_amplitude_and_phase() {
    // Temporal -1 wraps to bin 4; spatial +1 stays bin 1.
    let samples = synthesize_fourier_2d((5, 5), &[(4, 1, [2., 3.])]).unwrap();
    assert_eq!(samples.len(), 25);
    for i in 0..5 {
        close(samples[6 * i], [2., 3.]);
    }
    let (sin, cos) = (TAU / 5.).sin_cos();
    close(samples[1], [2. * cos - 3. * sin, 3. * cos + 2. * sin]);
    close(samples[5], [2. * cos + 3. * sin, 3. * cos - 2. * sin]);
}

#[test]
fn paired_bins_and_dc_recover_a_rectangular_open_grid() {
    let field: Vec<_> = (0..4)
        .flat_map(|t| {
            (0..5).map(move |x| 3. - 2. * (TAU * (f64::from(x) / 5. - f64::from(t) / 4.)).sin())
        })
        .collect();
    let raw = dft2_bins(&field, (4, 5), &[0, 3, 1], &[0, 1, 4]).unwrap();
    let normalized = |raw_bin: usize| raw[raw_bin].map(|component| component / 20.);
    let modes = [
        (0, 0, normalized(0)),
        (3, 1, normalized(4)),
        (1, 4, normalized(8)),
    ];
    let synthesized = synthesize_fourier_2d((4, 5), &modes).unwrap();
    assert_eq!(synthesized.len(), field.len());
    for (actual, expected) in synthesized.into_iter().zip(field) {
        close(actual, [expected, 0.]);
    }
}

#[test]
fn empty_modes_form_zero_and_bad_modes_do_not_alias() {
    assert_eq!(synthesize_fourier_2d((2, 3), &[]).unwrap(), [[0.; 2]; 6]);
    assert!(synthesize_fourier_2d((0, 3), &[]).is_err());
    assert!(synthesize_fourier_2d((usize::MAX, 2), &[]).is_err());
    assert!(synthesize_fourier_2d((2, 3), &[(2, 0, [1., 0.])]).is_err());
    assert!(synthesize_fourier_2d((2, 3), &[(0, 3, [1., 0.])]).is_err());
    assert!(synthesize_fourier_2d((2, 3), &[(0, 0, [1., f64::NAN])]).is_err());
}

#[test]
fn only_the_finished_synthesis_has_to_fit_in_f64() {
    let positive = (0, 0, [1e308, 0.]);
    let negative = (0, 0, [-1e308, 0.]);
    assert_eq!(
        synthesize_fourier_2d((1, 1), &[positive, positive, negative, negative]).unwrap(),
        [[0.; 2]]
    );
    assert_eq!(
        synthesize_fourier_2d((1, 1), &[positive, positive]),
        Err(DftError::NonfiniteOutput)
    );
    assert_eq!(
        synthesize_real_fourier_2d((1, 1), &[positive, positive, negative, negative]).unwrap(),
        [0.]
    );
    assert_eq!(
        synthesize_real_fourier_2d((1, 1), &[positive, positive]),
        Err(DftError::NonfiniteOutput)
    );
}

#[test]
fn real_synthesis_does_not_require_the_discarded_quadrature_to_fit() {
    let modes = [(0, 0, [1., 1e308]), (0, 0, [0., 1e308])];
    assert_eq!(
        synthesize_fourier_2d((1, 4), &modes),
        Err(DftError::NonfiniteOutput)
    );
    let real = synthesize_real_fourier_2d((1, 4), &modes).unwrap();
    for value in real {
        close([value, 0.], [1., 0.]);
    }
    let alternating = [(1, 1, [2., 0.])];
    assert_eq!(
        synthesize_real_fourier_2d((2, 2), &alternating).unwrap(),
        [2., -2., -2., 2.]
    );
}

#[test]
fn discarded_dc_quadrature_cannot_erase_a_tiny_real_output() {
    let modes = [(0, 0, [1e-200, 1e308]), (0, 0, [0., 1e308])];
    assert_eq!(
        synthesize_real_fourier_2d((1, 4), &modes).unwrap(),
        [1e-200; 4]
    );
}
