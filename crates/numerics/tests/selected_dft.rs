//! Contract witnesses for selected complex bins and the two-axis discrete Fourier transform.

use numerics::spectral::{dft2_bins, dft_bins};
use std::f64::consts::{FRAC_PI_2, TAU};

fn close(actual: [f64; 2], expected: [f64; 2]) {
    assert!(
        (actual[0] - expected[0]).hypot(actual[1] - expected[1]) < 1e-12,
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn selected_complex_bins_preserve_caller_order_and_forward_sign() {
    // x_j = (1 + 2i) exp(i 2 pi j / 4).
    let signal = [[1., 2.], [-2., 1.], [-1., -2.], [2., -1.]];
    let bins = dft_bins(&signal, &[3, 1, 0, 1]).unwrap();
    assert_eq!(bins.len(), 4);
    for (actual, expected) in bins.into_iter().zip([[0.; 2], [4., 8.], [0.; 2], [4., 8.]]) {
        close(actual, expected);
    }
}

#[test]
fn one_bin_recovers_real_fundamental_amplitude_and_phase_without_dc() {
    // One open period: x_j = 7 + 3 cos(2πj/8 + π/3). Projection onto +1
    // gives (N/2)·A·exp(iπ/3); the DC level must not enter that bin.
    let shift = TAU / 6.;
    let samples: Vec<_> = (0..8)
        .map(|j| [7. + 3. * (TAU * f64::from(j) / 8. + shift).cos(), 0.])
        .collect();
    let bins = dft_bins(&samples, &[1]).unwrap();
    close(bins[0], [12. * shift.cos(), 12. * shift.sin()]);
    let [real, imaginary] = bins[0];
    assert!((2. * real.hypot(imaginary) / 8. - 3.).abs() < 1e-12);
    assert!((imaginary.atan2(real) - shift).abs() < 1e-12);
}

#[test]
fn a_space_time_plane_keeps_signed_direction_phase_and_row_major_order() {
    // f(t,x) = 3 + 2 cos(x - t + pi/2), on a non-square 4 x 5 grid.
    let mut field = Vec::new();
    for time in 0..4 {
        for angle in 0..5 {
            let phase = TAU * (f64::from(angle) / 5. - f64::from(time) / 4.);
            field.push(3. + 2. * (phase + FRAC_PI_2).cos());
        }
    }
    let plane = dft2_bins(&field, (4, 5), &[3, 1, 0], &[1, 4, 0]).unwrap();
    assert_eq!(plane.len(), 9);
    let zero = [0.; 2];
    let expected = [
        [0., 20.],
        zero,
        zero, // negative temporal bin, positive spatial bin
        zero,
        [0., -20.],
        zero, // conjugate direction
        zero,
        zero,
        [60., 0.], // DC
    ];
    for (actual, expected) in plane.into_iter().zip(expected) {
        close(actual, expected);
    }
}

#[test]
fn nyquist_is_returned_as_a_raw_coefficient_not_a_doubled_peak() {
    let field = [1., 1., 1., -1., -1., -1., 1., 1., 1., -1., -1., -1.];
    let bins = dft2_bins(&field, (4, 3), &[0, 2], &[0]).unwrap();
    assert_eq!(bins.len(), 2);
    close(bins[0], [0., 0.]);
    close(bins[1], [12., 0.]);
}

#[test]
fn repeated_and_reordered_axes_keep_the_requested_cartesian_layout() {
    // The impulse at (1, 1) on a 2 x 4 grid contributes (-1)^t * (-i)^x.
    let field = [0., 0., 0., 0., 0., 1., 0., 0.];
    let bins = dft2_bins(&field, (2, 4), &[1, 0, 1], &[3, 1, 3]).unwrap();
    let expected = [
        [0., -1.],
        [0., 1.],
        [0., -1.],
        [0., 1.],
        [0., -1.],
        [0., 1.],
        [0., -1.],
        [0., 1.],
        [0., -1.],
    ];
    assert_eq!(bins.len(), expected.len());
    for (actual, expected) in bins.into_iter().zip(expected) {
        close(actual, expected);
    }
}

#[test]
fn bad_axes_aliases_and_nonfinite_inputs_are_refused() {
    assert!(dft_bins(&[], &[0]).is_err());
    assert!(dft_bins(&[[1., 0.]], &[1]).is_err());
    assert!(dft_bins(&[[1., f64::NAN]], &[0]).is_err());
    assert!(dft2_bins(&[1.; 4], (2, 3), &[0], &[0]).is_err());
    assert!(dft2_bins(&[], (0, 3), &[0], &[0]).is_err());
    assert!(dft2_bins(&[1.; 6], (2, 3), &[2], &[0]).is_err());
    assert!(dft2_bins(&[1.; 6], (2, 3), &[0], &[3]).is_err());
    assert!(dft2_bins(&[f64::INFINITY; 6], (2, 3), &[0], &[0]).is_err());
}
