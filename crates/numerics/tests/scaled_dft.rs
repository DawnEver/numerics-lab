//! Raw coefficients survive a large intermediate provided the requested result is representable.

use numerics::spectral::{DftError, dft_bins, dft2_bins, synthesize_fourier_2d};

#[test]
fn selected_dc_keeps_a_small_sample_between_canceling_terms() {
    let large = 2_f64.powi(60);
    let samples = [[large, -large], [1., -2.], [-large, large]];
    assert_eq!(dft_bins(&samples, &[0]).unwrap(), [[1., -2.]]);
    assert_eq!(
        dft2_bins(&[large, 1., -large], (3, 1), &[0], &[0]).unwrap(),
        [[1., 0.]]
    );
}

#[test]
fn one_dimensional_cancellation_keeps_a_sample_below_the_scaled_range() {
    let large = 1e308;
    let small = 1e-100;
    // The signed terms cancel without overflow in the raw sum. The small
    // sample is representable in input/output units but not after scaling.
    let samples = [[large, -large], [small, -small], [-large, large]];
    assert_eq!(dft_bins(&samples, &[0]).unwrap(), [[small, -small]]);
}

#[test]
fn two_dimensional_temporal_cancellation_preserves_the_small_spatial_mode() {
    let large = 8e307;
    let small = 1e-100;
    let field = [large, 0., small, 0., -large, 0.];
    assert_eq!(
        dft2_bins(&field, (3, 2), &[0], &[0, 1]).unwrap(),
        [[small, 0.]; 2],
    );
    // When the unscaled spatial pass really overflows, the normalized pass
    // must still recover a finite answer despite the heterogeneous input.
    let overflowing = [1e308, 1e308, small, 0., -small, 0., -1e308, -1e308];
    assert_eq!(
        dft2_bins(&overflowing, (4, 2), &[0], &[0]).unwrap(),
        [[0., 0.]]
    );
}

#[test]
fn synthesis_retains_a_small_mode_between_canceling_contributions() {
    let large = 2_f64.powi(60);
    let modes = [
        (0, 0, [large, -large]),
        (0, 0, [1., -2.]),
        (0, 0, [-large, large]),
    ];
    assert_eq!(
        synthesize_fourier_2d((2, 3), &modes).unwrap(),
        [[1., -2.]; 6]
    );
}

#[test]
fn separable_passes_do_not_overflow_before_the_final_cancellation() {
    let large = 1e308;
    // The two raw spatial sums are outside f64, but the 2-D DC is exactly zero.
    let field = [large, large, -large, -large];
    let coefficients = dft2_bins(&field, (2, 2), &[0], &[0]).unwrap();
    assert_eq!(coefficients, [[0.0; 2]]);

    // The same intermediate without the other row really is out of range.
    assert_eq!(
        dft_bins(&[[large, 0.0]; 2], &[0]),
        Err(DftError::NonfiniteOutput)
    );
}

#[test]
fn cardinal_roots_do_not_create_a_quadrature_component_at_large_scale() {
    let large = 8e307;
    assert_eq!(
        dft_bins(&[[large, 0.0], [-large, 0.0]], &[1]).unwrap(),
        [[2.0 * large, 0.0]]
    );
    let spatial = [[large, 0.0], [0.0, large], [-large, 0.0], [0.0, -large]];
    let samples = synthesize_fourier_2d((2, 4), &[(1, 1, spatial[0])]).unwrap();
    for i in 0..4 {
        assert_eq!(samples[i], spatial[i]);
        assert_eq!(samples[i + 4], spatial[i].map(|component| -component));
    }
}
