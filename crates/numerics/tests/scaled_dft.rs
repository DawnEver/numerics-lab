//! Raw coefficients survive a large intermediate provided the requested result is representable.

use numerics::spectral::{dft2_bins, dft_bins, synthesize_fourier_2d, DftError};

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
