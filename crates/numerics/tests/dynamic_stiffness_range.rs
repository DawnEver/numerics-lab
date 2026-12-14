//! The weighted entry may be representable when its unweighted frequency power is not.

use numerics::lti::dynamic_stiffness::DynamicStiffness;
use numerics::sparse::c64;

#[test]
fn coefficient_units_can_rescue_out_of_range_frequency_powers() {
    for exponent in [600, -600] {
        let frequency = 2.0_f64.powi(exponent);
        let coefficient = 2.0_f64.powi(-exponent);
        // i^2 * omega^2 * (coefficient - 2i * coefficient) = -omega + 2i * omega.
        // A stored zero at a distinct location must retain its slot even when omega^2 overflows.
        let operators = [
            vec![],
            vec![],
            vec![
                (0, 0, c64::new(coefficient, -2.0 * coefficient)),
                (1, 1, c64::new(0.0, 0.0)),
            ],
        ];
        let matrix = DynamicStiffness::assemble(2, frequency, operators).unwrap();
        assert_eq!(matrix.matrix().indices(), [0, 1]);
        assert_eq!(
            matrix.matrix().values(),
            [c64::new(-frequency, 2.0 * frequency), c64::new(0.0, 0.0)]
        );
    }
}

#[test]
fn a_true_weighted_overflow_still_names_its_derivative_and_slot() {
    let operators = [vec![], vec![], vec![(0, 0, c64::new(1.0, 0.0))]];
    let reason = DynamicStiffness::assemble(1, 2.0_f64.powi(600), operators)
        .unwrap_err()
        .to_string();
    assert!(reason.contains("(0, 0)") && reason.contains("derivative order 2"));
}
