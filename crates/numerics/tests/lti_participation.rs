use faer::c64;
use numerics::lti::participation::{
    modal_participation, participation_factors, ModalParticipation,
};

const EYE2: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

fn sorted(mut modes: Vec<ModalParticipation>) -> Vec<ModalParticipation> {
    modes.sort_by(|x, y| {
        (x.eigenvalue.re + x.eigenvalue.im).total_cmp(&(y.eigenvalue.re + y.eigenvalue.im))
    });
    modes
}

fn close(a: &[f64], b: &[f64]) {
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-10),
        "{a:?} != {b:?}"
    );
}

#[test]
fn triangular_states_own_their_diagonal_modes() {
    // A = [[-1, 1], [0, -2]]: l(-1) = [1, 1], r(-1) = [1, 0]; l(-2) = [0, 1], r(-2) = [1, -1] by hand.
    let modes = sorted(modal_participation(&[-1.0, 1.0, 0.0, -2.0], &EYE2, 2).unwrap());
    assert!((modes[0].eigenvalue - c64::new(-2.0, 0.0)).norm() < 1e-12);
    close(&modes[0].factors, &[0.0, 1.0]);
    close(&modes[1].factors, &[1.0, 0.0]);
}

#[test]
fn symmetric_coupling_shares_each_mode_equally() {
    // A = [[-2, 1], [1, -2]]: modes -3 (r = [1, -1]) and -1 (r = [1, 1]), each half per state.
    for mode in modal_participation(&[-2.0, 1.0, 1.0, -2.0], &EYE2, 2).unwrap() {
        close(&mode.factors, &[0.5, 0.5]);
    }
}

#[test]
fn factors_are_invariant_to_state_scaling_and_the_mass_matrix() {
    // x' = T x with T = diag(1, 10) gives A' = T A T^-1; E = diag(2, 1) with A scaled by rows keeps the modes.
    let base = sorted(modal_participation(&[-1.0, 3.0, -2.0, -4.0], &EYE2, 2).unwrap());
    let scaled = sorted(modal_participation(&[-1.0, 0.3, -20.0, -4.0], &EYE2, 2).unwrap());
    let massed =
        sorted(modal_participation(&[-2.0, 6.0, -2.0, -4.0], &[2.0, 0.0, 0.0, 1.0], 2).unwrap());
    for ((b, s), m) in base.iter().zip(&scaled).zip(&massed) {
        assert!(
            (b.eigenvalue - s.eigenvalue).norm() < 1e-10
                && (b.eigenvalue - m.eigenvalue).norm() < 1e-10
        );
        close(&b.factors, &s.factors);
        close(&b.factors, &m.factors);
    }
}

#[test]
fn an_oscillatory_pair_sums_to_one_per_mode() {
    let modes = modal_participation(&[0.0, 1.0, -1.0, -0.2], &EYE2, 2).unwrap();
    assert_eq!(modes.len(), 2);
    for mode in &modes {
        assert!(mode.eigenvalue.im.abs() > 0.9);
        close(&[mode.factors.iter().sum()], &[1.0]);
    }
    close(&modes[0].factors, &modes[1].factors);
}

#[test]
fn an_algebraic_tie_is_not_a_mode() {
    // E = diag(1, 1, 0): the third row is a constraint, leaving two finite modes in the 3x3 pencil.
    let a = [-1.0, 0.0, 1.0, 0.0, -2.0, 1.0, 0.0, 0.0, 1.0];
    let e = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let modes = modal_participation(&a, &e, 3).unwrap();
    assert_eq!(modes.len(), 2);
    for mode in &modes {
        close(&[mode.factors.iter().sum()], &[1.0]);
    }
}

#[test]
fn a_one_state_pencil_is_its_ratio() {
    let modes = modal_participation(&[-6.0], &[2.0], 1).unwrap();
    assert_eq!(
        modes,
        vec![ModalParticipation {
            eigenvalue: c64::new(-3.0, 0.0),
            factors: vec![1.0]
        }]
    );
    assert_eq!(
        modal_participation(&[1.0], &[0.0], 1).unwrap(),
        [] as [numerics::lti::ModalParticipation; 0]
    );
}

#[test]
fn a_defective_mode_is_refused_with_its_cause() {
    // Jordan block: r = [1, 0], l = [0, 1] give lᴴ E r = 0.
    let one = c64::new(1.0, 0.0);
    let zero = c64::new(0.0, 0.0);
    let err = participation_factors(&[zero, one], &[one, zero], &EYE2, 2).unwrap_err();
    assert!(err.contains("defective"), "{err}");
}
