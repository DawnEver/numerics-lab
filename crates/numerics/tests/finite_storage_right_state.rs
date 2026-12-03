//! Analytic witnesses for a consistent right state at unchanged finite storage.

use numerics::nonlinear::finite_storage::{
    right_state, RightStateOptions, StorageEvaluation, StorageRows,
};
use numerics::sparse::{Coo, Csr};

fn matrix(rows: usize, cols: usize, entries: &[(u32, u32, f64)]) -> Csr<f64> {
    Coo::from_triplets(
        rows,
        cols,
        entries.iter().map(|&(i, _, _)| i).collect(),
        entries.iter().map(|&(_, j, _)| j).collect(),
        entries.iter().map(|&(_, _, value)| value).collect(),
    )
    .unwrap()
    .to_csr()
    .unwrap()
}

fn options() -> RightStateOptions {
    RightStateOptions {
        max_iterations: 30,
        tolerance: 1e-11,
    }
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&value, &reference) in actual.iter().zip(expected) {
        assert!((value - reference).abs() < 1e-9, "{value} != {reference}");
    }
}

fn duplicated_storage_rows() -> StorageRows {
    StorageRows {
        algebraic_rows: matrix(1, 2, &[(0, 0, -1.0), (0, 1, 1.0)]),
        stored_rows: vec![0],
    }
}

fn square_storage(state: &[f64], second_row_quadratic: bool) -> StorageEvaluation {
    let (x, y) = (state[0], state[1]);
    let q = x * x + y;
    let (dq, derivative) = if second_row_quadratic {
        (y * y, 2.0 * y)
    } else {
        (0.0, 0.0)
    };
    StorageEvaluation {
        storage: vec![q, q + dq],
        storage_jacobian: matrix(
            2,
            2,
            &[
                (0, 0, 2.0 * x),
                (0, 1, 1.0),
                (1, 0, 2.0 * x),
                (1, 1, 1.0 + derivative),
            ],
        ),
        residual: vec![0.0, y - 3.0],
        residual_jacobian: matrix(2, 2, &[(1, 1, 1.0)]),
    }
}

#[test]
fn projection_preserves_finite_storage_not_the_seed_tangent() {
    // y=3 and x²+y=4, reached on the positive branch. A frozen seed
    // tangent instead predicts x=1.25 and fails to preserve the storage.
    let right = right_state(
        &[2.0, 0.0],
        &duplicated_storage_rows(),
        options(),
        |state| square_storage(state, false),
    )
    .unwrap();
    close(&right, &[1.0, 3.0]);
    close(&square_storage(&right, false).storage, &[4.0, 4.0]);
}

#[test]
fn a_left_nullspace_valid_only_at_the_seed_is_not_coordinate_authority() {
    // The left nullspace [-1,1] holds for y=0. The constraint moves y to 3;
    // the extra y² in Q₂ makes that same row invalid beyond the seed.
    let refused = right_state(
        &[2.0, 0.0],
        &duplicated_storage_rows(),
        options(),
        |state| square_storage(state, true),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("left nullspace"), "{refused}");
}

#[test]
fn rescaling_one_valid_null_row_cannot_hide_an_invalid_sibling() {
    // Q=(x,0,0), r=(0,y/scale,z). Whichever scale is used, the projected
    // rate tangent and exact-root seed are identical, so only the null
    // space predicate can legitimately distinguish the dirty projector.
    for scale in [1.0, 2.0_f64.powi(40)] {
        let eval = |state: &[f64]| StorageEvaluation {
            storage: vec![state[0], 0.0, 0.0],
            storage_jacobian: matrix(3, 3, &[(0, 0, 1.0)]),
            residual: vec![0.0, state[1] / scale, state[2]],
            residual_jacobian: matrix(3, 3, &[(1, 1, 1.0 / scale), (2, 2, 1.0)]),
        };
        let mut rows = StorageRows {
            algebraic_rows: matrix(2, 3, &[(0, 1, scale), (1, 2, 1.0)]),
            stored_rows: vec![0],
        };
        let seed = [2.0, 0.0, 0.0];
        close(&right_state(&seed, &rows, options(), eval).unwrap(), &seed);
        rows.algebraic_rows = matrix(2, 3, &[(0, 1, scale), (1, 0, 1.0), (1, 2, 1.0)]);
        let error = right_state(&seed, &rows, options(), eval).unwrap_err();
        assert!(error.to_string().contains("left nullspace"), "{error}");
    }
}

#[test]
fn rescaling_one_coordinate_cannot_hide_a_nonzero_nullspace_product() {
    let rows = StorageRows {
        algebraic_rows: matrix(1, 2, &[(0, 1, 1.0)]),
        stored_rows: vec![0],
    };
    for scale in [1.0, 2.0_f64.powi(40)] {
        let evaluate = |state: &[f64]| StorageEvaluation {
            storage: vec![scale * state[0], state[1]],
            storage_jacobian: matrix(2, 2, &[(0, 0, scale), (1, 1, 1.0)]),
            residual: vec![0.0, scale * state[1]],
            residual_jacobian: matrix(2, 2, &[(1, 1, scale)]),
        };
        let error = right_state(&[0.0, 0.0], &rows, options(), evaluate).unwrap_err();
        assert!(error.to_string().contains("left nullspace"), "{error}");
    }
}

#[test]
fn a_flattering_issued_tangent_does_not_hide_changed_finite_storage() {
    let refused = right_state(
        &[2.0, 0.0],
        &duplicated_storage_rows(),
        options(),
        |state| {
            // The stale tangent claims that Q2-Q1 is fixed. The actual Q2 value disagrees.
            let mut evaluation = square_storage(state, false);
            evaluation.storage[1] += state[1].powi(2);
            evaluation
        },
    )
    .unwrap_err();
    assert!(refused.to_string().contains("finite-storage"), "{refused}");
}

#[test]
fn an_exact_seed_does_not_fix_an_undetermined_algebraic_state() {
    // Q=(x²,x²) fixes x=2 locally. A zero algebraic residual provides
    // no information about y, even though this seed solves the equations.
    let refused = right_state(
        &[2.0, 0.0],
        &duplicated_storage_rows(),
        options(),
        |state| {
            let x = state[0];
            StorageEvaluation {
                storage: vec![x * x, x * x],
                storage_jacobian: matrix(2, 2, &[(0, 0, 2.0 * x), (1, 0, 2.0 * x)]),
                residual: vec![0.0; 2],
                residual_jacobian: matrix(2, 2, &[]),
            }
        },
    )
    .unwrap_err();
    assert!(refused.to_string().contains("rate authority"), "{refused}");
}

#[test]
fn two_stored_rows_project_a_nonsymmetric_storage_jacobian() {
    // Q=(x+z,y,2(x+z)+3y); the declared left null row is not a right
    // null row. The right-state constraint z=0.5 gives x=0.5, y=2.
    let rows = StorageRows {
        algebraic_rows: matrix(1, 3, &[(0, 0, -2.0), (0, 1, -3.0), (0, 2, 1.0)]),
        stored_rows: vec![1, 0],
    };
    let right = right_state(&[1.0, 2.0, 0.0], &rows, options(), |state| {
        let (x, y, z) = (state[0], state[1], state[2]);
        StorageEvaluation {
            storage: vec![x + z, y, 2.0 * (x + z) + 3.0 * y],
            storage_jacobian: matrix(
                3,
                3,
                &[
                    (0, 0, 1.0),
                    (0, 2, 1.0),
                    (1, 1, 1.0),
                    (2, 0, 2.0),
                    (2, 1, 3.0),
                    (2, 2, 2.0),
                ],
            ),
            residual: vec![0.0, 0.0, z - 0.5],
            residual_jacobian: matrix(3, 3, &[(2, 2, 1.0)]),
        }
    })
    .unwrap();
    close(&right, &[0.5, 2.0, 0.5]);
}

#[test]
fn full_rank_storage_has_no_algebraic_condition_at_the_jump() {
    // 3 x' + x + 1000 = 0 fixes the right rate, not the right state.
    // Continuity of 3x is the sole state condition.
    let rows = StorageRows {
        algebraic_rows: matrix(0, 1, &[]),
        stored_rows: vec![0],
    };
    let right = right_state(&[2.0], &rows, options(), |state| StorageEvaluation {
        storage: vec![3.0 * state[0]],
        storage_jacobian: matrix(1, 1, &[(0, 0, 3.0)]),
        residual: vec![state[0] + 1000.0],
        residual_jacobian: matrix(1, 1, &[(0, 0, 1.0)]),
    })
    .unwrap();
    assert_eq!(right, [2.0]);
}

#[test]
fn zero_rank_storage_allows_the_algebraic_coordinate_to_jump() {
    // The right state is the unique root of 2x-6, with nothing to preserve.
    let rows = StorageRows {
        algebraic_rows: matrix(1, 1, &[(0, 0, 1.0)]),
        stored_rows: vec![],
    };
    let right = right_state(&[-4.0], &rows, options(), |state| StorageEvaluation {
        storage: vec![0.0],
        storage_jacobian: matrix(1, 1, &[]),
        residual: vec![2.0 * state[0] - 6.0],
        residual_jacobian: matrix(1, 1, &[(0, 0, 2.0)]),
    })
    .unwrap();
    close(&right, &[3.0]);
}
