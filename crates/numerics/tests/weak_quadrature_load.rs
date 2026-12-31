//! Weak forms over samples and measures issued by the caller: no geometry or dense patch assembly.

use numerics::quadrature::weak::{
    active_basis_support, batched_value_load, batched_vector_pairing_load, scatter, scatter_into,
    value_load,
};

#[test]
fn signed_scatter_retains_point_order_and_leaves_untouched_rows_alone() {
    let mut accumulator = [0.0, 8.0, 0.0, 5.0];
    scatter_into(
        &mut accumulator,
        [(0, 1.0e16), (2, -2.0), (0, 1.0), (0, -1.0e16), (2, 0.5)],
    )
    .unwrap();
    assert_eq!(accumulator, [0.0, 8.0, -1.5, 5.0]);
    assert_eq!(scatter(2, []).unwrap(), [0.0, 0.0]);
    assert_eq!(scatter(4, [(2, 1.0), (-1, 0.0), (4, 2.0)]), Err(-1));
    assert_eq!(scatter(4, [(4, 0.0)]), Err(4));
}

#[test]
fn scalar_load_integrates_signed_measure_with_changing_local_support() {
    let load = value_load(
        4,
        [2, 2],
        |q, a| [[0, 2], [2, 1]][q][a],
        |q, a| [[0.75, 0.25], [0.25, 0.75]][q][a],
        |q| [2.0, -4.0][q],
        -2.0,
    )
    .unwrap();
    assert_eq!(load, [-3.0, 6.0, 1.0, 0.0]);
    assert!(value_load(1, [1, 1], |_, _| -1, |_, _| 0.0, |_| 0.0, 0.0).is_err());
    assert!(value_load(1, [1, 1], |_, _| 0, |_, _| f64::INFINITY, |_| 1.0, 1.0).is_err());
}

#[test]
fn batched_scalar_load_keeps_cell_samples_weights_and_sources_distinct() {
    let load = batched_value_load(
        4,
        [2, 2, 2],
        |e, a| [[0, 1], [1, 2]][e][a],
        |e, q, a| [[[1.0, 0.0], [0.5, 0.5]], [[0.25, 0.75], [0.75, 0.25]]][e][q][a],
        |e, q| [[1.0, 2.0], [2.0, 4.0]][e][q],
        |e| [2.0, -0.5][e],
    )
    .unwrap();
    assert_eq!(load, [4.0, 0.25, -1.25, 0.0]);
}

#[test]
fn batched_scatter_integrates_a_cell_before_adding_it_to_shared_dofs() {
    // Cell totals are 1e16 and -1e16. Interleaving the second cell's two point
    // contributions directly into the global row instead gives (1e16 - 1e16) + 1.
    let load = batched_value_load(
        1,
        [2, 2, 1],
        |_, _| 0,
        |_, _, _| 1.0,
        |e, q| [[1.0e16, 0.0], [-1.0e16, 1.0]][e][q],
        |_| 1.0,
    )
    .unwrap();
    assert_eq!(load, [0.0]);
}

#[test]
fn batched_vector_load_pairs_the_physical_axes_before_scatter() {
    let load = batched_vector_pairing_load(
        4,
        [2, 1, 2, 2],
        |e, a| [[0, 1], [1, 2]][e][a],
        |e, _, a, d| [[[1.0, 2.0], [3.0, -1.0]], [[2.0, 1.0], [-1.0, 4.0]]][e][a][d],
        |e, _| [0.5, 2.0][e],
        |e, d| [[2.0, -1.0], [-1.0, 3.0]][e][d],
        |e| [2.0, -0.5][e],
    )
    .unwrap();
    assert_eq!(load, [0.0, 6.0, -13.0, 0.0]);
}

#[test]
fn active_support_uses_absolute_activity_and_excludes_threshold_equality() {
    let classify = |measure: [f64; 2], ratio| {
        active_basis_support(
            3,
            [2, 2],
            |_, a| a as isize,
            |q, a| [[2.0, 0.5], [2.0, 0.5]][q][a],
            |q| measure[q],
            ratio,
        )
    };
    assert_eq!(classify([1.0, -1.0], 0.25).unwrap(), [true, false, false]);
    assert_eq!(classify([1.0, -1.0], 0.125).unwrap(), [true, true, false]);
    assert!(classify([0.0, 0.0], 0.0).is_err());
    assert!(classify([1.0, -1.0], -1.0).is_err());
}
