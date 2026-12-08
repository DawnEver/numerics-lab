//! Projection of an edge vector off the discrete gradients of the free nodes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names
)] // small fixed test systems indexed and valued by hand

use crate::linear::gradient_projection::{project_off_gradients, GradientProjectionError};

/// The 2x3 grid's edges: rows 0-1-2 / 3-4-5, horizontal then vertical.
const GRID: [[usize; 2]; 7] = [[0, 1], [1, 2], [3, 4], [4, 5], [0, 3], [1, 4], [2, 5]];

fn gradient(potential: &[f64], edges: &[[usize; 2]]) -> Vec<f64> {
    edges
        .iter()
        .map(|&[a, b]| potential[b] - potential[a])
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn a_triangle_with_one_fixed_node_keeps_only_its_circulation() {
    // Closed form: the circulation 3 - 2 - 4 = -3 spreads over three edges as (-1, -1, +1).
    let p = project_off_gradients(
        &[3.0, -2.0, 4.0],
        &[[0, 1], [1, 2], [0, 2]],
        &[false, true, true],
    )
    .unwrap();
    let err = max_abs(&p, &[-1.0, -1.0, 1.0]);
    eprintln!("triangle: max error {err:.3e}");
    assert!(err <= 1e-14);
}

fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_result_is_orthogonal_to_every_free_gradient_and_the_projection_is_idempotent() {
    let free = [false, true, true, true, true, false];
    let load = [1.0, -0.5, 2.0, 0.25, -1.5, 3.0, 0.75];
    let p = project_off_gradients(&load, &GRID, &free).unwrap();
    for node in (0..6).filter(|&i| free[i]) {
        let mut potential = [0.0; 6];
        potential[node] = 1.0;
        let inner = dot(&p, &gradient(&potential, &GRID));
        eprintln!("grid: <p, grad e_{node}> = {inner:.3e}");
        assert!(inner.abs() <= 1e-14);
    }
    let again = project_off_gradients(&p, &GRID, &free).unwrap();
    assert!(max_abs(&again, &p) <= 1e-14);
}

#[test]
fn a_free_gradient_projects_to_zero_and_a_fixed_one_survives() {
    let free = [false, true, true, true, true, false];
    let free_potential = [0.0, 1.0, -2.0, 0.5, 3.0, 0.0];
    let p = project_off_gradients(&gradient(&free_potential, &GRID), &GRID, &free).unwrap();
    assert!(p.iter().all(|v| v.abs() <= 1e-14), "{p:?}");
    // With no free node there is nothing to project off.
    let load = [1.0; 7];
    assert_eq!(
        project_off_gradients(&load, &GRID, &[false; 6]).unwrap(),
        load
    );
}

#[test]
fn refusals_name_their_cause() {
    assert!(matches!(
        project_off_gradients(&[1.0], &GRID, &[true; 6]),
        Err(GradientProjectionError::LoadCount { edges: 7, loads: 1 })
    ));
    assert!(matches!(
        project_off_gradients(&[1.0], &[[0, 9]], &[true; 6]),
        Err(GradientProjectionError::NodeOutOfRange {
            edge: 0,
            node: 9,
            ..
        })
    ));
    assert!(matches!(
        project_off_gradients(
            &[f64::NAN; 7],
            &GRID,
            &[true, true, true, true, true, false]
        ),
        Err(GradientProjectionError::Solve(_))
    ));
}

#[test]
fn a_component_with_no_fixed_node_is_grounded_and_still_projected() {
    // Every node free (one component) plus an isolated free node 6: the Laplacian alone would be singular.
    let free = [true; 7];
    let load = [1.0, -0.5, 2.0, 0.25, -1.5, 3.0, 0.75];
    let p = project_off_gradients(&load, &GRID, &free).unwrap();
    for node in 0..7 {
        let mut potential = [0.0; 7];
        potential[node] = 1.0;
        let inner = dot(&p, &gradient(&potential, &GRID));
        assert!(inner.abs() <= 1e-14, "node {node}: {inner:.3e}");
    }
    // Grounding is a gauge: fixing node 0 by hand gives the same projection.
    let fixed_once =
        project_off_gradients(&load, &GRID, &[false, true, true, true, true, true, true]).unwrap();
    assert!(max_abs(&p, &fixed_once) <= 1e-14);
}
