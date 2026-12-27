//! Euclidean projection of an edge vector off the discrete gradients of a graph's free nodes.
//!
//! On an oriented graph, the gradient of a node potential `phi` is the edge vector `(G phi)_e = phi_b - phi_a` for
//! edge `e = (a, b)`. Given which nodes are free (fixed nodes hold `phi = 0`), [`project_edge_load`] returns
//! `p = f - G phi` with `G^T G phi = G^T f` over the free nodes: the component of `f` orthogonal to every free
//! gradient -- its circulation plus whatever flows into fixed nodes. `G^T G` is the graph Laplacian, solved by the
//! guarded direct solve. A free component that touches no fixed node has a constant potential with no gradient,
//! so one of its nodes is grounded: that removes the Laplacian's null space without changing the span of the
//! gradients, and the projection is the same.

use super::constrained::floating_gauge::Components;
use super::{solve_direct, LinearSolveError};
use crate::sparse::{Coo, SparseError};
use std::fmt;

/// Why a gradient projection refused.
#[derive(Debug, Clone, PartialEq)]
pub enum GradientProjectionError {
    /// Not one load per edge.
    LoadCount {
        /// How many edges.
        edges: usize,
        /// How many loads.
        loads: usize,
    },
    /// An edge names a node past the node count.
    NodeOutOfRange {
        /// The edge.
        edge: usize,
        /// The node it names.
        node: usize,
        /// How many nodes.
        nodes: usize,
    },
    /// More free nodes than a `u32` sparse index holds.
    TooManyFreeNodes {
        /// How many nodes were declared.
        nodes: usize,
    },
    /// The sparse matrix construction refused.
    Capacity(SparseError),
    /// The Laplacian solve refused (a non-finite load, or a residual past the direct guard).
    Solve(LinearSolveError),
}

impl fmt::Display for GradientProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoadCount { edges, loads } => {
                write!(
                    f,
                    "gradient projection needs one load per edge; got {edges} edges and {loads} loads"
                )
            }
            Self::NodeOutOfRange { edge, node, nodes } => {
                write!(
                    f,
                    "edge {edge} names node {node}, past the {nodes} nodes declared"
                )
            }
            Self::TooManyFreeNodes { nodes } => write!(
                f,
                "gradient projection: {nodes} nodes exceed the u32 sparse index limit ({})",
                u32::MAX
            ),
            Self::Capacity(e) => write!(f, "gradient projection: {e}"),
            Self::Solve(e) => write!(
                f,
                "the gradient projection's Laplacian solve refused ({e}); are the loads finite?"
            ),
        }
    }
}

impl std::error::Error for GradientProjectionError {}

/// `load - G phi`, the part of an edge vector orthogonal to the gradients of the free nodes.
///
/// `edges[e] = [a, b]` orients edge `e` from `a` to `b`; `free_nodes[i]` says whether node `i`'s potential is
/// free. A self-loop carries no gradient and passes through unchanged.
///
/// # Errors
/// [`GradientProjectionError::LoadCount`], [`GradientProjectionError::NodeOutOfRange`],
/// [`GradientProjectionError::TooManyFreeNodes`], [`GradientProjectionError::Capacity`],
/// [`GradientProjectionError::Solve`].
pub fn project_edge_load(
    load: &[f64],
    edges: &[[usize; 2]],
    free_nodes: &[bool],
) -> Result<Vec<f64>, GradientProjectionError> {
    if load.len() != edges.len() {
        return Err(GradientProjectionError::LoadCount {
            edges: edges.len(),
            loads: load.len(),
        });
    }
    let nodes = free_nodes.len();
    for (edge, pair) in edges.iter().enumerate() {
        if let Some(&node) = pair.iter().find(|&&i| i >= nodes) {
            return Err(GradientProjectionError::NodeOutOfRange { edge, node, nodes });
        }
    }
    let free_nodes = grounded(free_nodes, edges);
    let mut count = 0_u32;
    let mut slot = Vec::with_capacity(nodes);
    for &free in &free_nodes {
        slot.push(free.then_some(count));
        if free {
            count = count
                .checked_add(1)
                .ok_or(GradientProjectionError::TooManyFreeNodes { nodes })?;
        }
    }
    if count == 0 {
        return Ok(load.to_vec());
    }
    let size = count as usize;
    let mut laplacian = Coo::with_capacity(size, size, 4 * edges.len());
    let mut rhs = vec![0.0; size];
    for (&[start, end], &f) in edges.iter().zip(load) {
        if start == end {
            continue;
        }
        let (a, b) = (slot[start], slot[end]);
        for (node, sign) in [(a, -1.0), (b, 1.0)] {
            if let Some(i) = node {
                laplacian.push_unchecked(i, i, 1.0);
                rhs[i as usize] += sign * f;
            }
        }
        if let (Some(i), Some(j)) = (a, b) {
            laplacian.push_unchecked(i, j, -1.0);
            laplacian.push_unchecked(j, i, -1.0);
        }
    }
    let laplacian = laplacian
        .to_csr()
        .map_err(GradientProjectionError::Capacity)?;
    let phi = solve_direct(&laplacian, &rhs).map_err(GradientProjectionError::Solve)?;
    let potential = |node: usize| slot[node].map_or(0.0, |i| phi[i as usize]);
    Ok(edges
        .iter()
        .zip(load)
        .map(|(&[a, b], &f)| f - (potential(b) - potential(a)))
        .collect())
}

/// `free_nodes` with the lowest node of every free component that reaches no fixed node made fixed (the same
/// floating-component scan as [`super::constrained::floating_gauge`], on the edge graph).
fn grounded(free_nodes: &[bool], edges: &[[usize; 2]]) -> Vec<bool> {
    let n = free_nodes.len();
    let mut components = Components::new(n);
    for &[a, b] in edges {
        if free_nodes[a] && free_nodes[b] {
            components.connect(a, b);
        }
    }
    let lowest = components.representatives();
    let mut anchored = vec![false; n];
    for &[a, b] in edges {
        if free_nodes[a] != free_nodes[b] {
            anchored[lowest[if free_nodes[a] { a } else { b }]] = true;
        }
    }
    (0..n)
        .map(|i| free_nodes[i] && (lowest[i] != i || anchored[i]))
        .collect()
}
