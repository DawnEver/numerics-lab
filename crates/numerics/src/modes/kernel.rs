//! The declared kernel of a pencil: constants on the floating components of a cell incidence.

use super::{ModesError, ModesOptions};
use crate::linear::constrained::floating_gauge::Components;

/// The floating components of a cell incidence: `labels[i]` is the column of node `i`'s component, or `None` when
/// a pinned node anchors that component; the count is the number of floating components.
///
/// `cells` holds rows of `arity` node indices; every node of a cell is connected. Isolated nodes are components of
/// their own. Columns are numbered in the order of each component's lowest node.
///
/// # Errors
/// [`ModesError::Invalid`] for a zero arity, a ragged cell array, or a node or pin outside `0..n`.
pub fn floating_components(
    n: usize,
    cells: &[usize],
    arity: usize,
    pins: &[usize],
) -> Result<(Vec<Option<usize>>, usize), ModesError> {
    if arity == 0 || !cells.len().is_multiple_of(arity) {
        return Err(ModesError::Invalid(
            "cell incidence needs nonempty rows of a fixed width",
        ));
    }
    if cells.iter().chain(pins).any(|&i| i >= n) {
        return Err(ModesError::Invalid("a cell node or pin is outside 0..n"));
    }
    let mut components = Components::new(n);
    for cell in cells.chunks_exact(arity) {
        for &other in &cell[1..] {
            components.connect(cell[0], other);
        }
    }
    let representative = components.representatives();
    let mut anchored = vec![false; n];
    for &pin in pins {
        anchored[representative[pin]] = true;
    }
    let mut column = vec![None; n];
    let mut count = 0;
    for i in 0..n {
        if representative[i] == i && !anchored[i] {
            column[i] = Some(count);
            count += 1;
        }
    }
    Ok((
        representative.into_iter().map(|r| column[r]).collect(),
        count,
    ))
}

/// The indicator columns of the floating components ([`floating_components`]), ready as the declared kernel of
/// [`super::nearest_with_kernel`]; `None` when there is no floating component, when every node floats alone, or
/// when the count exceeds [`ModesOptions::max_deflation_rank`] (a low-rank dense border, not one per node).
///
/// # Errors
/// As [`floating_components`].
pub fn constant_component_basis(
    n: usize,
    cells: &[usize],
    arity: usize,
    pins: &[usize],
    opts: &ModesOptions,
) -> Result<Option<Vec<Vec<f64>>>, ModesError> {
    let (labels, count) = floating_components(n, cells, arity, pins)?;
    Ok(
        (0 < count && count < n && count <= opts.max_deflation_rank).then(|| {
            (0..count)
                .map(|j| labels.iter().map(|&l| f64::from(l == Some(j))).collect())
                .collect()
        }),
    )
}
