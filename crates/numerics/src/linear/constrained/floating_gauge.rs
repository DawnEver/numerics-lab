//! One sparse scan for the reference DOFs of a declared floating field.
//!
//! The components of a CELL incidence, and the constants on them, are [`crate::modes::floating_components`].

use crate::sparse::Csr;

/// What connects two coordinates of the operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// The caller explicitly owns the topology, including stored zero entries.
    StoredPattern,
    /// The topology comes from the accumulated operator, after exact cancellation.
    NonzeroCoefficients,
}

const RELATIVE_NULL_BAR: f64 = 1e-9;

fn root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// Connected components by union-find; a component is named by its lowest member.
pub(crate) struct Components(Vec<usize>);

impl Components {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    pub(crate) fn connect(&mut self, a: usize, b: usize) {
        let a = root(&mut self.0, a);
        let b = root(&mut self.0, b);
        self.0[a.max(b)] = a.min(b);
    }

    /// The lowest member of each member's component.
    pub(crate) fn representatives(mut self) -> Vec<usize> {
        for i in 0..self.0.len() {
            self.0[i] = root(&mut self.0, i);
        }
        self.0
    }
}

/// Return one reference per floating component reached by the declared field.
/// With no supplied coordinate vector the probe field is the all-ones constant.
/// The reference is the lowest DOF the field moves, listed in component order.
///
/// # Errors
/// As [`references_rows`].
pub fn references(
    operator: &Csr,
    constant: Option<&[f64]>,
    connectivity: Connectivity,
) -> Result<Vec<usize>, String> {
    references_rows(
        operator.shape(),
        operator.indptr(),
        operator.indices(),
        operator.values(),
        constant,
        connectivity,
    )
}

/// The same scan on an authored CSR view. No sorting, copying, or zero pruning
/// is needed when the caller already owns the operator in this representation.
///
/// # Errors
/// A non-square or non-finite operator, a constant of the wrong length, invalid offsets or columns, or a non-finite
/// probe residual.
pub fn references_rows<I: Copy + TryInto<usize>>(
    (n, m): (usize, usize),
    pointers: &[I],
    columns: &[I],
    values: &[f64],
    constant: Option<&[f64]>,
    connectivity: Connectivity,
) -> Result<Vec<usize>, String> {
    if n != m
        || constant.is_some_and(|x| x.len() != n || x.iter().any(|v| !v.is_finite()))
        || values.iter().any(|v| !v.is_finite())
    {
        return Err(
            "floating gauge needs a finite square operator and matching constant coordinates"
                .into(),
        );
    }
    let offset = |index: I| index.try_into().ok();
    if n.checked_add(1) != Some(pointers.len())
        || columns.len() != values.len()
        || pointers.first().copied().and_then(offset) != Some(0)
        || pointers.last().copied().and_then(offset) != Some(values.len())
        || pointers
            .windows(2)
            .any(|pair| match (offset(pair[0]), offset(pair[1])) {
                (Some(start), Some(end)) => start > end || end > values.len(),
                _ => true,
            })
        || columns
            .iter()
            .copied()
            .any(|index| offset(index).is_none_or(|j| j >= n))
    {
        return Err("floating gauge CSR offsets or columns are invalid".into());
    }
    let mut components = Components::new(n);
    for (i, window) in pointers.windows(2).enumerate() {
        for k in offset(window[0]).unwrap()..offset(window[1]).unwrap() {
            if let Connectivity::NonzeroCoefficients = connectivity {
                if values[k] == 0.0 {
                    continue;
                }
            }
            components.connect(i, offset(columns[k]).unwrap());
        }
    }
    let component = components.representatives();
    let mut worst = vec![0.0_f64; n];
    let mut first = vec![n; n];
    let mut diagonal_scale = 0.0_f64;
    let value_at = |i| constant.map_or(1.0, |x| x[i]);
    for (i, window) in pointers.windows(2).enumerate() {
        let mut residual = 0.0_f64;
        let mut diagonal = 0.0_f64;
        for k in offset(window[0]).unwrap()..offset(window[1]).unwrap() {
            let j = offset(columns[k]).unwrap();
            if j == i {
                diagonal += values[k];
            }
            if component[j] == component[i] {
                residual += values[k] * value_at(j);
            }
        }
        diagonal_scale = diagonal_scale.max(diagonal.abs());
        if !residual.is_finite() || !diagonal.is_finite() {
            return Err("floating gauge null-probe residual is non-finite".into());
        }
        let c = component[i];
        worst[c] = worst[c].max(residual.abs());
        if value_at(i) != 0.0 {
            first[c] = first[c].min(i);
        }
    }
    let threshold = RELATIVE_NULL_BAR
        * if diagonal_scale == 0.0 {
            1.0
        } else {
            diagonal_scale
        };
    Ok(first
        .into_iter()
        .zip(worst)
        .filter_map(|(dof, error)| (dof != n && error < threshold).then_some(dof))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::Coo;

    #[test]
    fn stored_topology_and_cancelled_coefficients_are_distinct() {
        let operator = Coo::from_triplets(2, 2, vec![0, 1, 1], vec![1, 0, 1], vec![0.0, 0.0, 2.0])
            .unwrap()
            .to_csr()
            .unwrap();
        assert_eq!(
            references(&operator, None, Connectivity::StoredPattern).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(
            references(&operator, None, Connectivity::NonzeroCoefficients).unwrap(),
            [0]
        );
    }
}
