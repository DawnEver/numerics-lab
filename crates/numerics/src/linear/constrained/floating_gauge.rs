//! One sparse scan for the reference DOFs of a declared floating field.

use crate::sparse::Csr;

#[derive(Clone, Copy)]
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

struct Components(Vec<usize>);

impl Components {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    fn connect(&mut self, a: usize, b: usize) {
        let a = root(&mut self.0, a);
        let b = root(&mut self.0, b);
        self.0[a.max(b)] = a.min(b);
    }

    fn representatives(mut self) -> Vec<usize> {
        for i in 0..self.0.len() {
            self.0[i] = root(&mut self.0, i);
        }
        self.0
    }
}

/// Connected nodal domains by issued cell incidence, including isolated nodes.
/// Labels are contiguous and ordered by the first node of each component.
fn incidence_components(
    n: usize,
    cells: &[i64],
    arity: usize,
) -> Result<(Vec<usize>, usize), String> {
    if arity == 0 || cells.len() % arity != 0 {
        return Err("cell incidence needs nonempty rows of a fixed width".into());
    }
    let node = |i| {
        usize::try_from(i)
            .ok()
            .filter(|&i| i < n)
            .ok_or_else(|| format!("cell node {i} outside 0..{n}"))
    };
    let mut components = Components::new(n);
    for cell in cells.chunks_exact(arity) {
        let first = node(cell[0])?;
        for &other in &cell[1..] {
            components.connect(first, node(other)?);
        }
    }
    let mut labels = vec![0; n];
    let mut count = 0;
    for (i, representative) in components.representatives().into_iter().enumerate() {
        if i == representative {
            labels[i] = count;
            count += 1;
        } else {
            labels[i] = labels[representative];
        }
    }
    Ok((labels, count))
}

/// One constant on each domain not anchored by an issued pinned node. A
/// grounded domain has no such column, even at its unpinned nodes.
pub fn floating_incidence_components(
    n: usize,
    cells: &[i64],
    arity: usize,
    pins: &[i64],
) -> Result<(Vec<Option<usize>>, usize), String> {
    let (labels, components) = incidence_components(n, cells, arity)?;
    let mut anchored = vec![false; components];
    for &pin in pins {
        let node = usize::try_from(pin)
            .ok()
            .filter(|&i| i < n)
            .ok_or_else(|| format!("pinned node {pin} outside 0..{n}"))?;
        anchored[labels[node]] = true;
    }
    let mut rank = 0;
    let columns: Vec<_> = anchored
        .into_iter()
        .map(|held| {
            if held {
                None
            } else {
                let column = rank;
                rank += 1;
                Some(column)
            }
        })
        .collect();
    Ok((
        labels
            .into_iter()
            .map(|component| columns[component])
            .collect(),
        rank,
    ))
}

/// Return one reference per floating component reached by the declared field.
/// With no supplied coordinate vector the probe field is the all-ones constant.
/// The reference is the lowest DOF the field moves, listed in component order.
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
    fn cell_incidence_joins_interleaved_domains_and_preserves_isolated_nodes() {
        let (labels, n) = incidence_components(8, &[4, 1, 3, 7, 0, 5, 6, 7, 5], 3).unwrap();
        assert_eq!(labels, [0, 1, 2, 1, 1, 0, 0, 0]);
        assert_eq!(n, 3);
        assert!(incidence_components(2, &[0, 2], 2).is_err());
        assert!(incidence_components(2, &[0, -1], 2).is_err());
    }

    #[test]
    fn a_pin_removes_the_constant_on_its_entire_issued_domain_only() {
        let (labels, rank) =
            floating_incidence_components(6, &[0, 2, 4, 1, 3, 5], 3, &[2]).unwrap();
        assert_eq!(rank, 1);
        assert_eq!(labels, [None, Some(0), None, Some(0), None, Some(0)]);
        assert!(floating_incidence_components(6, &[0, 2, 4, 1, 3, 5], 3, &[6]).is_err());
    }

    #[test]
    fn stored_topology_and_cancelled_coefficients_are_distinct() {
        let operator = Coo::from_triplets(2, 2, vec![0, 1, 1], vec![1, 0, 1], vec![0.0, 0.0, 2.0])
            .unwrap()
            .to_csr()
            .unwrap();
        assert!(references(&operator, None, Connectivity::StoredPattern)
            .unwrap()
            .is_empty());
        assert_eq!(
            references(&operator, None, Connectivity::NonzeroCoefficients).unwrap(),
            [0]
        );
    }
}
