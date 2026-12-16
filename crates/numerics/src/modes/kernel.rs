//! The declared kernel of a pencil: constants on the floating components of a cell incidence, and the small
//! bordered Schur solve that deflates such a kernel out of a shift-invert action.

use super::{ModesError, ModesOptions};

fn root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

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
    let mut parent: Vec<usize> = (0..n).collect();
    for cell in cells.chunks_exact(arity) {
        for &other in &cell[1..] {
            let (a, b) = (root(&mut parent, cell[0]), root(&mut parent, other));
            parent[a.max(b)] = a.min(b);
        }
    }
    let representative: Vec<usize> = (0..n).map(|i| root(&mut parent, i)).collect();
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `S = J22 - J21 Y` with `Y = J11^-1 J12` already solved by the caller's field solver; recovers a full solution
/// from `w = J11^-1 b1` and `b2` without assembling the field block.
pub(super) struct BorderedSchur {
    fields: usize,
    border: usize,
    response: Vec<f64>,
    lower_left: Vec<f64>,
    schur: Vec<f64>,
}

impl BorderedSchur {
    pub(super) fn new(
        fields: usize,
        border: usize,
        response: Vec<f64>,
        lower_left: Vec<f64>,
        lower_right: Vec<f64>,
    ) -> Result<Self, ModesError> {
        if fields.checked_mul(border) != Some(response.len())
            || response.len() != lower_left.len()
            || border.checked_mul(border) != Some(lower_right.len())
        {
            return Err(ModesError::Schur(
                "bordered Schur block dimensions disagree",
            ));
        }
        if response
            .iter()
            .chain(&lower_left)
            .chain(&lower_right)
            .any(|x| !x.is_finite())
        {
            return Err(ModesError::Schur("bordered Schur blocks must be finite"));
        }
        let mut schur = lower_right;
        for i in 0..border {
            for j in 0..border {
                schur[i * border + j] -= (0..fields)
                    .map(|r| lower_left[i * fields + r] * response[r * border + j])
                    .sum::<f64>();
            }
        }
        if schur.iter().any(|x| !x.is_finite()) {
            return Err(ModesError::Schur(
                "the bordered Schur complement is non-finite",
            ));
        }
        Ok(Self {
            fields,
            border,
            response,
            lower_left,
            schur,
        })
    }

    pub(super) fn recover(
        &self,
        field: &[f64],
        border_rhs: &[f64],
    ) -> Result<Vec<f64>, ModesError> {
        if field.len() != self.fields || border_rhs.len() != self.border {
            return Err(ModesError::Schur(
                "bordered Schur right-hand side sizes disagree",
            ));
        }
        if self.border == 0 {
            return Ok(field.to_vec());
        }
        let reduced: Vec<_> = border_rhs
            .iter()
            .enumerate()
            .map(|(i, b)| {
                b - dot(
                    &self.lower_left[i * self.fields..(i + 1) * self.fields],
                    field,
                )
            })
            .collect();
        let tail = crate::dense::solve(&self.schur, self.border, &reduced).ok_or(
            ModesError::Schur("the bordered Schur complement is singular or non-finite"),
        )?;
        let mut full: Vec<_> = self
            .response
            .chunks_exact(self.border)
            .zip(field)
            .map(|(row, w)| w - dot(row, &tail))
            .collect();
        full.extend(tail);
        if full.iter().any(|x| !x.is_finite()) {
            return Err(ModesError::Schur(
                "the bordered Schur solve recovered a non-finite solution",
            ));
        }
        Ok(full)
    }
}

#[cfg(test)]
mod tests {
    use super::BorderedSchur;

    #[test]
    fn a_nonsymmetric_border_recovers_a_manufactured_mixed_state() {
        // J11 = diag(2, 5), J12 = [[2, 4], [15, 20]], J21 = [[1, 5], [-4, 1]], J22 = [[3, 0], [1, 4]]; the solution
        // [3, -1, 2, -2] gives the field back-solve [1, -3] and the border load [4, -19].
        let schur = BorderedSchur::new(
            2,
            2,
            vec![1., 2., 3., 4.],
            vec![1., 5., -4., 1.],
            vec![3., 0., 1., 4.],
        )
        .unwrap();
        let result = schur.recover(&[1., -3.], &[4., -19.]).unwrap();
        for (x, want) in result.iter().zip([3., -1., 2., -2.]) {
            assert!((x - want).abs() < 1e-12);
        }
    }
}
