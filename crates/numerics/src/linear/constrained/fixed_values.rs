//! Fixed values (Dirichlet pinning) — pure algebra, no physics, no mesh.
//!
//! The Rust mirror of `python/numerics_lab/linear/constrained/fixed_values.py`. It pins an
//! assembly's COO stream ([`apply_dirichlet_triplets`]); [`super::pin_rows`] pins a matrix that
//! is already built.
//!
//! # Both scalar types, one implementation
//!
//! The Python's `apply_dirichlet_triplets` is dtype-agnostic on purpose: a complex system pins a
//! complex value through it, and a real-only implementation would silently drop the imaginary
//! part. [`apply_dirichlet_triplets`] is generic over [`Scalar`] for the same reason, so a `c64`
//! pin keeps both components and the pinned triplets feed a `Coo<c64>` directly.

use crate::sparse::{Coo, Csr, Scalar, SparseError};

/// A Dirichlet group: one prescribed value and the indices it is imposed on.
///
/// The Python keys a `dict` by VALUE (`{value: index_ids}`) because that is the shape the
/// FEA/harmonic boundary maps already use. A `f64` cannot be a hash key in Rust, and it should
/// not be one in Python either — two groups whose values differ by an ulp are different keys —
/// so the port carries the pairs as a SEQUENCE, which is also what `dict` iteration order gives.
#[derive(Debug, Clone, PartialEq)]
pub struct DirichletGroup<T = f64> {
    /// The prescribed value.
    pub value: T,
    /// The indices it is imposed on. Duplicates are collapsed, mirroring the Python's
    /// `np.unique`.
    pub indices: Vec<u32>,
}

/// Exact identity equations may be lifted without changing the free operator.
/// This undoes row-only pinning's artificial asymmetry, not physical asymmetry.
///
/// # Errors
/// [`SparseError::NotSquare`], [`SparseError::ShapeMismatch`] for an `rhs` of the wrong length, or an
/// index the rebuilt matrix refuses.
///
/// # Panics
/// If an index exceeds `u32::MAX`, which the source CSR's `u32` indices rule out.
// An identity row is detected by an exact unit diagonal on purpose.
#[allow(clippy::float_cmp)]
pub fn lift_identity_rows(
    matrix: &Csr,
    rhs: &[f64],
) -> Result<(Csr, Vec<f64>, Vec<usize>), SparseError> {
    let (n, cols) = matrix.shape();
    if n != cols {
        return Err(SparseError::NotSquare {
            n_rows: n,
            n_cols: cols,
        });
    }
    if rhs.len() != n {
        return Err(SparseError::ShapeMismatch {
            expected: n,
            got: rhs.len(),
        });
    }
    let mut pinned = vec![false; n];
    for (row, pin) in pinned.iter_mut().enumerate() {
        let mut diagonal = false;
        let mut identity = true;
        for k in matrix.indptr()[row] as usize..matrix.indptr()[row + 1] as usize {
            let col = matrix.indices()[k] as usize;
            let value = matrix.values()[k];
            if col == row {
                diagonal = value == 1.0;
            } else if value != 0.0 {
                identity = false;
            }
        }
        *pin = diagonal && identity;
    }
    let ids: Vec<_> = pinned
        .iter()
        .enumerate()
        .filter_map(|(i, &pin)| pin.then_some(i))
        .collect();
    if ids.is_empty() {
        return Ok((matrix.clone(), rhs.to_vec(), ids));
    }
    let mut lifted = rhs.to_vec();
    let mut coo = Coo::new(n, n);
    for (row, lifted_value) in lifted.iter_mut().enumerate() {
        for k in matrix.indptr()[row] as usize..matrix.indptr()[row + 1] as usize {
            let col = matrix.indices()[k] as usize;
            let value = matrix.values()[k];
            if pinned[col] && row != col {
                *lifted_value -= value * rhs[col];
            } else {
                coo.push(
                    u32::try_from(row).expect("a CSR index fits u32"),
                    u32::try_from(col).expect("a CSR index fits u32"),
                    value,
                )?;
            }
        }
    }
    Ok((coo.to_csr()?, lifted, ids))
}

/// COO triplets `(rows, cols, values)`, the assembly stream [`apply_dirichlet_triplets`] pins.
pub type Triplets<T> = (Vec<u32>, Vec<u32>, Vec<T>);

/// Pin `rhs[i] = value + bias` for every index in every group, and turn each pinned row of the
/// COO triplets into the identity row.
///
/// Existing entries in a pinned row are ZEROED rather than removed, so the returned arrays stay
/// valid COO input — exactly the Python's choice, and the reason the appended unit diagonal does
/// not collide with anything: `Coo::to_csr` SUMS duplicates, and `0 + 1 = 1`.
///
/// The COLUMN of a pinned index is deliberately NOT eliminated. This is row-pinning, not static
/// condensation, so an unpinned row keeps its coupling to a pinned unknown.
///
/// Every group is read into ONE pinned-row map first, and the triplets are swept once: a sweep
/// per group made a Newton step that pins each node as its own group cost pins x nnz (B83). An
/// index repeated within or across groups of the SAME value is pinned once (one unit diagonal);
/// one pinned to two different values is refused. Unit diagonals are appended in group order,
/// each group's indices ascending.
///
/// `rhs` is modified in place at the pinned indices; the triplets are consumed and returned
/// extended.
///
/// # Errors
/// [`SparseError::ConflictingPin`] for an index two groups pin to different values;
/// [`SparseError::ShapeMismatch`] for an index outside `rhs`. On an error nothing is written.
pub fn apply_dirichlet_triplets<T: Scalar>(
    mut rows: Vec<u32>,
    mut cols: Vec<u32>,
    mut values: Vec<T>,
    rhs: &mut [T],
    groups: &[DirichletGroup<T>],
    bias: T,
) -> Result<Triplets<T>, SparseError> {
    let mut pinned: Vec<Option<T>> = vec![None; rhs.len()];
    let mut order: Vec<u32> = Vec::new();
    for group in groups {
        let mut ids = group.indices.clone();
        ids.sort_unstable();
        ids.dedup();
        for &i in &ids {
            let slot = pinned
                .get_mut(i as usize)
                .ok_or(SparseError::ShapeMismatch {
                    expected: rhs.len(),
                    got: i as usize + 1,
                })?;
            match *slot {
                None => {
                    *slot = Some(group.value);
                    order.push(i);
                }
                Some(held) if held == group.value => {}
                Some(_) => return Err(SparseError::ConflictingPin { index: i as usize }),
            }
        }
    }
    for &i in &order {
        if let Some(value) = pinned[i as usize] {
            rhs[i as usize] = value + bias;
        }
    }
    for (value, &r) in values.iter_mut().zip(&rows) {
        if pinned.get(r as usize).is_some_and(Option::is_some) {
            *value = T::ZERO;
        }
    }
    rows.extend_from_slice(&order);
    cols.extend_from_slice(&order);
    values.extend(std::iter::repeat_n(T::ONE, order.len()));
    Ok((rows, cols, values))
}
