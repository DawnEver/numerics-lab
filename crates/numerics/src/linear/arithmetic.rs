//! Conservative IEEE-754 binary64 sparse row arithmetic with explicit unknown-row provenance.
//!
//! Every row's rounding bound is computed from its own nonzero entries and operation count alone:
//! no row borrows scale or authority from another row, and any row that suffers overflow,
//! underflow of a nonzero product, or a subnormal intermediate is marked `known = false` rather
//! than silently certified as zero.
//!
//! - [`matrix_vector_roundoff`]: componentwise `gamma_k` bound for `offset + matrix * vector`.
//! - [`affine_residual_bound`]: propagates an already-evaluated residual bound across an affine
//!   matrix-vector addition, carrying its `law` component unchanged.
//! - [`transport_residual_bound`]: transports a residual bound through a linear operator, keeping
//!   only rows whose nonzero support is entirely known.
//! - [`sparse_product_bound`] and [`certified_sparse_product`]: computes `left * right` alongside
//!   its per-entry dot-product round-off bound and drops entries whose magnitude does not exceed
//!   their own bound.
//! - [`rounded_defect`]: evaluates `rhs - matrix * value` using exact FMA product splitting and
//!   exact superaccumulator summation (`crate::statistics::finite_sum::sum`), rounded once to
//!   binary64 so iterative refinement still sees the last ulp of a near-exact solution.

use std::collections::BTreeMap;
use std::fmt;

use crate::sparse::{Coo, Csr, SparseError};
use crate::statistics::finite_sum;

/// Componentwise residual round-off bound with explicit per-row authority (`known`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualAssemblyBound {
    /// Certified round-off bound per row (`0.0` wherever `known[i]` is `false`).
    pub values: Vec<f64>,
    /// Whether row `i`'s bound is certified free of overflow, nonzero-product underflow, and
    /// subnormal intermediates.
    pub known: Vec<bool>,
    /// Optional law/model-side bound carried alongside the arithmetic bound (zero when absent).
    pub law: Vec<f64>,
}

impl ResidualAssemblyBound {
    /// Construct a bound with zero law component.
    ///
    /// # Errors
    /// Refuses mismatched `values` and `known` lengths.
    pub fn new(values: Vec<f64>, known: Vec<bool>) -> Result<Self, ArithmeticError> {
        if values.len() != known.len() {
            return Err(ArithmeticError::BoundLengthMismatch {
                values: values.len(),
                known: known.len(),
                law: values.len(),
            });
        }
        let n = values.len();
        Ok(Self {
            values,
            known,
            law: vec![0.0; n],
        })
    }

    /// Construct a bound carrying an explicit per-row `law` term.
    ///
    /// # Errors
    /// Refuses mismatched `values`, `known`, and `law` lengths.
    pub fn with_law(
        values: Vec<f64>,
        known: Vec<bool>,
        law: Vec<f64>,
    ) -> Result<Self, ArithmeticError> {
        if values.len() != known.len() || values.len() != law.len() {
            return Err(ArithmeticError::BoundLengthMismatch {
                values: values.len(),
                known: known.len(),
                law: law.len(),
            });
        }
        Ok(Self { values, known, law })
    }
}

/// Every way sparse conservative arithmetic can refuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArithmeticError {
    /// Vector or offset shape does not match the matrix dimensions.
    ShapeMismatch {
        expected_rows: usize,
        got_rows: usize,
        expected_cols: usize,
        got_cols: usize,
    },
    /// Left and right sparse matrices cannot be multiplied (`left.cols != right.rows`).
    ProductShapeMismatch { left_cols: usize, right_rows: usize },
    /// Bound arrays do not share one row count.
    BoundLengthMismatch {
        values: usize,
        known: usize,
        law: usize,
    },
    /// Operands produced a non-finite magnitude or an operation count exceeding the binary64
    /// `gamma < 0.5` regime.
    UnrepresentableOperands,
    /// Underlying sparse matrix error.
    Sparse(SparseError),
}

impl fmt::Display for ArithmeticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                expected_rows,
                got_rows,
                expected_cols,
                got_cols,
            } => write!(
                f,
                "sparse arithmetic operands require aligned row/col shapes: expected ({expected_rows}, {expected_cols}), got ({got_rows}, {got_cols})"
            ),
            Self::ProductShapeMismatch {
                left_cols,
                right_rows,
            } => write!(
                f,
                "sparse product requires matching inner dimensions: left has {left_cols} cols, right has {right_rows} rows"
            ),
            Self::BoundLengthMismatch { values, known, law } => write!(
                f,
                "residual bound arrays must share one length: got values={values}, known={known}, law={law}"
            ),
            Self::UnrepresentableOperands => f.write_str(
                "sparse row arithmetic requires finite representable operands and operation counts",
            ),
            Self::Sparse(err) => write!(f, "sparse error: {err}"),
        }
    }
}

impl std::error::Error for ArithmeticError {}

impl From<SparseError> for ArithmeticError {
    fn from(err: SparseError) -> Self {
        Self::Sparse(err)
    }
}

/// Inflate a non-negative round-to-nearest bound computed with at most `roundings` binary64
/// operations so the returned binary64 value is strictly >= the exact mathematical bound.
///
/// By Higham's lemma, `m` round-to-nearest operations on non-negative values yield
/// `fl(B) >= (1 - m u) B`, and dividing by `fl(1 - (m + 2) u)` (where `u = eps / 2`) satisfies
/// `fl(fl(B) / fl(1 - (m + 2) u)) >= (1 - u)(1 - m u) / (1 - (m + 1) u) * B > B` whenever
/// `(m + 2) u < 0.5`.
fn inflate_upward(value: f64, roundings: usize) -> Result<f64, ArithmeticError> {
    if value == 0.0 {
        return Ok(0.0);
    }
    let m = roundings.saturating_add(2);
    #[expect(
        clippy::cast_precision_loss,
        reason = "small rounding count m is exact in f64 far beyond the margin < 0.5 guard"
    )]
    let margin = (m as f64) * (0.5 * f64::EPSILON);
    if margin >= 0.5 {
        return Err(ArithmeticError::UnrepresentableOperands);
    }
    let inflated = value / (1.0 - margin);
    if !inflated.is_finite() {
        return Err(ArithmeticError::UnrepresentableOperands);
    }
    Ok(inflated)
}

/// Internal per-row arithmetic result.
struct RowArithmetic {
    values: Vec<f64>,
    known: Vec<bool>,
    gammas: Vec<f64>,
}

fn row_arithmetic(
    matrix: &Csr<f64>,
    vector: &[f64],
    offset: &[f64],
) -> Result<RowArithmetic, ArithmeticError> {
    let (n_rows, n_cols) = matrix.shape();
    if vector.len() != n_cols || offset.len() != n_rows {
        return Err(ArithmeticError::ShapeMismatch {
            expected_rows: n_rows,
            got_rows: offset.len(),
            expected_cols: n_cols,
            got_cols: vector.len(),
        });
    }
    let half_eps = 0.5 * f64::EPSILON;
    let indptr = matrix.indptr();
    let indices = matrix.indices();
    let data = matrix.values();

    let mut values = vec![0.0; n_rows];
    let mut known = vec![true; n_rows];
    let mut gammas = vec![0.0; n_rows];

    for row in 0..n_rows {
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        let mut mag_sum = 0.0_f64;
        let mut count = 0_usize;

        for idx in start..end {
            let entry = data[idx];
            let col = indices[idx] as usize;
            let x = vector[col];
            let prod = entry * x;
            let underflowed_nonzero = entry != 0.0 && x != 0.0 && prod == 0.0;
            let subnormal_nonzero = prod != 0.0 && prod.abs() < f64::MIN_POSITIVE;
            if !prod.is_finite() || underflowed_nonzero || subnormal_nonzero {
                known[row] = false;
            }
            mag_sum += entry.abs() * x.abs();
            count += 1;
        }

        let magnitude = offset[row].abs() + mag_sum;
        let ops = count.saturating_mul(2).saturating_sub(1) + 1;
        #[expect(
            clippy::cast_precision_loss,
            reason = "row operation count is exact in f64 below the raw_gamma < 0.5 guard"
        )]
        let raw_gamma = (ops as f64) * half_eps;
        if raw_gamma >= 0.5 {
            return Err(ArithmeticError::UnrepresentableOperands);
        }
        if !magnitude.is_finite() {
            known[row] = false;
            values[row] = 0.0;
            gammas[row] = 0.0;
            continue;
        }
        let gamma = raw_gamma / (1.0 - raw_gamma);
        let raw_bound = gamma * magnitude / (1.0 - gamma);
        let roundings = count.saturating_mul(2).saturating_add(8);
        if let Ok(bound_val) = inflate_upward(raw_bound, roundings) {
            if magnitude != 0.0 && raw_bound < f64::MIN_POSITIVE {
                known[row] = false;
            }
            values[row] = bound_val;
            gammas[row] = gamma;
        } else {
            known[row] = false;
            values[row] = 0.0;
            gammas[row] = 0.0;
        }
    }

    Ok(RowArithmetic {
        values,
        known,
        gammas,
    })
}

/// Componentwise `gamma` round-off bound for the actual multiply, row sum, and offset addition
/// `offset + matrix * vector`.
///
/// # Errors
/// Refuses misaligned shapes or non-finite / overflowed operands.
pub fn matrix_vector_roundoff(
    matrix: &Csr<f64>,
    vector: &[f64],
    offset: &[f64],
) -> Result<ResidualAssemblyBound, ArithmeticError> {
    let RowArithmetic {
        mut values,
        known,
        gammas: _,
    } = row_arithmetic(matrix, vector, offset)?;
    for (v, &k) in values.iter_mut().zip(&known) {
        if !k {
            *v = 0.0;
        }
    }
    ResidualAssemblyBound::new(values, known)
}

/// Add the actual matrix-vector round-off of `matrix * vector` to an already-evaluated `residual`
/// carrying `bound`; its `law` component rides along unchanged.
///
/// # Errors
/// Refuses misaligned shapes, mismatched bound lengths, or non-finite / overflowed operands.
pub fn affine_residual_bound(
    matrix: &Csr<f64>,
    vector: &[f64],
    residual: &[f64],
    bound: &ResidualAssemblyBound,
) -> Result<ResidualAssemblyBound, ArithmeticError> {
    let (n_rows, _) = matrix.shape();
    if bound.values.len() != n_rows || bound.known.len() != n_rows || bound.law.len() != n_rows {
        return Err(ArithmeticError::BoundLengthMismatch {
            values: bound.values.len(),
            known: bound.known.len(),
            law: bound.law.len(),
        });
    }
    let RowArithmetic {
        mut values,
        mut known,
        gammas,
    } = row_arithmetic(matrix, vector, residual)?;
    for i in 0..n_rows {
        known[i] &= bound.known[i];
        if !known[i] {
            values[i] = 0.0;
            continue;
        }
        let combined = values[i] + bound.values[i] / (1.0 - gammas[i]);
        if let Ok(v) = inflate_upward(combined, 4) {
            values[i] = v;
        } else {
            known[i] = false;
            values[i] = 0.0;
        }
    }
    ResidualAssemblyBound::with_law(values, known, bound.law.clone())
}

/// Transport a residual bound through `matrix`, certifying only rows whose entire nonzero input
/// support is `bound.known`.
///
/// # Errors
/// Refuses misaligned shapes, mismatched bound lengths, or non-finite / overflowed operands.
pub fn transport_residual_bound(
    matrix: &Csr<f64>,
    residual: &[f64],
    bound: &ResidualAssemblyBound,
) -> Result<ResidualAssemblyBound, ArithmeticError> {
    let (n_rows, n_cols) = matrix.shape();
    if bound.values.len() != n_cols || bound.known.len() != n_cols || bound.law.len() != n_cols {
        return Err(ArithmeticError::BoundLengthMismatch {
            values: bound.values.len(),
            known: bound.known.len(),
            law: bound.law.len(),
        });
    }
    let zeros = vec![0.0; n_rows];
    let RowArithmetic {
        mut values,
        mut known,
        gammas,
    } = row_arithmetic(matrix, residual, &zeros)?;
    let indptr = matrix.indptr();
    let indices = matrix.indices();
    let data = matrix.values();
    let mut transported_law = vec![0.0; n_rows];

    for row in 0..n_rows {
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        let mut propagated = 0.0_f64;
        let mut law_sum = 0.0_f64;

        for idx in start..end {
            let entry = data[idx];
            if entry == 0.0 {
                continue;
            }
            let col = indices[idx] as usize;
            if !bound.known[col] {
                known[row] = false;
            }
            let abs_entry = entry.abs();
            let bval = bound.values[col];
            let prod = abs_entry * bval;
            if bval != 0.0 && prod == 0.0 {
                known[row] = false;
            }
            propagated += prod;
            law_sum += abs_entry * bound.law[col];
        }

        if propagated != 0.0 && propagated < f64::MIN_POSITIVE {
            known[row] = false;
        }
        if !known[row] || !propagated.is_finite() {
            known[row] = false;
            values[row] = 0.0;
        } else {
            let raw_total = (values[row] + propagated) / (1.0 - gammas[row]);
            let row_ops = (end - start).saturating_mul(2).saturating_add(4);
            if let Ok(v) = inflate_upward(raw_total, row_ops) {
                values[row] = v;
            } else {
                known[row] = false;
                values[row] = 0.0;
            }
        }
        transported_law[row] = law_sum;
    }

    ResidualAssemblyBound::with_law(values, known, transported_law)
}

/// Compute `(left * right, gamma_k * (|left| * |right|))`: the sparse matrix product alongside
/// each output entry's own dot-product summation round-off bound.
///
/// Only entries with overlapping nonzero support are materialized; no dense intermediate is formed.
///
/// # Errors
/// Refuses incompatible inner dimensions (`left.cols != right.rows`) or overflowed dot lengths.
pub fn sparse_product_bound(
    left: &Csr<f64>,
    right: &Csr<f64>,
) -> Result<(Csr<f64>, Csr<f64>), ArithmeticError> {
    let (m, k_left) = left.shape();
    let (k_right, n) = right.shape();
    if k_left != k_right {
        return Err(ArithmeticError::ProductShapeMismatch {
            left_cols: k_left,
            right_rows: k_right,
        });
    }

    let l_ptr = left.indptr();
    let l_idx = left.indices();
    let l_val = left.values();
    let r_ptr = right.indptr();
    let r_idx = right.indices();
    let r_val = right.values();

    let mut prod_coo = Coo::<f64>::with_capacity(m, n, left.nnz().max(right.nnz()));
    let mut bound_coo = Coo::<f64>::with_capacity(m, n, left.nnz().max(right.nnz()));

    // Accumulate each row into a BTreeMap<col, (value, abs_sum, count)>.
    let mut row_acc: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
    for row in 0..m {
        row_acc.clear();
        let ls = l_ptr[row] as usize;
        let le = l_ptr[row + 1] as usize;
        for li in ls..le {
            let a = l_val[li];
            if a == 0.0 {
                continue;
            }
            let mid = l_idx[li] as usize;
            let rs = r_ptr[mid] as usize;
            let re = r_ptr[mid + 1] as usize;
            for ri in rs..re {
                let b = r_val[ri];
                if b == 0.0 {
                    continue;
                }
                let col = r_idx[ri] as usize;
                let entry = row_acc.entry(col).or_insert((0.0, 0.0, 0));
                entry.0 += a * b;
                entry.1 += a.abs() * b.abs();
                entry.2 += 1;
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let row_u32 = row as u32;
        for (&col, &(val, abs_sum, count)) in &row_acc {
            #[expect(
                clippy::cast_precision_loss,
                reason = "dot length is exact in f64 below the k_eps < 1.0 guard"
            )]
            let k_eps = (count as f64) * f64::EPSILON;
            if k_eps >= 1.0 {
                return Err(ArithmeticError::UnrepresentableOperands);
            }
            let gamma = k_eps / (1.0 - k_eps);
            let bnd = inflate_upward(gamma * abs_sum, count.saturating_mul(2).saturating_add(6))?;
            #[allow(clippy::cast_possible_truncation)]
            let col_u32 = col as u32;
            if val != 0.0 {
                prod_coo.push_unchecked(row_u32, col_u32, val);
            }
            if bnd != 0.0 {
                bound_coo.push_unchecked(row_u32, col_u32, bnd);
            }
        }
    }

    Ok((prod_coo.to_csr()?, bound_coo.to_csr()?))
}

/// Compute `left * right` dropping every entry whose magnitude does not exceed its own dot-product
/// round-off bound `gamma_k * (|left| * |right|)`.
///
/// An entry at or below its summation bound has neither sign nor magnitude authority (for example,
/// an exact algebraic cancellation leaving round-off dust). Dropping it prevents downstream sparse
/// factorizations from pivoting on structural noise.
///
/// # Errors
/// Refuses incompatible inner dimensions or overflowed dot lengths.
pub fn certified_sparse_product(
    left: &Csr<f64>,
    right: &Csr<f64>,
) -> Result<Csr<f64>, ArithmeticError> {
    let (product, bound) = sparse_product_bound(left, right)?;
    let (m, n) = product.shape();
    let p_ptr = product.indptr();
    let p_idx = product.indices();
    let p_val = product.values();
    let b_ptr = bound.indptr();
    let b_idx = bound.indices();
    let b_val = bound.values();

    let mut certified = Coo::<f64>::with_capacity(m, n, product.nnz());
    for row in 0..m {
        let ps = p_ptr[row] as usize;
        let pe = p_ptr[row + 1] as usize;
        let bs = b_ptr[row] as usize;
        let be = b_ptr[row + 1] as usize;
        let b_cols = &b_idx[bs..be];
        let b_vals = &b_val[bs..be];
        #[allow(clippy::cast_possible_truncation)]
        let row_u32 = row as u32;

        for pi in ps..pe {
            let val = p_val[pi];
            if val == 0.0 {
                continue;
            }
            let col = p_idx[pi];
            let limit = b_cols.binary_search(&col).map_or(0.0, |pos| b_vals[pos]);
            if val.abs() > limit {
                certified.push_unchecked(row_u32, col, val);
            }
        }
    }

    Ok(certified.to_csr()?)
}

/// Evaluate `rhs - matrix * value` where each row is the correctly rounded exact defect.
///
/// Standard working-precision residuals lose the last ulp of a near-exact solution (for example
/// `3 - ((1 - 2^-53) + 2) == 0.0` in binary64, whereas the exact defect is `2^-53`). Each product
/// is split exactly via `f64::mul_add` (`p = a * x`, `e = fma(a, x, -p)`) and summed once through
/// [`finite_sum::sum`] so iterative refinement observes the exact last-ulp residual. Any row with
/// a non-finite operand, an overflowed product, or an underflowed/subnormal nonzero product (where
/// the FMA error term is no longer exact) returns `f64::NAN`.
///
/// # Errors
/// Refuses misaligned `value` or `rhs` lengths.
pub fn rounded_defect(
    matrix: &Csr<f64>,
    value: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, ArithmeticError> {
    let (n_rows, n_cols) = matrix.shape();
    if value.len() != n_cols || rhs.len() != n_rows {
        return Err(ArithmeticError::ShapeMismatch {
            expected_rows: n_rows,
            got_rows: rhs.len(),
            expected_cols: n_cols,
            got_cols: value.len(),
        });
    }

    let indptr = matrix.indptr();
    let indices = matrix.indices();
    let data = matrix.values();
    let mut defect = Vec::with_capacity(n_rows);
    let mut terms = Vec::new();

    for row in 0..n_rows {
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        terms.clear();
        terms.reserve(1 + 2 * (end - start));
        terms.push(rhs[row]);
        let mut all_finite = rhs[row].is_finite();

        for idx in start..end {
            let a = data[idx];
            let x = value[indices[idx] as usize];
            let product = a * x;
            let error = a.mul_add(x, -product);
            let underflowed_nonzero = a != 0.0 && x != 0.0 && product == 0.0;
            let subnormal_nonzero = product != 0.0 && product.abs() < f64::MIN_POSITIVE;
            if !product.is_finite()
                || !error.is_finite()
                || underflowed_nonzero
                || subnormal_nonzero
            {
                all_finite = false;
                break;
            }
            terms.push(-product);
            terms.push(-error);
        }

        if all_finite {
            defect.push(finite_sum::sum(&terms).unwrap_or(f64::NAN));
        } else {
            defect.push(f64::NAN);
        }
    }

    Ok(defect)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr_from_dense(rows: usize, cols: usize, entries: &[(usize, usize, f64)]) -> Csr<f64> {
        let mut coo = Coo::with_capacity(rows, cols, entries.len());
        for &(r, c, v) in entries {
            #[allow(clippy::cast_possible_truncation)]
            coo.push_unchecked(r as u32, c as u32, v);
        }
        coo.to_csr().unwrap()
    }

    #[test]
    fn transport_preserves_partial_known_authority_and_counts_own_arithmetic() {
        let matrix = csr_from_dense(2, 2, &[(0, 1, 2.0), (1, 0, 1.0), (1, 1, 1.0)]);
        let source = ResidualAssemblyBound::new(vec![0.0, 1e-17], vec![false, true]).unwrap();
        let result = transport_residual_bound(&matrix, &[1.0, -1.0], &source).unwrap();
        assert_eq!(result.known, vec![true, false]);
        assert!(result.values[0] > 2e-17);
        assert_eq!(result.values[1], 0.0);
    }

    #[test]
    fn non_cancelling_tiny_row_borrows_no_floor_from_large_row() {
        let matrix = csr_from_dense(2, 2, &[(0, 0, 1e9), (1, 1, 1e-30)]);
        let result = matrix_vector_roundoff(&matrix, &[1.0, 1.0], &[0.0, 0.0]).unwrap();
        assert_eq!(result.known, vec![true, true]);
        assert!(result.values[1] < 1e-44);
    }

    #[test]
    fn underflowed_nonzero_product_is_not_certified_zero() {
        let matrix = csr_from_dense(1, 1, &[(0, 0, 1e-308)]);
        let result = matrix_vector_roundoff(&matrix, &[1e-308], &[0.0]).unwrap();
        assert_eq!(result.known, vec![false]);
        assert_eq!(result.values, vec![0.0]);
    }

    #[test]
    fn rounded_defect_sees_last_ulp_hidden_from_working_precision() {
        let matrix = csr_from_dense(2, 2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1e18)]);
        let x0 = f64::from_bits(1.0_f64.to_bits() - 1); // 1 - 2^-53
        let value = [x0, 2.0];
        let rhs = [3.0, 1e18];
        // Working precision sees 3.0 - (x0 + 2.0) == 0.0 on row 0.
        assert_eq!(rhs[0] - (value[0] + value[1]), 0.0);
        let defect = rounded_defect(&matrix, &value, &rhs).unwrap();
        assert_eq!(defect[0], 2.0_f64.powi(-53));
        assert_eq!(defect[1], 1e18 * 2.0_f64.powi(-53));
    }

    #[test]
    fn rounded_defect_carries_each_products_own_rounding() {
        let product = 0.1_f64 * 3.0_f64;
        let matrix = csr_from_dense(1, 1, &[(0, 0, 0.1)]);
        let defect = rounded_defect(&matrix, &[3.0], &[product]).unwrap();
        assert_ne!(defect[0], 0.0);
        // Exact error of 0.1 * 3.0 is -fma(0.1, 3.0, -product).
        assert_eq!(defect[0], -0.1_f64.mul_add(3.0, -product));
    }

    #[test]
    fn certified_sparse_product_drops_exact_cancellation_noise_and_keeps_real_entries() {
        // Row 0 of left * col 0 of right cancels 1.0 + 1e-16 - 1.0 - 1e-16, leaving only roundoff
        // below gamma_k * (|left| * |right|); col 1 is a genuine nonzero 2.5.
        let left = csr_from_dense(1, 3, &[(0, 0, 1.0), (0, 1, 1.0 / 3.0), (0, 2, -1.0)]);
        let right = csr_from_dense(
            3,
            2,
            &[
                (0, 0, 1.0),
                (1, 0, 3.0e-16),
                (2, 0, 1.0 + 1.0e-16),
                (0, 1, 2.5),
            ],
        );
        let certified = certified_sparse_product(&left, &right).unwrap();
        assert_eq!(certified.nnz(), 1);
        assert_eq!(certified.indices(), &[1]);
        assert!((certified.values()[0] - 2.5).abs() < 1e-15);
    }

    #[test]
    fn affine_residual_bound_combines_existing_and_new_roundoff_preserving_law() {
        let matrix = csr_from_dense(2, 2, &[(0, 0, 4.0), (1, 1, 2.0)]);
        let prior =
            ResidualAssemblyBound::with_law(vec![1e-15, 2e-15], vec![true, false], vec![0.1, 0.2])
                .unwrap();
        let combined = affine_residual_bound(&matrix, &[1.0, 1.0], &[1.0, 1.0], &prior).unwrap();
        assert_eq!(combined.known, vec![true, false]);
        assert!(combined.values[0] > 1e-15);
        assert_eq!(combined.values[1], 0.0);
        assert_eq!(combined.law, vec![0.1, 0.2]);
    }

    #[test]
    fn matrix_vector_roundoff_never_underestimates_actual_binary64_error_against_exact_defect() {
        // Deterministic LCG over 500 rows (varying nnz including n = 1, cancelling terms, mixed scales):
        // compare working-precision residual `rhs[i] - sum_j a_ij * x_j` against exact `rounded_defect`
        // and prove the certified bound is strictly >= the observed binary64 rounding error everywhere.
        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_f64 = || -> f64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[expect(
                clippy::cast_precision_loss,
                reason = "53-bit mantissa LCG numerator is exact in f64"
            )]
            let u = (state >> 11) as f64 / (1_u64 << 53) as f64;
            2.0 * u - 1.0
        };
        let n_rows = 500;
        let n_cols = 12;
        let mut coo = Coo::<f64>::with_capacity(n_rows, n_cols, n_rows * 6);
        let mut x = vec![0.0; n_cols];
        for xi in &mut x {
            *xi = next_f64() * 10.0;
        }
        let mut rhs = vec![0.0; n_rows];
        for (row, rhs_entry) in rhs.iter_mut().enumerate() {
            let nnz = (row % 6) + 1;
            let mut approx_sum = 0.0_f64;
            for k in 0..nnz {
                let col = (row + k) % n_cols;
                let a = next_f64() * if k == 0 { 1e6 } else { 1.0 };
                #[allow(clippy::cast_possible_truncation)]
                coo.push_unchecked(row as u32, col as u32, a);
                approx_sum += a * x[col];
            }
            // Plant near-cancellation on half the rows so residual rounding is maximized.
            *rhs_entry = if row % 2 == 0 {
                approx_sum
            } else {
                approx_sum + next_f64()
            };
        }
        let matrix = coo.to_csr().unwrap();
        let bound = matrix_vector_roundoff(&matrix, &x, &rhs).unwrap();
        let exact = rounded_defect(&matrix, &x, &rhs).unwrap();
        let indptr = matrix.indptr();
        let indices = matrix.indices();
        let data = matrix.values();
        for row in 0..n_rows {
            assert!(bound.known[row], "row {row} should be known");
            let mut dot = 0.0_f64;
            for idx in indptr[row] as usize..indptr[row + 1] as usize {
                dot += data[idx] * x[indices[idx] as usize];
            }
            let working_defect = rhs[row] - dot;
            let rounding_error = (working_defect - exact[row]).abs();
            assert!(
                rounding_error <= bound.values[row],
                "row {row}: observed rounding error {rounding_error:e} exceeded certified bound {:e}",
                bound.values[row]
            );
        }
    }

    #[test]
    fn overflowing_row_is_marked_unknown_without_costing_good_rows_their_bound() {
        let matrix = csr_from_dense(2, 2, &[(0, 0, 1e308), (1, 1, 2.0)]);
        let result = matrix_vector_roundoff(&matrix, &[1e308, 3.0], &[0.0, 1.0]).unwrap();
        assert_eq!(result.known, vec![false, true]);
        assert_eq!(result.values[0], 0.0);
        assert!(result.values[1] > 0.0);
    }

    #[test]
    fn rounded_defect_returns_nan_on_underflowed_or_subnormal_product_while_keeping_good_rows() {
        let matrix = csr_from_dense(3, 3, &[(0, 0, 1e-308), (1, 1, 1e-200), (2, 2, 0.1)]);
        let defect =
            rounded_defect(&matrix, &[1e-308, 1e-115, 3.0], &[0.0, 0.0, 0.1 * 3.0]).unwrap();
        assert!(defect[0].is_nan(), "underflowed product must yield NaN");
        assert!(defect[1].is_nan(), "subnormal product must yield NaN");
        assert_eq!(defect[2], -0.1_f64.mul_add(3.0, -(0.1 * 3.0)));
    }
}
