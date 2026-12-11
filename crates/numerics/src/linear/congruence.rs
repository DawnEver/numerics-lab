//! Fixed-pattern sparse Galerkin congruence `K_red = F^* K F` and general CSR sparse product.
//!
//! In nonlinear or time-marching finite-element loops with boundary, periodic, master-slave, or
//! mortar folds `F`, the sparsity pattern of `K` (`n x n`) and the fold operator `F` (`n x m`) stay
//! fixed across iterations while only `K.values()` changes. [`FixedPatternCongruence::analyze`]
//! builds the symbolic gather-accumulate table once, so every subsequent [`FixedPatternCongruence::eval_into`]
//! updates `K_red.values_mut()` in place with zero heap allocation and zero sorting.
//!
//! Generic over [`Scalar`] (`f64` or [`c64`](crate::sparse::c64)) with selectable plain transpose
//! `F^T` (preserving complex symmetry `K = K^T`) or Hermitian adjoint `F^H`.

use std::collections::BTreeMap;
use std::fmt;

use crate::sparse::{Coo, Csr, Scalar, SparseError};

/// How the left factor `R = F^*` is formed from the prolongation/fold operator `F`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjointKind {
    /// Plain transpose `F^T` (preserves complex symmetry `A = A^T`).
    Transpose,
    /// Conjugate transpose `F^H` (for Hermitian or general complex operators).
    Hermitian,
}

/// Every way symbolic analysis or numeric evaluation of a fixed-pattern congruence can refuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CongruenceError {
    /// Underlying sparse matrix shape or index error.
    Sparse(SparseError),
    /// Matrix `K` order and fold `F` row count disagree.
    DimensionMismatch {
        matrix_rows: usize,
        fold_rows: usize,
    },
    /// The matrix offered to [`FixedPatternCongruence::eval_into`] or [`FixedPatternCongruence::eval_csr`]
    /// does not share the sparsity pattern analyzed in [`FixedPatternCongruence::analyze`].
    PatternChanged,
    /// Target reduced CSR matrix does not match the analyzed reduced pattern.
    TargetPatternMismatch,
}

impl fmt::Display for CongruenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sparse(err) => write!(f, "sparse error: {err}"),
            Self::DimensionMismatch {
                matrix_rows,
                fold_rows,
            } => write!(
                f,
                "fold row count {fold_rows} does not match square matrix order {matrix_rows}"
            ),
            Self::PatternChanged => f.write_str(
                "input matrix sparsity pattern differs from the analyzed pattern; re-run FixedPatternCongruence::analyze",
            ),
            Self::TargetPatternMismatch => f.write_str(
                "target reduced matrix sparsity pattern differs from the analyzed congruence template",
            ),
        }
    }
}

impl std::error::Error for CongruenceError {}

impl From<SparseError> for CongruenceError {
    fn from(err: SparseError) -> Self {
        Self::Sparse(err)
    }
}

/// Conjugate a scalar when `AdjointKind::Hermitian` is selected.
pub(crate) fn conjugate_scalar<T: Scalar>(value: T, adjoint: AdjointKind) -> T {
    match adjoint {
        AdjointKind::Transpose => value,
        AdjointKind::Hermitian => {
            if T::TRANSPOSE_IS_ADJOINT {
                value
            } else {
                faer::traits::ComplexField::conj_impl(&value)
            }
        }
    }
}

/// Sparse matrix transpose (`F^T`) or conjugate-transpose (`F^H`).
#[must_use]
pub fn csr_adjoint<T: Scalar>(matrix: &Csr<T>, adjoint: AdjointKind) -> Csr<T> {
    let mut transposed = matrix.transpose();
    if adjoint == AdjointKind::Hermitian && !T::TRANSPOSE_IS_ADJOINT {
        for v in transposed.values_mut() {
            *v = conjugate_scalar(*v, adjoint);
        }
    }
    transposed
}

/// Sparse matrix-matrix product `C = A * B` in canonical sorted CSR format.
///
/// # Errors
/// Refuses mismatched inner dimensions (`A.n_cols != B.n_rows`).
pub fn csr_spmm<T: Scalar>(a: &Csr<T>, b: &Csr<T>) -> Result<Csr<T>, SparseError> {
    let (m, k_a) = a.shape();
    let (k_b, n) = b.shape();
    if k_a != k_b {
        return Err(SparseError::ShapeMismatch {
            expected: k_a,
            got: k_b,
        });
    }
    let (a_ptr, a_idx, a_val) = (a.indptr(), a.indices(), a.values());
    let (b_ptr, b_idx, b_val) = (b.indptr(), b.indices(), b.values());
    let mut coo = Coo::with_capacity(m, n, a.nnz().max(b.nnz()));
    let mut accum: BTreeMap<u32, T> = BTreeMap::new();
    for row in 0..m {
        accum.clear();
        let (alo, ahi) = (a_ptr[row] as usize, a_ptr[row + 1] as usize);
        for p in alo..ahi {
            let mid = a_idx[p] as usize;
            let av = a_val[p];
            let (blo, bhi) = (b_ptr[mid] as usize, b_ptr[mid + 1] as usize);
            for q in blo..bhi {
                let col = b_idx[q];
                let prod = av * b_val[q];
                accum.entry(col).and_modify(|e| *e += prod).or_insert(prod);
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let r_u32 = row as u32;
        for (&col, &val) in &accum {
            if val != T::ZERO {
                coo.push_unchecked(r_u32, col, val);
            }
        }
    }
    coo.to_csr()
}

/// Precomputed symbolic plan for repeated evaluation of `K_red = F^* K F` on a fixed CSR pattern.
#[derive(Debug, Clone)]
pub struct FixedPatternCongruence<T: Scalar = f64> {
    k_shape: (usize, usize),
    k_indptr: Vec<u32>,
    k_indices: Vec<u32>,
    fold: Csr<T>,
    restrict: Csr<T>,
    template: Csr<T>,
    /// For reduced CSR slot `out_slot`, contributing terms lie in `term_ptr[out_slot]..term_ptr[out_slot + 1]`.
    term_ptr: Vec<usize>,
    /// `(k_slot, weight)` where `weight = R[i, a] * F[b, j]` summed over duplicate `(a, b)` paths.
    terms: Vec<(u32, T)>,
}

impl<T: Scalar> FixedPatternCongruence<T> {
    /// Analyze the fixed CSR pattern of `k_pattern` (`n x n`) and fold operator `fold` (`n x m`) once.
    ///
    /// Every structural non-zero of `k_pattern` (even if currently zero in `k_pattern.values()`) is
    /// included in the symbolic plan so subsequent numeric updates on the same pattern never drop entries.
    ///
    /// # Errors
    /// Refuses non-square `k_pattern` or `fold.shape().0 != k_pattern.shape().0`.
    pub fn analyze(
        k_pattern: &Csr<T>,
        fold: &Csr<T>,
        adjoint: AdjointKind,
    ) -> Result<Self, CongruenceError> {
        let (n_rows, n_cols) = k_pattern.shape();
        if n_rows != n_cols {
            return Err(CongruenceError::Sparse(SparseError::NotSquare {
                n_rows,
                n_cols,
            }));
        }
        let (f_rows, m_cols) = fold.shape();
        if f_rows != n_rows {
            return Err(CongruenceError::DimensionMismatch {
                matrix_rows: n_rows,
                fold_rows: f_rows,
            });
        }

        let restrict = csr_adjoint(fold, adjoint);
        let (r_ptr, r_idx, r_val) = (restrict.indptr(), restrict.indices(), restrict.values());
        let (k_ptr, k_idx) = (k_pattern.indptr(), k_pattern.indices());
        let (f_ptr, f_idx, f_val) = (fold.indptr(), fold.indices(), fold.values());

        let mut coo = Coo::<T>::with_capacity(m_cols, m_cols, k_pattern.nnz());
        let mut term_ptr: Vec<usize> = Vec::new();
        let mut terms: Vec<(u32, T)> = Vec::new();

        // Walk reduced rows `i in 0..m_cols`; for each column `j`, collect `(k_slot -> combined_weight)`.
        let mut row_map: BTreeMap<u32, BTreeMap<u32, T>> = BTreeMap::new();
        for i in 0..m_cols {
            row_map.clear();
            let (rlo, rhi) = (r_ptr[i] as usize, r_ptr[i + 1] as usize);
            for rp in rlo..rhi {
                let a = r_idx[rp] as usize;
                let r_ia = r_val[rp];
                if r_ia == T::ZERO {
                    continue;
                }
                let (klo, khi) = (k_ptr[a] as usize, k_ptr[a + 1] as usize);
                for (k_off, &b_u32) in k_idx[klo..khi].iter().enumerate() {
                    let b = b_u32 as usize;
                    #[allow(clippy::cast_possible_truncation)]
                    let k_slot = (klo + k_off) as u32;
                    let (flo, fhi) = (f_ptr[b] as usize, f_ptr[b + 1] as usize);
                    for fp in flo..fhi {
                        let f_bj = f_val[fp];
                        if f_bj == T::ZERO {
                            continue;
                        }
                        let j = f_idx[fp];
                        let weight = r_ia * f_bj;
                        let col_terms = row_map.entry(j).or_default();
                        col_terms
                            .entry(k_slot)
                            .and_modify(|w| *w += weight)
                            .or_insert(weight);
                    }
                }
            }

            #[allow(clippy::cast_possible_truncation)]
            let row_u32 = i as u32;
            for (&j, slot_weights) in &row_map {
                let non_zero_count = slot_weights.values().filter(|&&w| w != T::ZERO).count();
                if non_zero_count == 0 {
                    continue;
                }
                coo.push_unchecked(row_u32, j, T::ZERO);
                term_ptr.push(terms.len());
                for (&k_slot, &weight) in slot_weights {
                    if weight != T::ZERO {
                        terms.push((k_slot, weight));
                    }
                }
            }
        }
        term_ptr.push(terms.len());
        let template = coo.to_csr()?;

        Ok(Self {
            k_shape: (n_rows, n_cols),
            k_indptr: k_ptr.to_vec(),
            k_indices: k_idx.to_vec(),
            fold: fold.clone(),
            restrict,
            template,
            term_ptr,
            terms,
        })
    }

    /// Reduced matrix dimension `(m, m)`.
    #[must_use]
    pub fn reduced_dim(&self) -> usize {
        self.template.shape().0
    }

    /// Number of stored structural entries in the reduced matrix `F^* K F`.
    #[must_use]
    pub fn reduced_nnz(&self) -> usize {
        self.template.nnz()
    }

    /// Zero-filled CSR template carrying the exact sorted reduced sparsity pattern.
    ///
    /// Clone once before an iteration loop and update in place via [`Self::eval_into`].
    #[must_use]
    pub fn template(&self) -> &Csr<T> {
        &self.template
    }

    /// Evaluate `K_red = F^* K F` in place into `target` with zero heap allocation.
    ///
    /// # Errors
    /// Refuses a changed `k` pattern or a mismatched `target` pattern.
    pub fn eval_into(&self, k: &Csr<T>, target: &mut Csr<T>) -> Result<(), CongruenceError> {
        if k.shape() != self.k_shape
            || k.indptr() != self.k_indptr.as_slice()
            || k.indices() != self.k_indices.as_slice()
        {
            return Err(CongruenceError::PatternChanged);
        }
        if target.shape() != self.template.shape()
            || target.indptr() != self.template.indptr()
            || target.indices() != self.template.indices()
        {
            return Err(CongruenceError::TargetPatternMismatch);
        }
        self.eval_values_unchecked(k.values(), target.values_mut());
        Ok(())
    }

    /// Evaluate `K_red = F^* K F` and return a newly populated reduced CSR matrix.
    ///
    /// # Errors
    /// Refuses a changed `k` pattern.
    pub fn eval_csr(&self, k: &Csr<T>) -> Result<Csr<T>, CongruenceError> {
        let mut out = self.template.clone();
        self.eval_into(k, &mut out)?;
        Ok(out)
    }

    /// Low-level zero-allocation evaluation directly on value slices of verified fixed patterns.
    ///
    /// # Errors
    /// Refuses mismatched slice lengths.
    pub fn eval_values(&self, k_values: &[T], out_values: &mut [T]) -> Result<(), SparseError> {
        if k_values.len() != self.k_indices.len() {
            return Err(SparseError::ShapeMismatch {
                expected: self.k_indices.len(),
                got: k_values.len(),
            });
        }
        if out_values.len() != self.template.nnz() {
            return Err(SparseError::ShapeMismatch {
                expected: self.template.nnz(),
                got: out_values.len(),
            });
        }
        self.eval_values_unchecked(k_values, out_values);
        Ok(())
    }

    fn eval_values_unchecked(&self, k_values: &[T], out_values: &mut [T]) {
        for (out_slot, dest) in out_values.iter_mut().enumerate() {
            let (lo, hi) = (self.term_ptr[out_slot], self.term_ptr[out_slot + 1]);
            let mut acc = T::ZERO;
            for &(k_slot, weight) in &self.terms[lo..hi] {
                acc += weight * k_values[k_slot as usize];
            }
            *dest = acc;
        }
    }

    /// Fold a full-space vector into the reduced space: `rhs_red = F^* rhs`.
    ///
    /// # Errors
    /// Refuses mismatched vector length.
    pub fn fold_vector(&self, rhs: &[T]) -> Result<Vec<T>, SparseError> {
        self.restrict.matvec(rhs)
    }

    /// Prolong a reduced-space solution back into the full space: `x = F x_red`.
    ///
    /// # Errors
    /// Refuses mismatched vector length.
    pub fn prolong_vector(&self, reduced: &[T]) -> Result<Vec<T>, SparseError> {
        self.fold.matvec(reduced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::c64;

    fn csr_to_dense<T: Scalar>(a: &Csr<T>) -> Vec<Vec<T>> {
        let (m, n) = a.shape();
        let mut dense = vec![vec![T::ZERO; n]; m];
        for row in 0..m {
            let (lo, hi) = (a.indptr()[row] as usize, a.indptr()[row + 1] as usize);
            for p in lo..hi {
                dense[row][a.indices()[p] as usize] = a.values()[p];
            }
        }
        dense
    }

    #[test]
    fn fixed_pattern_congruence_matches_dense_triple_product_across_numeric_updates() {
        // 4x4 full matrix K folded onto 2 reduced DOFs by a signed weighted matrix F:
        // F = [[1, 0], [0, 1], [-1, 0.5], [0.25, -1]] (anti-periodic + weighted mortar combination).
        let mut k = Coo::from_triplets(
            4,
            4,
            vec![0, 0, 1, 1, 2, 2, 2, 3, 3],
            vec![0, 1, 0, 1, 1, 2, 3, 2, 3],
            vec![4.0, -1.0, -1.0, 5.0, -0.5, 6.0, -2.0, -2.0, 3.0],
        )
        .expect("coo")
        .to_csr()
        .expect("csr");

        let f = Coo::from_triplets(
            4,
            2,
            vec![0, 1, 2, 2, 3, 3],
            vec![0, 1, 0, 1, 0, 1],
            vec![1.0, 1.0, -1.0, 0.5, 0.25, -1.0],
        )
        .expect("f coo")
        .to_csr()
        .expect("f csr");

        let plan = FixedPatternCongruence::analyze(&k, &f, AdjointKind::Transpose).expect("plan");
        let mut reduced = plan.template().clone();
        plan.eval_into(&k, &mut reduced).expect("eval 1");

        let expected1 = csr_spmm(&f.transpose(), &csr_spmm(&k, &f).expect("kf")).expect("ftkf");
        let d_got1 = csr_to_dense(&reduced);
        let d_exp1 = csr_to_dense(&expected1);
        for i in 0..2 {
            for j in 0..2 {
                assert!((d_got1[i][j] - d_exp1[i][j]).abs() < 1e-13);
            }
        }

        // Update K.values() in place (same sparsity pattern) and re-evaluate with zero allocation.
        for (idx, val) in k.values_mut().iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            {
                *val = *val * 1.7 + (idx as f64) * 0.3;
            }
        }
        plan.eval_into(&k, &mut reduced).expect("eval 2");
        let expected2 = csr_spmm(&f.transpose(), &csr_spmm(&k, &f).expect("kf2")).expect("ftkf2");
        let d_got2 = csr_to_dense(&reduced);
        let d_exp2 = csr_to_dense(&expected2);
        for i in 0..2 {
            for j in 0..2 {
                assert!((d_got2[i][j] - d_exp2[i][j]).abs() < 1e-13);
            }
        }

        // Vector fold and prolong satisfy <F x_red, rhs> == <x_red, F^T rhs>.
        let x_red = [2.5, -1.25];
        let rhs = [1.0, -2.0, 3.0, 0.5];
        let fx = plan.prolong_vector(&x_red).expect("prolong");
        let ftr = plan.fold_vector(&rhs).expect("fold");
        let lhs_ip: f64 = fx.iter().zip(&rhs).map(|(a, b)| a * b).sum();
        let rhs_ip: f64 = x_red.iter().zip(&ftr).map(|(a, b)| a * b).sum();
        assert!((lhs_ip - rhs_ip).abs() < 1e-13);
    }

    #[test]
    fn complex_congruence_distinguishes_transpose_and_hermitian_adjoints() {
        // Complex-symmetric 2x2 matrix K and complex fold F = [[1 + i], [2 - i]].
        let k = Coo::from_triplets(
            2,
            2,
            vec![0, 0, 1, 1],
            vec![0, 1, 0, 1],
            vec![
                c64::new(2.0, 1.0),
                c64::new(0.5, -0.25),
                c64::new(0.5, -0.25),
                c64::new(3.0, 2.0),
            ],
        )
        .expect("k")
        .to_csr()
        .expect("k csr");
        let f = Coo::from_triplets(
            2,
            1,
            vec![0, 1],
            vec![0, 0],
            vec![c64::new(1.0, 1.0), c64::new(2.0, -1.0)],
        )
        .expect("f")
        .to_csr()
        .expect("f csr");

        for adjoint in [AdjointKind::Transpose, AdjointKind::Hermitian] {
            let plan = FixedPatternCongruence::analyze(&k, &f, adjoint).expect("plan");
            let got = plan.eval_csr(&k).expect("eval");
            let expected =
                csr_spmm(&csr_adjoint(&f, adjoint), &csr_spmm(&k, &f).expect("kf")).expect("ref");
            let diff = got.values()[0] - expected.values()[0];
            assert!(diff.modulus() < 1e-13, "{adjoint:?}: diff={diff:?}");
        }
    }

    #[test]
    fn refuses_pattern_change_and_dimension_mismatch() {
        let k1 = Coo::from_triplets(2, 2, vec![0, 1], vec![0, 1], vec![1.0, 2.0])
            .expect("k1")
            .to_csr()
            .expect("csr");
        let k2 = Coo::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![1.0, 0.5, 2.0])
            .expect("k2")
            .to_csr()
            .expect("csr");
        let f = Coo::from_triplets(2, 1, vec![0, 1], vec![0, 0], vec![1.0, 1.0])
            .expect("f")
            .to_csr()
            .expect("csr");

        let plan = FixedPatternCongruence::analyze(&k1, &f, AdjointKind::Transpose).expect("plan");
        assert!(matches!(
            plan.eval_csr(&k2),
            Err(CongruenceError::PatternChanged)
        ));

        let bad_f = Coo::from_triplets(3, 1, vec![0], vec![0], vec![1.0])
            .expect("bad")
            .to_csr()
            .expect("csr");
        assert!(matches!(
            FixedPatternCongruence::analyze(&k1, &bad_f, AdjointKind::Transpose),
            Err(CongruenceError::DimensionMismatch {
                matrix_rows: 2,
                fold_rows: 3
            })
        ));
    }
}
