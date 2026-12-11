//! Algebraic subspace-correction preconditioner and quotient discrete gradient builder.
//!
//! Targets singular-nullspace or near-singular-nullspace sparse systems such as low-frequency
//! curl-curl edge systems `A = K + i omega M` where `K G = 0` on the discrete gradient subspace
//! `range(G)`. Combining a fine-level smoother `S` (diagonal Jacobi or symmetric Gauss-Seidel)
//! with an exact once-factored Galerkin coarse-space solve `A_c = G^* A G` yields the additive
//! correction
//!
//! `M^{-1} r = S(r) + G A_c^{-1} G^* r`
//!
//! (Hiruma, Mifune & Matsuo, IEEE Trans. Magn., DOI 10.1109/TMAG.2025.3638880, Eq. 10) or the
//! two-level multiplicative correction `x_0 = S(r), M^{-1} r = x_0 + G A_c^{-1} G^* (r - A x_0)`.
//! Both real (`f64`) and complex (`c64`) operators are supported with selectable plain transpose
//! `G^T` (preserving complex symmetry `A = A^T`) or Hermitian adjoint `G^H`.

use std::collections::BTreeMap;
use std::fmt;

use crate::linear::direct::{DirectFactorization, DirectFailure};
use crate::sparse::{c64, Coo, Csr, Scalar, SparseError};

/// Every way building or applying a subspace-correction preconditioner can refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum SubspaceCorrectionError {
    /// Underlying sparse matrix error (shape, indices).
    Sparse(SparseError),
    /// Direct factorization of the coarse operator `G^* A G` refused.
    Direct(DirectFailure),
    /// Matrix row count and prolongation row count disagree.
    DimensionMismatch {
        matrix_rows: usize,
        prolong_rows: usize,
    },
    /// Prolongation matrix has zero columns (no free coarse unknowns).
    EmptyCoarseSpace,
    /// An edge references a node index outside `0..n_nodes`.
    InvalidNode {
        edge: usize,
        node: usize,
        n_nodes: usize,
    },
    /// A pinned edge index is outside `0..n_edges`.
    InvalidPinnedEdge { edge: usize, n_edges: usize },
    /// A pinned node index is outside `0..n_nodes`.
    InvalidPinnedNode { node: usize, n_nodes: usize },
    /// Fine-level matrix has a zero diagonal entry required by the smoother.
    ZeroDiagonal { row: usize },
    /// A matrix entry or right-hand-side component is non-finite.
    NonFiniteEntry { row: usize },
    /// Invalid iterative solver parameter (tolerance, restart, or iteration budget).
    InvalidParameter(&'static str),
    /// Complex GMRES did not reach `rtol` within `max_iter` iterations.
    GmresDidNotConverge {
        iterations: usize,
        relative_residual: f64,
        rtol: f64,
    },
}

impl fmt::Display for SubspaceCorrectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sparse(err) => write!(f, "sparse error: {err}"),
            Self::Direct(err) => write!(f, "coarse direct factorization failed: {err:?}"),
            Self::DimensionMismatch {
                matrix_rows,
                prolong_rows,
            } => write!(
                f,
                "prolongation row count {prolong_rows} does not match matrix order {matrix_rows}"
            ),
            Self::EmptyCoarseSpace => {
                f.write_str("prolongation matrix has zero coarse columns; supply a non-empty subspace")
            }
            Self::InvalidNode {
                edge,
                node,
                n_nodes,
            } => write!(
                f,
                "edge {edge} references node {node}, outside 0..{n_nodes}"
            ),
            Self::InvalidPinnedEdge { edge, n_edges } => {
                write!(f, "pinned edge {edge} is outside 0..{n_edges}")
            }
            Self::InvalidPinnedNode { node, n_nodes } => {
                write!(f, "pinned node {node} is outside 0..{n_nodes}")
            }
            Self::ZeroDiagonal { row } => {
                write!(f, "fine matrix has zero diagonal at row {row}")
            }
            Self::NonFiniteEntry { row } => {
                write!(f, "non-finite entry encountered at row {row}")
            }
            Self::InvalidParameter(msg) => f.write_str(msg),
            Self::GmresDidNotConverge {
                iterations,
                relative_residual,
                rtol,
            } => write!(
                f,
                "complex GMRES did not converge in {iterations} iterations (relres={relative_residual:.3e} > rtol={rtol:.3e})"
            ),
        }
    }
}

impl std::error::Error for SubspaceCorrectionError {}

impl From<SparseError> for SubspaceCorrectionError {
    fn from(err: SparseError) -> Self {
        Self::Sparse(err)
    }
}

impl From<DirectFailure> for SubspaceCorrectionError {
    fn from(err: DirectFailure) -> Self {
        Self::Direct(err)
    }
}

/// How the restriction operator `R = G^*` is formed from the prolongation `G`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjointKind {
    /// Plain transpose `G^T` (preserves complex symmetry `A = A^T`).
    Transpose,
    /// Conjugate transpose `G^H` (for Hermitian or general complex operators).
    Hermitian,
}

/// How the fine smoother `S` and coarse subspace solve `G A_c^{-1} R` combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrectionComposition {
    /// Additive two-level correction: `M^{-1} r = S(r) + G A_c^{-1} R r`.
    Additive,
    /// Multiplicative two-level correction: `x_0 = S(r)`, `M^{-1} r = x_0 + G A_c^{-1} R (r - A x_0)`.
    Multiplicative,
}

/// Fine-level smoother paired with the coarse subspace solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmootherKind {
    /// Diagonal inverse `D^{-1}`.
    Jacobi,
    /// Symmetric Gauss-Seidel `(D + U)^{-1} D (D + L)^{-1}`.
    SymmetricGaussSeidel,
}

/// Configuration for [`SubspaceCorrection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubspaceCorrectionOptions {
    /// Whether restriction uses plain transpose `G^T` or Hermitian adjoint `G^H`.
    pub adjoint: AdjointKind,
    /// Whether fine and coarse actions combine additively or multiplicatively.
    pub composition: CorrectionComposition,
    /// Fine-level smoother choice.
    pub smoother: SmootherKind,
}

impl Default for SubspaceCorrectionOptions {
    fn default() -> Self {
        Self {
            adjoint: AdjointKind::Transpose,
            composition: CorrectionComposition::Additive,
            smoother: SmootherKind::Jacobi,
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi] = lo;
        }
    }
}

fn validate_quotient_inputs(
    n_nodes: usize,
    edges: &[(usize, usize)],
    pinned_edges: &[usize],
    pinned_nodes: &[usize],
) -> Result<Vec<bool>, SubspaceCorrectionError> {
    let n_edges = edges.len();
    for (edge, &(u, v)) in edges.iter().enumerate() {
        if u >= n_nodes {
            return Err(SubspaceCorrectionError::InvalidNode {
                edge,
                node: u,
                n_nodes,
            });
        }
        if v >= n_nodes {
            return Err(SubspaceCorrectionError::InvalidNode {
                edge,
                node: v,
                n_nodes,
            });
        }
    }
    let mut edge_is_pinned = vec![false; n_edges];
    for &edge in pinned_edges {
        if edge >= n_edges {
            return Err(SubspaceCorrectionError::InvalidPinnedEdge { edge, n_edges });
        }
        edge_is_pinned[edge] = true;
    }
    for &node in pinned_nodes {
        if node >= n_nodes {
            return Err(SubspaceCorrectionError::InvalidPinnedNode { node, n_nodes });
        }
    }
    Ok(edge_is_pinned)
}

/// Build the gauge-compatible quotient discrete gradient matrix `G` (`n_edges x n_free_classes`).
///
/// Endpoints of every edge in `pinned_edges` are merged into one quotient scalar class so that
/// every pinned edge evaluates to zero difference (`phi(v) - phi(u) = 0`), preserving the discrete
/// exact sequence `curl(grad) = 0` on the quotient space. Any class containing a node in
/// `pinned_nodes` is grounded (removed); every connected component of the edge graph without a
/// grounded class grounds its lowest-index quotient class so `G` has full column rank.
///
/// Each unmerged edge `e = (u, v)` receives `-1` at `class(u)` (if free) and `+1` at `class(v)`
/// (if free).
///
/// # Errors
/// Refuses out-of-range node or edge indices.
pub fn quotient_gradient(
    n_nodes: usize,
    edges: &[(usize, usize)],
    pinned_edges: &[usize],
    pinned_nodes: &[usize],
) -> Result<Csr<f64>, SubspaceCorrectionError> {
    let n_edges = edges.len();
    let edge_is_pinned = validate_quotient_inputs(n_nodes, edges, pinned_edges, pinned_nodes)?;

    // 1. Merge endpoints of every pinned edge into the same scalar quotient class.
    let mut quotient = UnionFind::new(n_nodes);
    for (edge, &(u, v)) in edges.iter().enumerate() {
        if edge_is_pinned[edge] {
            quotient.union(u, v);
        }
    }

    // 2. Track connected components of the full edge graph over quotient classes.
    let mut components = UnionFind::new(n_nodes);
    let mut touched_node = vec![false; n_nodes];
    for &(u, v) in edges {
        touched_node[u] = true;
        touched_node[v] = true;
        let qu = quotient.find(u);
        let qv = quotient.find(v);
        components.union(qu, qv);
    }

    let mut grounded_class = vec![false; n_nodes];
    for &node in pinned_nodes {
        grounded_class[quotient.find(node)] = true;
    }

    // Ground one deterministic root quotient class per connected component that has none yet.
    let mut component_has_ground: BTreeMap<usize, bool> = BTreeMap::new();
    let mut component_first_class: BTreeMap<usize, usize> = BTreeMap::new();
    for (node, &is_touched) in touched_node.iter().enumerate() {
        if !is_touched {
            continue;
        }
        let q = quotient.find(node);
        let c = components.find(q);
        component_first_class.entry(c).or_insert(q);
        let entry = component_has_ground.entry(c).or_insert(false);
        if grounded_class[q] {
            *entry = true;
        }
    }
    for (comp, has_ground) in component_has_ground {
        if !has_ground {
            if let Some(&root_class) = component_first_class.get(&comp) {
                grounded_class[root_class] = true;
            }
        }
    }

    // 3. Number free quotient classes contiguously in ascending representative order.
    let mut class_to_col: Vec<Option<u32>> = vec![None; n_nodes];
    let mut n_cols: usize = 0;
    for (node, &is_touched) in touched_node.iter().enumerate() {
        if !is_touched {
            continue;
        }
        let q = quotient.find(node);
        if grounded_class[q] || class_to_col[q].is_some() {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            class_to_col[q] = Some(n_cols as u32);
        }
        n_cols += 1;
    }

    let mut coo = Coo::with_capacity(n_edges, n_cols, n_edges * 2);
    for (edge, &(u, v)) in edges.iter().enumerate() {
        let qu = quotient.find(u);
        let qv = quotient.find(v);
        if qu == qv {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let row = edge as u32;
        if let Some(col_u) = class_to_col[qu] {
            coo.push_unchecked(row, col_u, -1.0);
        }
        if let Some(col_v) = class_to_col[qv] {
            coo.push_unchecked(row, col_v, 1.0);
        }
    }
    Ok(coo.to_csr()?)
}

/// Conjugate a scalar when `AdjointKind::Hermitian` is selected.
fn conjugate_scalar<T: Scalar>(value: T, adjoint: AdjointKind) -> T {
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

/// Sparse matrix transpose or conjugate-transpose.
fn csr_adjoint<T: Scalar>(a: &Csr<T>, adjoint: AdjointKind) -> Csr<T> {
    let mut transposed = a.transpose();
    if adjoint == AdjointKind::Hermitian && !T::TRANSPOSE_IS_ADJOINT {
        for v in transposed.values_mut() {
            *v = conjugate_scalar(*v, adjoint);
        }
    }
    transposed
}

/// Sparse matrix-matrix product `C = A * B` in CSR format.
fn csr_spmm<T: Scalar>(a: &Csr<T>, b: &Csr<T>) -> Result<Csr<T>, SparseError> {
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

/// Lift a real sparse matrix `Csr<f64>` into `Csr<c64>`.
fn lift_real_csr_to_complex(g: &Csr<f64>) -> Result<Csr<c64>, SparseError> {
    let (m, n) = g.shape();
    let (indptr, indices, values) = (g.indptr(), g.indices(), g.values());
    let mut coo = Coo::with_capacity(m, n, g.nnz());
    for row in 0..m {
        let (lo, hi) = (indptr[row] as usize, indptr[row + 1] as usize);
        #[allow(clippy::cast_possible_truncation)]
        let r_u32 = row as u32;
        for p in lo..hi {
            coo.push_unchecked(r_u32, indices[p], c64::new(values[p], 0.0));
        }
    }
    coo.to_csr()
}

/// Two-level algebraic subspace-correction preconditioner over `f64` or `c64`.
///
/// Combines a fine-level smoother with a once-factored coarse Galerkin operator `A_c = R A G`
/// where `R = G^T` or `G^H`.
pub struct SubspaceCorrection<T: Scalar = f64> {
    matrix: Csr<T>,
    prolong: Csr<T>,
    restrict: Csr<T>,
    coarse_factor: DirectFactorization<T>,
    diag: Vec<T>,
    inv_diag: Vec<T>,
    options: SubspaceCorrectionOptions,
}

impl<T: Scalar> SubspaceCorrection<T> {
    /// Build and factor the coarse operator `A_c = G^* A G` once.
    ///
    /// # Errors
    /// Refuses non-square `matrix`, mismatched prolongation rows, empty coarse space, zero or
    /// non-finite fine diagonal, or a singular coarse operator.
    pub fn new(
        matrix: &Csr<T>,
        prolong: &Csr<T>,
        options: SubspaceCorrectionOptions,
    ) -> Result<Self, SubspaceCorrectionError> {
        let (n_rows, n_cols) = matrix.shape();
        if n_rows != n_cols {
            return Err(SubspaceCorrectionError::Sparse(SparseError::NotSquare {
                n_rows,
                n_cols,
            }));
        }
        let (p_rows, p_cols) = prolong.shape();
        if p_rows != n_rows {
            return Err(SubspaceCorrectionError::DimensionMismatch {
                matrix_rows: n_rows,
                prolong_rows: p_rows,
            });
        }
        if p_cols == 0 {
            return Err(SubspaceCorrectionError::EmptyCoarseSpace);
        }

        let diag = matrix.diagonal()?;
        let mut inv_diag = Vec::with_capacity(n_rows);
        for (row, &d) in diag.iter().enumerate() {
            if !d.is_finite() {
                return Err(SubspaceCorrectionError::NonFiniteEntry { row });
            }
            if d == T::ZERO {
                return Err(SubspaceCorrectionError::ZeroDiagonal { row });
            }
            let inv = T::ONE / d;
            if !inv.is_finite() {
                return Err(SubspaceCorrectionError::ZeroDiagonal { row });
            }
            inv_diag.push(inv);
        }

        let restrict = csr_adjoint(prolong, options.adjoint);
        let ag = csr_spmm(matrix, prolong)?;
        let a_coarse = csr_spmm(&restrict, &ag)?;
        let mut coarse_factor = DirectFactorization::new(&a_coarse)?;
        coarse_factor.refactor(&a_coarse)?;

        Ok(Self {
            matrix: matrix.clone(),
            prolong: prolong.clone(),
            restrict,
            coarse_factor,
            diag,
            inv_diag,
            options,
        })
    }

    /// Fine system dimension.
    #[must_use]
    pub fn fine_dim(&self) -> usize {
        self.matrix.shape().0
    }

    /// Coarse subspace dimension.
    #[must_use]
    pub fn coarse_dim(&self) -> usize {
        self.prolong.shape().1
    }

    /// Apply the fine-level smoother `S(r)`.
    fn smooth(&self, r: &[T]) -> Vec<T> {
        let n = self.fine_dim();
        match self.options.smoother {
            SmootherKind::Jacobi => r
                .iter()
                .zip(&self.inv_diag)
                .map(|(&ri, &di)| ri * di)
                .collect(),
            SmootherKind::SymmetricGaussSeidel => {
                let (indptr, indices, values) = (
                    self.matrix.indptr(),
                    self.matrix.indices(),
                    self.matrix.values(),
                );
                // Forward sweep: (D + L) y = r
                let mut y = vec![T::ZERO; n];
                for row in 0..n {
                    let mut acc = r[row];
                    let (lo, hi) = (indptr[row] as usize, indptr[row + 1] as usize);
                    for p in lo..hi {
                        let col = indices[p] as usize;
                        if col < row {
                            acc -= values[p] * y[col];
                        }
                    }
                    y[row] = acc * self.inv_diag[row];
                }
                // Backward sweep: (D + U) x = D y
                let mut x = vec![T::ZERO; n];
                for row in (0..n).rev() {
                    let mut acc = self.diag[row] * y[row];
                    let (lo, hi) = (indptr[row] as usize, indptr[row + 1] as usize);
                    for p in lo..hi {
                        let col = indices[p] as usize;
                        if col > row {
                            acc -= values[p] * x[col];
                        }
                    }
                    x[row] = acc * self.inv_diag[row];
                }
                x
            }
        }
    }

    /// Apply the coarse correction `G A_c^{-1} R v`.
    fn coarse_correct(&self, v: &[T]) -> Result<Vec<T>, SubspaceCorrectionError> {
        let mut rhs_coarse = self.restrict.matvec(v)?;
        self.coarse_factor.solve_in_place(&mut rhs_coarse, 1)?;
        Ok(self.prolong.matvec(&rhs_coarse)?)
    }

    /// Apply the preconditioner `z = M^{-1} r`.
    ///
    /// # Errors
    /// Refuses a vector whose length disagrees with the fine dimension or a coarse solve failure.
    pub fn apply(&self, r: &[T]) -> Result<Vec<T>, SubspaceCorrectionError> {
        let n = self.fine_dim();
        if r.len() != n {
            return Err(SubspaceCorrectionError::Sparse(
                SparseError::ShapeMismatch {
                    expected: n,
                    got: r.len(),
                },
            ));
        }
        let x0 = self.smooth(r);
        match self.options.composition {
            CorrectionComposition::Additive => {
                let c = self.coarse_correct(r)?;
                Ok(x0.into_iter().zip(c).map(|(a, b)| a + b).collect())
            }
            CorrectionComposition::Multiplicative => {
                let ax0 = self.matrix.matvec(&x0)?;
                let rem: Vec<T> = r.iter().zip(ax0).map(|(&ri, axi)| ri - axi).collect();
                let c = self.coarse_correct(&rem)?;
                Ok(x0.into_iter().zip(c).map(|(a, b)| a + b).collect())
            }
        }
    }
}

impl SubspaceCorrection<c64> {
    /// Build a complex subspace-correction preconditioner from a real topological prolongation `G`.
    ///
    /// # Errors
    /// As [`SubspaceCorrection::new`].
    pub fn from_real_prolongation(
        matrix: &Csr<c64>,
        prolong: &Csr<f64>,
        options: SubspaceCorrectionOptions,
    ) -> Result<Self, SubspaceCorrectionError> {
        let prolong_c = lift_real_csr_to_complex(prolong)?;
        Self::new(matrix, &prolong_c, options)
    }
}

/// Result of a complex GMRES solve.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexKrylovOutcome {
    /// Converged complex solution vector `x`.
    pub solution: Vec<c64>,
    /// Total matrix-vector products performed across all restart cycles.
    pub iterations: usize,
    /// True relative residual `||b - A x||_2 / ||b||_2`.
    pub relative_residual: f64,
}

fn complex_dot_hermitian(a: &[c64], b: &[c64]) -> c64 {
    let mut sum = c64::ZERO;
    for (&ai, &bi) in a.iter().zip(b) {
        sum += c64::new(ai.re, -ai.im) * bi;
    }
    sum
}

fn complex_norm2(v: &[c64]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for &x in v {
        sum_sq += x.re * x.re + x.im * x.im;
    }
    sum_sq.sqrt()
}

/// Execute one restarted Arnoldi cycle of right-preconditioned complex GMRES.
fn gmres_complex_cycle(
    matrix: &Csr<c64>,
    precond: Option<&SubspaceCorrection<c64>>,
    initial_residual: &[c64],
    beta: f64,
    tol: f64,
    steps_limit: usize,
    solution: &mut [c64],
) -> Result<usize, SubspaceCorrectionError> {
    let n_rows = solution.len();
    let mut basis: Vec<Vec<c64>> = Vec::with_capacity(steps_limit + 1);
    let mut precond_basis: Vec<Vec<c64>> = Vec::with_capacity(steps_limit);
    basis.push(
        initial_residual
            .iter()
            .map(|&v| v.scale(1.0 / beta))
            .collect(),
    );

    let mut h_cols: Vec<Vec<c64>> = Vec::with_capacity(steps_limit);
    let mut cs: Vec<c64> = Vec::with_capacity(steps_limit);
    let mut sn: Vec<c64> = Vec::with_capacity(steps_limit);
    let mut rhs_hess = vec![c64::ZERO; steps_limit + 1];
    rhs_hess[0] = c64::new(beta, 0.0);

    let mut k_done = 0usize;
    for step in 0..steps_limit {
        let precond_vec = match precond {
            Some(p) => p.apply(&basis[step])?,
            None => basis[step].clone(),
        };
        let mut arnoldi_vec = matrix.matvec(&precond_vec)?;
        precond_basis.push(precond_vec);

        let mut h_col = vec![c64::ZERO; step + 2];
        for _pass in 0..2 {
            for (row, vi) in basis.iter().enumerate().take(step + 1) {
                let hij = complex_dot_hermitian(vi, &arnoldi_vec);
                h_col[row] += hij;
                for (wk, &vik) in arnoldi_vec.iter_mut().zip(vi) {
                    *wk -= hij * vik;
                }
            }
        }
        let h_next = complex_norm2(&arnoldi_vec);
        h_col[step + 1] = c64::new(h_next, 0.0);

        if h_next > 0.0 {
            basis.push(arnoldi_vec.iter().map(|&v| v.scale(1.0 / h_next)).collect());
        } else {
            basis.push(vec![c64::ZERO; n_rows]);
        }

        for row in 0..step {
            let c_conj = c64::new(cs[row].re, -cs[row].im);
            let s_conj = c64::new(sn[row].re, -sn[row].im);
            let tmp = c_conj * h_col[row] + s_conj * h_col[row + 1];
            h_col[row + 1] = -sn[row] * h_col[row] + cs[row] * h_col[row + 1];
            h_col[row] = tmp;
        }

        let a_val = h_col[step];
        let b_val = h_col[step + 1];
        let denom = a_val.modulus().hypot(b_val.modulus());
        let (cj, sj) = if denom == 0.0 {
            (c64::ONE, c64::ZERO)
        } else {
            (a_val.scale(1.0 / denom), b_val.scale(1.0 / denom))
        };
        let cj_conj = c64::new(cj.re, -cj.im);
        let sj_conj = c64::new(sj.re, -sj.im);
        h_col[step] = cj_conj * a_val + sj_conj * b_val;
        h_col[step + 1] = c64::ZERO;
        let g_next = -sj * rhs_hess[step];
        rhs_hess[step] = cj_conj * rhs_hess[step];
        rhs_hess[step + 1] = g_next;

        cs.push(cj);
        sn.push(sj);
        h_cols.push(h_col);
        k_done = step + 1;

        if rhs_hess[step + 1].modulus() <= tol || h_next == 0.0 {
            break;
        }
    }

    let mut coeffs = vec![c64::ZERO; k_done];
    for row in (0..k_done).rev() {
        let mut acc = rhs_hess[row];
        for (col_idx, col) in h_cols.iter().enumerate().take(k_done).skip(row + 1) {
            acc -= col[row] * coeffs[col_idx];
        }
        let pivot = h_cols[row][row];
        if pivot.modulus() == 0.0 {
            break;
        }
        coeffs[row] = acc / pivot;
    }
    for (coeff, zj) in coeffs.iter().zip(&precond_basis) {
        for (xi, &zji) in solution.iter_mut().zip(zj) {
            *xi += *coeff * zji;
        }
    }
    Ok(k_done)
}

/// Right-preconditioned restarted GMRES(m) over complex sparse systems `A x = b`.
///
/// Right preconditioning preserves the true unpreconditioned residual norm `||b - A x||_2`
/// directly in the Arnoldi Hessenberg system.
///
/// # Errors
/// Refuses invalid parameters, shape mismatches, non-finite inputs, preconditioner failures, or
/// failure to reach `rtol` within `max_iter` iterations.
pub fn gmres_complex(
    matrix: &Csr<c64>,
    rhs: &[c64],
    precond: Option<&SubspaceCorrection<c64>>,
    rtol: f64,
    restart: usize,
    max_iter: usize,
) -> Result<ComplexKrylovOutcome, SubspaceCorrectionError> {
    let (n_rows, n_cols) = matrix.shape();
    if n_rows != n_cols {
        return Err(SubspaceCorrectionError::Sparse(SparseError::NotSquare {
            n_rows,
            n_cols,
        }));
    }
    if rhs.len() != n_rows {
        return Err(SubspaceCorrectionError::Sparse(
            SparseError::ShapeMismatch {
                expected: n_rows,
                got: rhs.len(),
            },
        ));
    }
    if !rtol.is_finite() || rtol <= 0.0 {
        return Err(SubspaceCorrectionError::InvalidParameter(
            "rtol must be finite and positive",
        ));
    }
    if restart == 0 || max_iter == 0 {
        return Err(SubspaceCorrectionError::InvalidParameter(
            "restart and max_iter must be positive",
        ));
    }
    for (row, &bi) in rhs.iter().enumerate() {
        if !bi.is_finite() {
            return Err(SubspaceCorrectionError::NonFiniteEntry { row });
        }
    }

    let rhs_norm = complex_norm2(rhs);
    let mut solution = vec![c64::ZERO; n_rows];
    if rhs_norm == 0.0 {
        return Ok(ComplexKrylovOutcome {
            solution,
            iterations: 0,
            relative_residual: 0.0,
        });
    }

    let tol = rtol * rhs_norm;
    let m_cap = restart.min(n_rows).max(1);
    let mut total_iters = 0usize;

    while total_iters < max_iter {
        let ax = matrix.matvec(&solution)?;
        let res0: Vec<c64> = rhs.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
        let beta = complex_norm2(&res0);
        if beta <= tol {
            return Ok(ComplexKrylovOutcome {
                solution,
                iterations: total_iters,
                relative_residual: beta / rhs_norm,
            });
        }
        let steps_limit = m_cap.min(max_iter - total_iters);
        let done = gmres_complex_cycle(
            matrix,
            precond,
            &res0,
            beta,
            tol,
            steps_limit,
            &mut solution,
        )?;
        total_iters += done;
    }

    let ax = matrix.matvec(&solution)?;
    let res: Vec<c64> = rhs.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
    let rel_res = complex_norm2(&res) / rhs_norm;
    if rel_res <= rtol {
        Ok(ComplexKrylovOutcome {
            solution,
            iterations: total_iters,
            relative_residual: rel_res,
        })
    } else {
        Err(SubspaceCorrectionError::GmresDidNotConverge {
            iterations: total_iters,
            relative_residual: rel_res,
            rtol,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::direct;

    /// Build a 2-D structured grid of `nx x ny` cells (nodes `(nx+1)*(ny+1)`, edges, and faces)
    /// and assemble a synthetic discrete curl-curl + `i * omega * M` complex edge system where
    /// `K = C^T C` satisfies `K G = 0` identically.
    fn synthetic_edge_curl_curl_system(
        nx: usize,
        ny: usize,
        omega: f64,
    ) -> (Csr<c64>, Csr<f64>, Vec<c64>) {
        let n_nodes = (nx + 1) * (ny + 1);
        let node = |ix: usize, iy: usize| iy * (nx + 1) + ix;

        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut pinned_edges: Vec<usize> = Vec::new();
        // Horizontal edges: index = iy * nx + ix
        for iy in 0..=ny {
            for ix in 0..nx {
                let idx = edges.len();
                edges.push((node(ix, iy), node(ix + 1, iy)));
                if iy == 0 || iy == ny {
                    pinned_edges.push(idx);
                }
            }
        }
        let n_horiz = edges.len();
        // Vertical edges: index = n_horiz + iy * (nx + 1) + ix
        for iy in 0..ny {
            for ix in 0..=nx {
                let idx = edges.len();
                edges.push((node(ix, iy), node(ix, iy + 1)));
                if ix == 0 || ix == nx {
                    pinned_edges.push(idx);
                }
            }
        }
        let n_edges = edges.len();
        let h_edge = |ix: usize, iy: usize| iy * nx + ix;
        let v_edge = |ix: usize, iy: usize| n_horiz + iy * (nx + 1) + ix;

        let mut is_pinned = vec![false; n_edges];
        for &e in &pinned_edges {
            is_pinned[e] = true;
        }

        // Discrete curl matrix C (n_faces x n_edges): counterclockwise circulation per cell.
        let n_faces = nx * ny;
        let mut c_coo = Coo::with_capacity(n_faces, n_edges, n_faces * 4);
        for iy in 0..ny {
            for ix in 0..nx {
                #[allow(clippy::cast_possible_truncation)]
                let face = (iy * nx + ix) as u32;
                let entries = [
                    (h_edge(ix, iy), 1.0_f64),
                    (v_edge(ix + 1, iy), 1.0_f64),
                    (h_edge(ix, iy + 1), -1.0_f64),
                    (v_edge(ix, iy), -1.0_f64),
                ];
                for (e, s) in entries {
                    if !is_pinned[e] {
                        #[allow(clippy::cast_possible_truncation)]
                        c_coo.push_unchecked(face, e as u32, s);
                    }
                }
            }
        }
        let curl = c_coo.to_csr().expect("curl csr");
        let curl_t = curl.transpose();
        let k_real = csr_spmm(&curl_t, &curl).expect("C^T C");

        // Assemble complex system A = K + i * omega * M on free edges (spatially varying
        // conductivity weights so M is not a scalar multiple of I on ker(curl)), diagonal 1 on pinned edges.
        let mut a_coo = Coo::with_capacity(n_edges, n_edges, k_real.nnz() + n_edges);
        let (kp, ki, kv) = (k_real.indptr(), k_real.indices(), k_real.values());
        for row in 0..n_edges {
            #[allow(clippy::cast_possible_truncation)]
            let r_u32 = row as u32;
            if is_pinned[row] {
                a_coo.push_unchecked(r_u32, r_u32, c64::ONE);
            } else {
                for p in kp[row] as usize..kp[row + 1] as usize {
                    a_coo.push_unchecked(r_u32, ki[p], c64::new(kv[p], 0.0));
                }
                #[allow(clippy::cast_precision_loss)]
                let sigma = if row % 3 == 0 {
                    1.0
                } else {
                    1.0e-2 * (1.0 + (row % 7) as f64)
                };
                a_coo.push_unchecked(r_u32, r_u32, c64::new(0.0, omega * sigma));
            }
        }
        let a_mat = a_coo.to_csr().expect("a csr");

        let g_mat = quotient_gradient(n_nodes, &edges, &pinned_edges, &[]).expect("quotient grad");

        // Verify discrete exact sequence C * G == 0 identically!
        let cg = csr_spmm(&curl, &g_mat).expect("C * G");
        assert!(
            cg.values().iter().all(|v| v.abs() < 1e-14),
            "quotient gradient must lie in ker(curl)"
        );

        // Build RHS with both solenoidal and strong gradient components to stress low-frequency stall.
        let mut rhs = vec![c64::ZERO; n_edges];
        let g_ones = g_mat.matvec(&vec![1.0; g_mat.shape().1]).expect("G * 1");
        for (i, val) in rhs.iter_mut().enumerate() {
            if !is_pinned[i] {
                #[allow(clippy::cast_precision_loss)]
                let idx_f = (i + 1) as f64;
                *val = c64::new((idx_f * 0.37).sin() + 0.5 * g_ones[i], (idx_f * 0.19).cos());
            }
        }

        (a_mat, g_mat, rhs)
    }

    #[test]
    fn additive_and_multiplicative_gradient_correction_accelerate_low_frequency_complex_gmres() {
        // Low-frequency eddy-current regime (omega = 1e-4) where unpreconditioned/Jacobi GMRES
        // stalls on the gradient nullspace of curl-curl, while gradient-space correction resolves it.
        let (a_mat, g_mat, rhs) = synthetic_edge_curl_curl_system(6, 6, 1.0e-4);
        let x_direct = direct::solve(&a_mat, &rhs).expect("direct reference");

        let precond_add = SubspaceCorrection::from_real_prolongation(
            &a_mat,
            &g_mat,
            SubspaceCorrectionOptions::default(),
        )
        .expect("additive precond");
        assert!(precond_add.coarse_dim() > 0);

        let out_add = gmres_complex(&a_mat, &rhs, Some(&precond_add), 1.0e-10, 40, 200)
            .expect("additive gmres");
        let out_unprecond = gmres_complex(&a_mat, &rhs, None, 1.0e-10, 40, 200);

        // Additive gradient correction converges cleanly and matches direct LU to <= 1e-9.
        let err_add: Vec<c64> = out_add
            .solution
            .iter()
            .zip(&x_direct)
            .map(|(&a, &b)| a - b)
            .collect();
        let rel_err_add = complex_norm2(&err_add) / complex_norm2(&x_direct);
        assert!(
            rel_err_add < 1.0e-8,
            "additive solution relative error {rel_err_add:.3e} too large"
        );

        // Unpreconditioned GMRES either fails to converge or needs strictly more iterations.
        if let Ok(plain) = out_unprecond {
            assert!(
                out_add.iterations < plain.iterations,
                "gradient correction ({}) should beat unpreconditioned GMRES ({})",
                out_add.iterations,
                plain.iterations
            );
        }

        // Multiplicative + Symmetric Gauss-Seidel option also matches direct LU.
        let precond_mult = SubspaceCorrection::from_real_prolongation(
            &a_mat,
            &g_mat,
            SubspaceCorrectionOptions {
                adjoint: AdjointKind::Transpose,
                composition: CorrectionComposition::Multiplicative,
                smoother: SmootherKind::SymmetricGaussSeidel,
            },
        )
        .expect("multiplicative precond");
        let out_mult = gmres_complex(&a_mat, &rhs, Some(&precond_mult), 1.0e-10, 40, 200)
            .expect("multiplicative gmres");
        let err_mult: Vec<c64> = out_mult
            .solution
            .iter()
            .zip(&x_direct)
            .map(|(&a, &b)| a - b)
            .collect();
        let rel_err_mult = complex_norm2(&err_mult) / complex_norm2(&x_direct);
        assert!(
            rel_err_mult < 1.0e-8,
            "multiplicative solution relative error {rel_err_mult:.3e} too large"
        );
        assert!(
            out_mult.iterations <= out_add.iterations,
            "SGS multiplicative ({}) should be at least as sharp as Jacobi additive ({})",
            out_mult.iterations,
            out_add.iterations
        );
    }

    #[test]
    fn real_subspace_correction_and_validation_guards() {
        // Real 2x2 SPD matrix with 1-D coarse vector G = [1; 1].
        let a = Coo::from_triplets(
            2,
            2,
            vec![0, 0, 1, 1],
            vec![0, 1, 0, 1],
            vec![4.0, -1.0, -1.0, 4.0],
        )
        .expect("coo")
        .to_csr()
        .expect("csr");
        let g = Coo::from_triplets(2, 1, vec![0, 1], vec![0, 0], vec![1.0, 1.0])
            .expect("coo")
            .to_csr()
            .expect("csr");
        let precond = SubspaceCorrection::new(&a, &g, SubspaceCorrectionOptions::default())
            .expect("real precond");
        let z = precond.apply(&[3.0, 3.0]).expect("apply");
        // Jacobi gives [0.75, 0.75]; coarse A_c = [1, 1] A [1; 1] = 6, G^T r = 6 -> coarse = [1, 1].
        assert!((z[0] - 1.75).abs() < 1e-13);
        assert!((z[1] - 1.75).abs() < 1e-13);

        // Empty coarse space is refused.
        let empty_g = Coo::<f64>::with_capacity(2, 0, 0)
            .to_csr()
            .expect("empty csr");
        assert!(matches!(
            SubspaceCorrection::new(&a, &empty_g, SubspaceCorrectionOptions::default()),
            Err(SubspaceCorrectionError::EmptyCoarseSpace)
        ));

        // Out-of-bounds pinned edge is refused.
        assert!(matches!(
            quotient_gradient(2, &[(0, 1)], &[3], &[]),
            Err(SubspaceCorrectionError::InvalidPinnedEdge {
                edge: 3,
                n_edges: 1
            })
        ));
    }
}
