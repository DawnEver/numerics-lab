//! Algebraic subspace-correction preconditioner and quotient discrete gradient builder.
//!
//! Targets singular-nullspace or near-singular-nullspace sparse systems such as low-frequency
//! curl-curl edge systems `A = K + i omega M` where `K G = 0` on the discrete gradient subspace
//! `range(G)`. Combining a fine-level smoother `S` (diagonal Jacobi or symmetric Gauss-Seidel)
//! with an exact once-factored Galerkin coarse-space solve `A_c = G^* A G` yields:
//!
//! - [`CorrectionComposition::Additive`]: `M^{-1} r = S(r) + G A_c^{-1} G^* r`
//!   (Hiruma, Mifune & Matsuo, IEEE Trans. Magn., DOI 10.1109/TMAG.2025.3638880, Eq. 10),
//!   symmetric (and SPD for SPD `A` and SPD `S`), usable with PCG, MINRES, and GMRES.
//! - [`CorrectionComposition::SymmetricMultiplicative`]: symmetric two-level successive correction
//!   `x_0 = S(r)`, `x_1 = x_0 + C(r - A x_0)`, `z = x_1 + S^*(r - A x_1)`, symmetric when `A = A^*`
//!   and usable with PCG/MINRES as well as GMRES.
//! - [`CorrectionComposition::Multiplicative`]: one-sided two-level correction
//!   `x_0 = S(r)`, `M^{-1} r = x_0 + C(r - A x_0)` (non-symmetric; for GMRES / general Krylov,
//!   not PCG or MINRES).
//!
//! Implements [`LinearPreconditioner`] over any [`Scalar`] (`f64` or [`c64`]) with selectable
//! plain transpose `G^T` (preserving complex symmetry `A = A^T`) or Hermitian adjoint `G^H`.

use std::collections::BTreeMap;
use std::fmt;

pub use crate::linear::congruence::AdjointKind;
use crate::linear::congruence::{conjugate_scalar, csr_adjoint};
use crate::linear::direct::{DirectFactorization, DirectFailure};
use crate::linear::precond::LinearPreconditioner;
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
    /// Fine-level matrix has an exact zero diagonal entry required by the smoother.
    ZeroDiagonal { row: usize },
    /// Fine-level matrix has a non-zero subnormal/tiny diagonal whose reciprocal overflows.
    TinyDiagonal { row: usize, modulus: f64 },
    /// A matrix entry is non-finite.
    NonFiniteEntry { row: usize },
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
            Self::EmptyCoarseSpace => f.write_str(
                "prolongation matrix has zero coarse columns; supply a non-empty subspace",
            ),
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
            Self::TinyDiagonal { row, modulus } => write!(
                f,
                "fine matrix diagonal at row {row} is too small to invert (|d| = {modulus:.3e})"
            ),
            Self::NonFiniteEntry { row } => {
                write!(f, "non-finite entry encountered at row {row}")
            }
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

/// How the fine smoother `S` and coarse subspace solve `C = G A_c^{-1} R` combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrectionComposition {
    /// Additive two-level correction: `M^{-1} r = S(r) + C r`.
    /// Symmetric (and SPD when `A` and `S` are SPD); suitable for PCG, MINRES, and GMRES.
    Additive,
    /// Symmetric two-level successive correction:
    /// `x_0 = S(r)`, `x_1 = x_0 + C (r - A x_0)`, `M^{-1} r = x_1 + S^*(r - A x_1)`.
    /// Preserves symmetry when `A = A^*` (and SPD for SPD `A` with [`SmootherKind::SymmetricGaussSeidel`]);
    /// suitable for PCG, MINRES, and GMRES.
    SymmetricMultiplicative,
    /// One-sided multiplicative two-level correction:
    /// `x_0 = S(r)`, `M^{-1} r = x_0 + C (r - A x_0)`.
    /// Non-symmetric even when `A` and `S` are symmetric: use with GMRES or another general
    /// Krylov method, NOT with PCG or MINRES.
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
    /// Whether fine and coarse actions combine additively, symmetrically, or one-sidedly.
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

/// Symmetric Gauss-Seidel sweep `(D + U)^{-1} D (D + L)^{-1} r` on `matrix`.
fn sgs_sweep<T: Scalar>(matrix: &Csr<T>, diag: &[T], inv_diag: &[T], r: &[T]) -> Vec<T> {
    let n = diag.len();
    let (indptr, indices, values) = (matrix.indptr(), matrix.indices(), matrix.values());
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
        y[row] = acc * inv_diag[row];
    }
    // Backward sweep: (D + U) x = D y
    let mut x = vec![T::ZERO; n];
    for row in (0..n).rev() {
        let mut acc = diag[row] * y[row];
        let (lo, hi) = (indptr[row] as usize, indptr[row + 1] as usize);
        for p in lo..hi {
            let col = indices[p] as usize;
            if col > row {
                acc -= values[p] * x[col];
            }
        }
        x[row] = acc * inv_diag[row];
    }
    x
}

/// Two-level algebraic subspace-correction preconditioner over `f64` or `c64`.
///
/// Combines a fine-level smoother with a once-factored coarse Galerkin operator `A_c = R A G`
/// where `R = G^T` or `G^H`.
pub struct SubspaceCorrection<T: Scalar = f64> {
    matrix: Csr<T>,
    /// Populated only for `SymmetricMultiplicative` + `SymmetricGaussSeidel` so post-smoothing
    /// applies the exact adjoint smoother `S^* = S(A^*)` even when `A` is non-symmetric or complex.
    adjoint_matrix: Option<Csr<T>>,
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
    /// Refuses non-square `matrix`, mismatched prolongation rows, empty coarse space, zero,
    /// subnormal-uninvertible, or non-finite fine diagonal, or a singular coarse operator.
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
                return Err(SubspaceCorrectionError::TinyDiagonal {
                    row,
                    modulus: d.modulus(),
                });
            }
            inv_diag.push(inv);
        }

        let restrict = csr_adjoint(prolong, options.adjoint);
        let ag = matrix.matmul(prolong)?;
        let a_coarse = restrict.matmul(&ag)?;
        // DirectFactorization::new is symbolic only; refactor populates the numeric factors.
        let mut coarse_factor = DirectFactorization::new(&a_coarse)?;
        coarse_factor.refactor(&a_coarse)?;

        let adjoint_matrix = (options.composition
            == CorrectionComposition::SymmetricMultiplicative
            && options.smoother == SmootherKind::SymmetricGaussSeidel)
            .then(|| csr_adjoint(matrix, options.adjoint));

        Ok(Self {
            matrix: matrix.clone(),
            adjoint_matrix,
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
        match self.options.smoother {
            SmootherKind::Jacobi => r
                .iter()
                .zip(&self.inv_diag)
                .map(|(&ri, &di)| ri * di)
                .collect(),
            SmootherKind::SymmetricGaussSeidel => {
                sgs_sweep(&self.matrix, &self.diag, &self.inv_diag, r)
            }
        }
    }

    /// Apply the adjoint fine-level smoother `S^*(r)` matching `self.options.adjoint`.
    fn smooth_adjoint(&self, r: &[T]) -> Vec<T> {
        let adj = self.options.adjoint;
        match self.options.smoother {
            SmootherKind::Jacobi => r
                .iter()
                .zip(&self.inv_diag)
                .map(|(&ri, &di)| ri * conjugate_scalar(di, adj))
                .collect(),
            SmootherKind::SymmetricGaussSeidel => {
                let adj_mat = self.adjoint_matrix.as_ref().unwrap_or(&self.matrix);
                let adj_diag: Vec<T> = self
                    .diag
                    .iter()
                    .map(|&d| conjugate_scalar(d, adj))
                    .collect();
                let adj_inv_diag: Vec<T> = self
                    .inv_diag
                    .iter()
                    .map(|&d| conjugate_scalar(d, adj))
                    .collect();
                sgs_sweep(adj_mat, &adj_diag, &adj_inv_diag, r)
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
            CorrectionComposition::SymmetricMultiplicative => {
                let ax0 = self.matrix.matvec(&x0)?;
                let rem0: Vec<T> = r.iter().zip(ax0).map(|(&ri, axi)| ri - axi).collect();
                let c = self.coarse_correct(&rem0)?;
                let x1: Vec<T> = x0.into_iter().zip(c).map(|(a, b)| a + b).collect();
                let ax1 = self.matrix.matvec(&x1)?;
                let rem1: Vec<T> = r.iter().zip(ax1).map(|(&ri, axi)| ri - axi).collect();
                let post = self.smooth_adjoint(&rem1);
                Ok(x1.into_iter().zip(post).map(|(a, b)| a + b).collect())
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

impl<T: Scalar> LinearPreconditioner<T> for SubspaceCorrection<T> {
    fn apply(&self, v: &[T]) -> Result<Vec<T>, String> {
        Self::apply(self, v).map_err(|err| err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::direct;
    use crate::linear::krylov::{gmres_solve, GmresOptions, Method, PreconditionSide};

    fn complex_norm2(v: &[c64]) -> f64 {
        v.iter()
            .map(|x| x.re * x.re + x.im * x.im)
            .sum::<f64>()
            .sqrt()
    }

    fn real_dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Build a 2-D structured grid of `nx x ny` cells (nodes `(nx+1)*(ny+1)`, edges, and faces)
    /// and assemble a synthetic discrete curl-curl + `i * omega * M` complex edge system where
    /// `K = C^T C` satisfies `K G = 0` identically.
    fn synthetic_edge_curl_curl_system(
        nx: usize,
        ny: usize,
        omega: f64,
    ) -> (Csr<c64>, Csr<f64>, Vec<c64>) {
        let n_nodes = (nx + 1) * (ny + 1);
        let node = |x_idx: usize, y_idx: usize| y_idx * (nx + 1) + x_idx;

        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut pinned_edges: Vec<usize> = Vec::new();
        for y_idx in 0..=ny {
            for x_idx in 0..nx {
                let idx = edges.len();
                edges.push((node(x_idx, y_idx), node(x_idx + 1, y_idx)));
                if y_idx == 0 || y_idx == ny {
                    pinned_edges.push(idx);
                }
            }
        }
        let n_horiz = edges.len();
        for y_idx in 0..ny {
            for x_idx in 0..=nx {
                let idx = edges.len();
                edges.push((node(x_idx, y_idx), node(x_idx, y_idx + 1)));
                if x_idx == 0 || x_idx == nx {
                    pinned_edges.push(idx);
                }
            }
        }
        let n_edges = edges.len();
        let h_edge = |x_idx: usize, y_idx: usize| y_idx * nx + x_idx;
        let v_edge = |x_idx: usize, y_idx: usize| n_horiz + y_idx * (nx + 1) + x_idx;

        let mut is_pinned = vec![false; n_edges];
        for &e in &pinned_edges {
            is_pinned[e] = true;
        }

        let n_faces = nx * ny;
        let mut c_coo = Coo::with_capacity(n_faces, n_edges, n_faces * 4);
        for y_idx in 0..ny {
            for x_idx in 0..nx {
                #[allow(clippy::cast_possible_truncation)]
                let face = (y_idx * nx + x_idx) as u32;
                let entries = [
                    (h_edge(x_idx, y_idx), 1.0_f64),
                    (v_edge(x_idx + 1, y_idx), 1.0_f64),
                    (h_edge(x_idx, y_idx + 1), -1.0_f64),
                    (v_edge(x_idx, y_idx), -1.0_f64),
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
        let k_real = curl.transpose().matmul(&curl).expect("C^T C");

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

        let cg = curl.matmul(&g_mat).expect("C * G");
        assert!(
            cg.values().iter().all(|v| v.abs() < 1e-14),
            "quotient gradient must lie in ker(curl)"
        );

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
        let (a_mat, g_mat, rhs) = synthetic_edge_curl_curl_system(6, 6, 1.0e-4);
        let x_direct = direct::solve(&a_mat, &rhs).expect("direct reference");

        let precond_add = SubspaceCorrection::from_real_prolongation(
            &a_mat,
            &g_mat,
            SubspaceCorrectionOptions::default(),
        )
        .expect("additive precond");
        assert!(precond_add.coarse_dim() > 0);

        let gmres_opts = GmresOptions {
            rtol: 1.0e-10,
            atol: 0.0,
            restart: 40,
            maxiter: 200,
            side: PreconditionSide::Right,
        };
        let out_add = gmres_solve(&a_mat, &rhs, None, Some(&precond_add), gmres_opts)
            .expect("additive gmres");
        let out_unprecond = gmres_solve(&a_mat, &rhs, None, None, gmres_opts);

        // Left-preconditioned complex GMRES also reaches the same direct solution.
        let out_left = gmres_solve(
            &a_mat,
            &rhs,
            None,
            Some(&precond_add),
            GmresOptions {
                side: PreconditionSide::Left,
                ..gmres_opts
            },
        )
        .expect("left-preconditioned complex gmres");
        let err_left: Vec<c64> = out_left
            .x
            .iter()
            .zip(&x_direct)
            .map(|(&a, &b)| a - b)
            .collect();
        assert!(
            complex_norm2(&err_left) / complex_norm2(&x_direct) < 1.0e-8,
            "left-preconditioned complex GMRES missed direct solution"
        );

        let err_add: Vec<c64> = out_add
            .x
            .iter()
            .zip(&x_direct)
            .map(|(&a, &b)| a - b)
            .collect();
        let rel_err_add = complex_norm2(&err_add) / complex_norm2(&x_direct);
        assert!(
            rel_err_add < 1.0e-8,
            "additive solution relative error {rel_err_add:.3e} too large"
        );

        if let Ok(plain) = out_unprecond {
            assert!(
                out_add.iterations < plain.iterations,
                "gradient correction ({}) should beat unpreconditioned GMRES ({})",
                out_add.iterations,
                plain.iterations
            );
        }

        // One-sided Multiplicative + SGS and SymmetricMultiplicative + SGS both match direct LU.
        for composition in [
            CorrectionComposition::Multiplicative,
            CorrectionComposition::SymmetricMultiplicative,
        ] {
            let precond = SubspaceCorrection::from_real_prolongation(
                &a_mat,
                &g_mat,
                SubspaceCorrectionOptions {
                    adjoint: AdjointKind::Transpose,
                    composition,
                    smoother: SmootherKind::SymmetricGaussSeidel,
                },
            )
            .expect("multiplicative precond");
            let out = gmres_solve(&a_mat, &rhs, None, Some(&precond), gmres_opts)
                .expect("multiplicative gmres");
            let err: Vec<c64> = out.x.iter().zip(&x_direct).map(|(&a, &b)| a - b).collect();
            let rel_err = complex_norm2(&err) / complex_norm2(&x_direct);
            assert!(
                rel_err < 1.0e-8,
                "{composition:?} solution relative error {rel_err:.3e} too large"
            );
            assert!(
                out.iterations <= out_add.iterations,
                "{composition:?} ({}) should be at least as sharp as Jacobi additive ({})",
                out.iterations,
                out_add.iterations
            );
        }
    }

    #[test]
    fn additive_and_symmetric_multiplicative_are_symmetric_and_drive_pcg() {
        // Real SPD curl-curl-like graph system: K_real + eps * I on a 5x5 grid with quotient grad G.
        let (a_c, g_mat, _) = synthetic_edge_curl_curl_system(5, 5, 1.0e-3);
        let n = a_c.shape().0;
        // Extract SPD real part: K + (omega * sigma) * I (replacing i*omega*sigma by real omega*sigma).
        let mut coo = Coo::with_capacity(n, n, a_c.nnz());
        for row in 0..n {
            #[allow(clippy::cast_possible_truncation)]
            let r_u32 = row as u32;
            for p in a_c.indptr()[row] as usize..a_c.indptr()[row + 1] as usize {
                let v = a_c.values()[p];
                coo.push_unchecked(r_u32, a_c.indices()[p], v.re + v.im);
            }
        }
        let a_spd = coo.to_csr().expect("spd csr");
        assert!(a_spd.is_symmetric(1e-14));

        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.41).sin()).collect();
        #[allow(clippy::cast_precision_loss)]
        let y: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.73).cos()).collect();
        let reference = direct::solve(&a_spd, &x).expect("direct spd");
        let ref_norm = real_dot(&reference, &reference).sqrt();
        let plain_cg = Method::Cg.solve_with_operator(&a_spd, &x, None, None);

        // Both Additive and SymmetricMultiplicative satisfy <M^-1 x, y> == <x, M^-1 y> and drive PCG.
        for (composition, smoother) in [
            (CorrectionComposition::Additive, SmootherKind::Jacobi),
            (
                CorrectionComposition::Additive,
                SmootherKind::SymmetricGaussSeidel,
            ),
            (
                CorrectionComposition::SymmetricMultiplicative,
                SmootherKind::SymmetricGaussSeidel,
            ),
        ] {
            let precond = SubspaceCorrection::new(
                &a_spd,
                &g_mat,
                SubspaceCorrectionOptions {
                    adjoint: AdjointKind::Transpose,
                    composition,
                    smoother,
                },
            )
            .expect("spd precond");
            let mx = precond.apply(&x).expect("M^-1 x");
            let my = precond.apply(&y).expect("M^-1 y");
            let lhs = real_dot(&mx, &y);
            let rhs = real_dot(&x, &my);
            assert!(
                (lhs - rhs).abs() <= 1e-11 * lhs.abs().max(1.0),
                "{composition:?}/{smoother:?} not symmetric: {lhs} vs {rhs}"
            );

            let out = Method::Cg
                .solve_with_operator(&a_spd, &x, None, Some(&precond))
                .expect("PCG with symmetric subspace correction");
            let err_vec: Vec<f64> = out.x.iter().zip(&reference).map(|(a, b)| a - b).collect();
            let rel_err = real_dot(&err_vec, &err_vec).sqrt() / ref_norm;
            assert!(
                rel_err < 1e-7,
                "PCG {composition:?}/{smoother:?} relative error {rel_err:.3e}"
            );
            if let Ok(ref plain) = plain_cg {
                assert!(
                    out.iterations < plain.iterations,
                    "PCG {composition:?}/{smoother:?} ({}) should beat unpreconditioned CG ({})",
                    out.iterations,
                    plain.iterations
                );
            }
        }

        // Verify the one-sided Multiplicative form is genuinely non-symmetric.
        let one_sided = SubspaceCorrection::new(
            &a_spd,
            &g_mat,
            SubspaceCorrectionOptions {
                adjoint: AdjointKind::Transpose,
                composition: CorrectionComposition::Multiplicative,
                smoother: SmootherKind::SymmetricGaussSeidel,
            },
        )
        .expect("one-sided");
        let lhs = real_dot(&one_sided.apply(&x).expect("mx"), &y);
        let rhs = real_dot(&x, &one_sided.apply(&y).expect("my"));
        assert!(
            (lhs - rhs).abs() > 1e-6 * lhs.abs().max(1.0),
            "one-sided Multiplicative should be non-symmetric: {lhs} vs {rhs}"
        );
    }

    #[test]
    fn quotient_gradient_matches_closed_form_with_pinned_edges_and_nodes() {
        // Two connected components over 6 nodes:
        // Component 1 (nodes 0..4):
        //   e0 = (0, 1) pinned edge -> merges {0, 1} into class 0
        //   e1 = (1, 2) free -> class 0 -> class 2
        //   e2 = (2, 3) free -> class 2 -> class 3
        //   pinned_nodes = [3] -> grounds class 3!
        //   So free classes in comp 1 are class 0 (col 0) and class 2 (col 1).
        // Component 2 (nodes 4..6):
        //   e3 = (4, 5) free, no pinned node -> auto-grounds lowest class 4; class 5 is free (col 2).
        //
        // Expected 4 x 3 quotient gradient G:
        //   row 0 (e0 = (0, 1), merged):          [ 0,  0,  0]
        //   row 1 (e1 = (1, 2), col 0 -> col 1):  [-1, +1,  0]
        //   row 2 (e2 = (2, 3), col 1 -> ground): [ 0, -1,  0]
        //   row 3 (e3 = (4, 5), ground -> col 2): [ 0,  0, +1]
        let edges = [(0, 1), (1, 2), (2, 3), (4, 5)];
        let g = quotient_gradient(6, &edges, &[0], &[3]).expect("quotient gradient");
        assert_eq!(g.shape(), (4, 3));
        assert!(g.check_invariants());
        let g_phi = g.matvec(&[10.0, 3.0, -7.0]).expect("G * phi");
        assert_eq!(g_phi, vec![0.0, -7.0, -3.0, -7.0]);
    }

    #[test]
    fn real_subspace_correction_and_validation_guards() {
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

        // Subnormal diagonal whose reciprocal overflows reports TinyDiagonal, not ZeroDiagonal.
        let tiny = f64::from_bits(1);
        let a_tiny = Coo::from_triplets(2, 2, vec![0, 1], vec![0, 1], vec![tiny, 4.0])
            .expect("coo")
            .to_csr()
            .expect("csr");
        assert!(matches!(
            SubspaceCorrection::new(&a_tiny, &g, SubspaceCorrectionOptions::default()),
            Err(SubspaceCorrectionError::TinyDiagonal { row: 0, modulus }) if (modulus - tiny).abs() <= f64::EPSILON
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
