//! The sparse matrix, as a type BOTH sides own — the keystone of the data-ownership ruling.
//!
//! The ruling of 2026-09-03 is that Rust owns the data structures rather than marshaling numpy across
//! the FFI on every call. For the solve path that decision reduces almost entirely to this
//! file: an assembly produces a sparse operator, a nonlinear iteration re-produces it every
//! step, and a linear solve consumes it. If that operator is a numpy object, every one of
//! those steps pays a conversion; if it is owned here, the whole loop runs without crossing
//! the boundary at all.
//!
//! It lives in the numerics crate, the leaf every layer above may depend on: the solvers consume
//! it and the assemblers produce it, so the engine that solves it owns it.
//!
//! # Why COO and CSR, and not one of them
//!
//! They answer different questions and the Python already uses both. Assembly is a stream of
//! `(row, col, value)` contributions with duplicates — that is COO, and it is the only format
//! in which "add another element's contribution" is O(1). Solving wants each row's entries
//! contiguous and its columns sorted — that is CSR. So [`Coo`] is the write format, [`Csr`] the
//! read format, and [`Coo::to_csr`] is the one place duplicates are summed.
//!
//! Summing duplicates rather than overwriting them is not a detail: an FE assembly relies on
//! it (a node shared by k elements contributes k times and the entries must ADD), while a
//! boundary-condition pass relies on the opposite. `scipy.sparse.coo_matrix.tocsr()` sums, so
//! the port sums, and the Dirichlet path gets its own explicit row-clearing operation instead
//! of leaning on a format's implicit behavior.

use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// The complex scalar a [`Coo`] / [`Csr`] may hold beside `f64` -- `faer`'s own, so a factorization
/// consumes the values without a conversion.
pub use faer::c64;

pub mod pattern;

/// What a sparse entry may be: `f64` or [`c64`].
///
/// ONE matrix type serves both scalar types, so assembly, compression, the product and the direct solve
/// exist once; only the handful of scalar-specific facts below differ.
pub trait Scalar:
    faer::traits::ComplexField
    + Copy
    + PartialEq
    + fmt::Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// Whether the transpose of a matrix over this scalar type IS its adjoint. True for `f64`, false for
    /// [`c64`]: a complex-symmetric matrix (`A = A^T`) is not Hermitian, so a symmetric pattern
    /// with symmetric values never qualifies it for an `L L^H` factorization.
    const TRANSPOSE_IS_ADJOINT: bool;
    /// `|self|`.
    fn modulus(self) -> f64;
    /// A real number embedded in this scalar type.
    fn from_real(value: f64) -> Self;
    /// `self` times a real number.
    #[must_use]
    fn scale(self, by: f64) -> Self;
    /// No component is a NaN or an infinity.
    fn is_finite(self) -> bool;
    /// Bitwise equality of every component -- the exact-symmetry test of a factorization.
    fn same_bits(self, other: Self) -> bool;
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TRANSPOSE_IS_ADJOINT: bool = true;
    fn modulus(self) -> f64 {
        self.abs()
    }
    fn from_real(value: f64) -> Self {
        value
    }
    fn scale(self, by: f64) -> Self {
        self * by
    }
    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }
    fn same_bits(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Scalar for c64 {
    const ZERO: Self = Self::new(0.0, 0.0);
    const ONE: Self = Self::new(1.0, 0.0);
    const TRANSPOSE_IS_ADJOINT: bool = false;
    fn modulus(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn from_real(value: f64) -> Self {
        Self::new(value, 0.0)
    }
    fn scale(self, by: f64) -> Self {
        Self::new(self.re * by, self.im * by)
    }
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn same_bits(self, other: Self) -> bool {
        self.re.same_bits(other.re) && self.im.same_bits(other.im)
    }
}

/// Every way a sparse matrix can be refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseError {
    /// The three COO arrays do not have the same length.
    RaggedTriplets {
        rows: usize,
        cols: usize,
        values: usize,
    },
    /// An index outside the declared shape.
    IndexOutOfBounds {
        row: usize,
        col: usize,
        n_rows: usize,
        n_cols: usize,
    },
    /// An operation that needs a square matrix got a rectangular one.
    NotSquare { n_rows: usize, n_cols: usize },
    /// A vector whose length contradicts the matrix shape.
    ShapeMismatch { expected: usize, got: usize },
    /// One index pinned to two different values by two Dirichlet groups.
    ConflictingPin { index: usize },
}

impl fmt::Display for SparseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RaggedTriplets { rows, cols, values } => write!(
                f,
                "COO triplets must be the same length; got rows={rows}, cols={cols}, values={values}"
            ),
            Self::IndexOutOfBounds {
                row,
                col,
                n_rows,
                n_cols,
            } => write!(
                f,
                "triplet ({row}, {col}) is outside the declared {n_rows}x{n_cols} shape. The \
                 shape is DECLARED rather than inferred from the maximum index, so an assembly \
                 that writes past the end is a refusal instead of a silently grown matrix."
            ),
            Self::NotSquare { n_rows, n_cols } => {
                write!(f, "expected a square matrix; got {n_rows}x{n_cols}")
            }
            Self::ShapeMismatch { expected, got } => {
                write!(f, "expected a vector of length {expected}; got {got}")
            }
            Self::ConflictingPin { index } => write!(
                f,
                "index {index} is pinned to two different values; prescribe each pinned index once"
            ),
        }
    }
}

impl std::error::Error for SparseError {}

/// Coordinate-format sparse matrix — the ASSEMBLY format.
///
/// Duplicate `(row, col)` entries are allowed and are SUMMED when converted to [`Csr`]. That
/// is what makes it the assembly format: an element kernel pushes its contributions without
/// knowing which other elements share the node.
///
/// The shape is DECLARED at construction, never inferred from the maximum index. An inferred
/// shape silently shrinks when the last row happens to be empty — which for an FE operator is
/// exactly the case where a boundary node was constrained away.
#[derive(Debug, Clone, PartialEq)]
pub struct Coo<T = f64> {
    n_rows: usize,
    n_cols: usize,
    rows: Vec<u32>,
    cols: Vec<u32>,
    values: Vec<T>,
}

impl<T: Scalar> Coo<T> {
    /// An empty matrix of the declared shape, ready to accumulate.
    #[must_use]
    pub const fn new(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            rows: Vec::new(),
            cols: Vec::new(),
            values: Vec::new(),
        }
    }

    /// An empty matrix with room for `capacity` triplets — the assembly's own estimate.
    #[must_use]
    pub fn with_capacity(n_rows: usize, n_cols: usize, capacity: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            rows: Vec::with_capacity(capacity),
            cols: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    /// Build from existing triplet arrays, as they arrive from a numpy `coo_matrix`.
    ///
    /// # Errors
    /// [`SparseError::RaggedTriplets`] or [`SparseError::IndexOutOfBounds`].
    pub fn from_triplets(
        n_rows: usize,
        n_cols: usize,
        rows: Vec<u32>,
        cols: Vec<u32>,
        values: Vec<T>,
    ) -> Result<Self, SparseError> {
        if rows.len() != cols.len() || rows.len() != values.len() {
            return Err(SparseError::RaggedTriplets {
                rows: rows.len(),
                cols: cols.len(),
                values: values.len(),
            });
        }
        for (&r, &c) in rows.iter().zip(&cols) {
            if r as usize >= n_rows || c as usize >= n_cols {
                return Err(SparseError::IndexOutOfBounds {
                    row: r as usize,
                    col: c as usize,
                    n_rows,
                    n_cols,
                });
            }
        }
        Ok(Self {
            n_rows,
            n_cols,
            rows,
            cols,
            values,
        })
    }

    /// Accumulate one contribution. Unchecked on purpose — see [`Coo::push`] for the checked
    /// form. This is the innermost line of an element-assembly loop and a bounds check per
    /// triplet is the cost the whole data-ownership ruling exists to remove; the shape is verified once,
    /// in [`Coo::to_csr`], where an out-of-range index still cannot escape.
    pub fn push_unchecked(&mut self, row: u32, col: u32, value: T) {
        self.rows.push(row);
        self.cols.push(col);
        self.values.push(value);
    }

    /// Accumulate one contribution, checking it against the declared shape.
    ///
    /// # Errors
    /// [`SparseError::IndexOutOfBounds`].
    pub fn push(&mut self, row: u32, col: u32, value: T) -> Result<(), SparseError> {
        if row as usize >= self.n_rows || col as usize >= self.n_cols {
            return Err(SparseError::IndexOutOfBounds {
                row: row as usize,
                col: col as usize,
                n_rows: self.n_rows,
                n_cols: self.n_cols,
            });
        }
        self.push_unchecked(row, col, value);
        Ok(())
    }

    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.n_rows, self.n_cols)
    }

    /// Number of stored triplets, duplicates included.
    #[must_use]
    pub fn nnz_stored(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Compress to [`Csr`], SUMMING duplicate `(row, col)` entries.
    ///
    /// Summing is what `scipy.sparse.coo_matrix.tocsr()` does and what an FE assembly needs: a
    /// node shared by `k` elements contributes `k` times and the entries must add. A format
    /// that overwrote instead would silently keep whichever element happened to be last.
    ///
    /// Exact zeros produced by cancellation are KEPT rather than dropped. Dropping them would
    /// make the sparsity pattern depend on the numbers in it, so two assemblies of the same
    /// mesh could produce structurally different matrices — and a factorization cached on the
    /// pattern would then be silently invalid.
    ///
    /// # Errors
    /// [`SparseError::IndexOutOfBounds`] for a triplet pushed through
    /// [`Coo::push_unchecked`] that lies outside the declared shape.
    ///
    /// # Panics
    /// If the compressed matrix holds more than `u32::MAX` entries.
    pub fn to_csr(&self) -> Result<Csr<T>, SparseError> {
        for (&r, &c) in self.rows.iter().zip(&self.cols) {
            if r as usize >= self.n_rows || c as usize >= self.n_cols {
                return Err(SparseError::IndexOutOfBounds {
                    row: r as usize,
                    col: c as usize,
                    n_rows: self.n_rows,
                    n_cols: self.n_cols,
                });
            }
        }
        // Counting sort by row: O(nnz), and it is what makes this cheap enough to run every
        // nonlinear iteration rather than once.
        let mut counts = vec![0usize; self.n_rows + 1];
        for &r in &self.rows {
            counts[r as usize + 1] += 1;
        }
        for i in 0..self.n_rows {
            counts[i + 1] += counts[i];
        }
        let mut cursor = counts.clone();
        let nnz = self.values.len();
        let mut cols = vec![0u32; nnz];
        let mut vals = vec![T::ZERO; nnz];
        for i in 0..nnz {
            let slot = &mut cursor[self.rows[i] as usize];
            cols[*slot] = self.cols[i];
            vals[*slot] = self.values[i];
            *slot += 1;
        }
        // Sort each row by column and coalesce duplicates in place.
        let mut out_indptr = Vec::with_capacity(self.n_rows + 1);
        let mut out_cols = Vec::with_capacity(nnz);
        let mut out_vals = Vec::with_capacity(nnz);
        out_indptr.push(0u32);
        let mut scratch: Vec<(u32, T)> = Vec::new();
        for r in 0..self.n_rows {
            let (lo, hi) = (counts[r], counts[r + 1]);
            scratch.clear();
            scratch.extend((lo..hi).map(|i| (cols[i], vals[i])));
            scratch.sort_by_key(|&(c, _)| c);
            let mut i = 0;
            while i < scratch.len() {
                let col = scratch[i].0;
                let mut acc = T::ZERO;
                while i < scratch.len() && scratch[i].0 == col {
                    acc += scratch[i].1;
                    i += 1;
                }
                out_cols.push(col);
                out_vals.push(acc);
            }
            out_indptr.push(u32::try_from(out_cols.len()).expect("a CSR index fits u32"));
        }
        Ok(Csr {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            indptr: out_indptr,
            indices: out_cols,
            values: out_vals,
        })
    }
}

/// Compressed-sparse-row matrix — the SOLVE format.
///
/// Row `i` occupies `indices[indptr[i]..indptr[i+1]]`, columns ASCENDING and unique. Those two
/// invariants are established by [`Coo::to_csr`] and are what let a solve walk a row without
/// searching; [`Csr::check_invariants`] states them as something checkable rather than as a
/// comment, because every operation below assumes them.
#[derive(Debug, Clone, PartialEq)]
pub struct Csr<T = f64> {
    n_rows: usize,
    n_cols: usize,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    values: Vec<T>,
}

impl<T: Scalar> Csr<T> {
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.n_rows, self.n_cols)
    }

    /// The transpose `Aᵀ`, in `O(nnz + n_cols)` by a counting sort on columns.
    ///
    /// Walking the rows in ascending order and scattering each entry into its column's slot keeps
    /// every output row's columns ascending and unique, so the result satisfies
    /// [`Csr::check_invariants`] by construction -- the adjoint of a solve (`Aᵀ λ = w`) needs no
    /// caller-side copy through a [`Coo`].
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut indptr = vec![0_u32; self.n_cols + 1];
        for &col in &self.indices {
            indptr[col as usize + 1] += 1;
        }
        for i in 0..self.n_cols {
            indptr[i + 1] += indptr[i];
        }
        let mut next: Vec<u32> = indptr[..self.n_cols].to_vec();
        let mut indices = vec![0_u32; self.indices.len()];
        let mut values = self.values.clone();
        for row in 0..self.n_rows {
            let span = self.indptr[row] as usize..self.indptr[row + 1] as usize;
            for (&col, &value) in self.indices[span.clone()].iter().zip(&self.values[span]) {
                let slot = next[col as usize] as usize;
                // Row indices fit u32: the CSR invariant bounds n_rows by the u32 indptr.
                #[allow(clippy::cast_possible_truncation)]
                let row_index = row as u32;
                indices[slot] = row_index;
                values[slot] = value;
                next[col as usize] += 1;
            }
        }
        Self {
            n_rows: self.n_cols,
            n_cols: self.n_rows,
            indptr,
            indices,
            values,
        }
    }

    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn indptr(&self) -> &[u32] {
        &self.indptr
    }

    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Mutable access to the values, with the pattern held fixed.
    ///
    /// This is the whole point of separating pattern from values: a nonlinear iteration
    /// re-assembles the SAME sparsity with new numbers every step, and a solver that cached a
    /// symbolic factorization on the pattern stays valid across that update. Handing out the
    /// values alone makes "the pattern did not change" a property of the API rather than a
    /// promise in a docstring.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Construct a [`Csr`] from pre-validated canonical CSR buffers (columns strictly ascending
    /// and unique per row).
    pub(crate) fn from_raw_parts(
        n_rows: usize,
        n_cols: usize,
        indptr: Vec<u32>,
        indices: Vec<u32>,
        values: Vec<T>,
    ) -> Self {
        Self {
            n_rows,
            n_cols,
            indptr,
            indices,
            values,
        }
    }

    /// Sparse matrix-matrix product `C = self * other` in canonical sorted CSR format (Gustavson).
    ///
    /// Columns in each output row are strictly ascending and unique. Structural entries produced
    /// by cancellation are kept in the pattern, matching [`Coo::to_csr`].
    ///
    /// # Errors
    /// [`SparseError::ShapeMismatch`] when `self.n_cols != other.n_rows`.
    pub fn matmul(&self, other: &Self) -> Result<Self, SparseError> {
        let (m, k_a) = self.shape();
        let (k_b, n) = other.shape();
        if k_a != k_b {
            return Err(SparseError::ShapeMismatch {
                expected: k_a,
                got: k_b,
            });
        }
        let mut indptr = Vec::with_capacity(m + 1);
        indptr.push(0u32);
        let mut indices = Vec::with_capacity(self.nnz().max(other.nnz()));
        let mut values = Vec::with_capacity(self.nnz().max(other.nnz()));
        let mut acc = vec![T::ZERO; n];
        let mut seen = vec![usize::MAX; n];
        let mut touched: Vec<u32> = Vec::new();
        for row in 0..m {
            touched.clear();
            let (a_lo, a_hi) = (self.indptr[row] as usize, self.indptr[row + 1] as usize);
            for p in a_lo..a_hi {
                let mid = self.indices[p] as usize;
                let av = self.values[p];
                let (b_lo, b_hi) = (other.indptr[mid] as usize, other.indptr[mid + 1] as usize);
                for q in b_lo..b_hi {
                    let col_u32 = other.indices[q];
                    let col = col_u32 as usize;
                    if seen[col] != row {
                        seen[col] = row;
                        acc[col] = T::ZERO;
                        touched.push(col_u32);
                    }
                    acc[col] += av * other.values[q];
                }
            }
            touched.sort_unstable();
            for &col_u32 in &touched {
                indices.push(col_u32);
                values.push(acc[col_u32 as usize]);
            }
            #[allow(clippy::cast_possible_truncation)]
            indptr.push(indices.len() as u32);
        }
        Ok(Self {
            n_rows: m,
            n_cols: n,
            indptr,
            indices,
            values,
        })
    }

    /// `y = A x`.
    ///
    /// # Errors
    /// [`SparseError::ShapeMismatch`] when `x` is not `n_cols` long.
    pub fn matvec(&self, x: &[T]) -> Result<Vec<T>, SparseError> {
        if x.len() != self.n_cols {
            return Err(SparseError::ShapeMismatch {
                expected: self.n_cols,
                got: x.len(),
            });
        }
        let mut y = vec![T::ZERO; self.n_rows];
        for (r, y_r) in y.iter_mut().enumerate() {
            let (lo, hi) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
            let mut acc = T::ZERO;
            for i in lo..hi {
                acc += self.values[i] * x[self.indices[i] as usize];
            }
            *y_r = acc;
        }
        Ok(y)
    }

    /// The main diagonal, with a structural absence read as zero.
    ///
    /// A Jacobi preconditioner wants this, and it wants the absence to be a zero rather than a
    /// panic — a row with no diagonal entry is a real (singular) matrix, and diagnosing it is
    /// the solver's job, not this accessor's.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`].
    pub fn diagonal(&self) -> Result<Vec<T>, SparseError> {
        if self.n_rows != self.n_cols {
            return Err(SparseError::NotSquare {
                n_rows: self.n_rows,
                n_cols: self.n_cols,
            });
        }
        let mut d = vec![T::ZERO; self.n_rows];
        for (r, d_r) in d.iter_mut().enumerate() {
            let (lo, hi) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
            // Columns ascend, so a binary search is honest here.
            if let Some(k) = u32::try_from(r)
                .ok()
                .and_then(|r| self.indices[lo..hi].binary_search(&r).ok())
            {
                *d_r = self.values[lo + k];
            }
        }
        Ok(d)
    }

    /// `A + shift * sum_{i in unknowns} e_i e_i^T`: `shift` added to the diagonal entry of every
    /// listed row, a structurally absent diagonal entry inserted (a repeated index adds twice).
    ///
    /// The tangent half of a diagonal regularization such as gmin stepping
    /// ([`crate::nonlinear::GminSteppingStrategy`]): an MNA row with no diagonal entry (a
    /// voltage-source branch current) is exactly the row the shunt must reach, so the pattern may
    /// grow rather than the row be skipped.
    ///
    /// # Errors
    /// [`SparseError::NotSquare`]; [`SparseError::IndexOutOfBounds`] for an index past the shape.
    ///
    /// # Panics
    /// If the result holds more than `u32::MAX` entries.
    pub fn with_diagonal_added(&self, unknowns: &[usize], shift: T) -> Result<Self, SparseError> {
        if self.n_rows != self.n_cols {
            return Err(SparseError::NotSquare {
                n_rows: self.n_rows,
                n_cols: self.n_cols,
            });
        }
        let mut coo = Coo::with_capacity(self.n_rows, self.n_cols, self.nnz() + unknowns.len());
        for r in 0..self.n_rows {
            let span = self.indptr[r] as usize..self.indptr[r + 1] as usize;
            // Rows fit u32: the CSR invariant bounds n_rows by the u32 indptr.
            #[allow(clippy::cast_possible_truncation)]
            let row = r as u32;
            for (&col, &value) in self.indices[span.clone()].iter().zip(&self.values[span]) {
                coo.push_unchecked(row, col, value);
            }
        }
        for &i in unknowns {
            let index = u32::try_from(i).ok().filter(|_| i < self.n_rows).ok_or(
                SparseError::IndexOutOfBounds {
                    row: i,
                    col: i,
                    n_rows: self.n_rows,
                    n_cols: self.n_cols,
                },
            )?;
            coo.push_unchecked(index, index, shift);
        }
        coo.to_csr()
    }

    /// Is the matrix structurally AND numerically symmetric (`A = A^T`, never the adjoint) to `tol`?
    ///
    /// The linear registry tags `cg`/`minres` as assuming a symmetric operator, and the Python
    /// benchmark harness reads that tag to skip them on a non-symmetric Jacobian. The tag says
    /// what a SOLVER assumes; this says what a MATRIX is, and the two are worth being able to
    /// compare — a symmetric-only solver silently run on an asymmetric operator converges to
    /// the wrong answer rather than failing.
    #[must_use]
    pub fn is_symmetric(&self, tol: f64) -> bool {
        if self.n_rows != self.n_cols {
            return false;
        }
        for r in 0..self.n_rows {
            let (lo, hi) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
            for i in lo..hi {
                let c = self.indices[i] as usize;
                let (clo, chi) = (self.indptr[c] as usize, self.indptr[c + 1] as usize);
                let mirror = u32::try_from(r)
                    .ok()
                    .and_then(|r| self.indices[clo..chi].binary_search(&r).ok())
                    .map_or(T::ZERO, |k| self.values[clo + k]);
                if (self.values[i] - mirror).modulus() > tol * self.values[i].modulus().max(1.0) {
                    return false;
                }
            }
        }
        true
    }

    /// Check the two invariants every operation here assumes: `indptr` is non-decreasing and
    /// ends at `nnz`, and each row's columns ascend strictly and stay in range.
    ///
    /// Not called on the hot path. It exists so a test — or a future FFI constructor taking
    /// borrowed numpy CSR arrays, which is where these invariants can genuinely be violated —
    /// can ASK, instead of the assumption living only in this doc comment.
    #[must_use]
    pub fn check_invariants(&self) -> bool {
        if self.indptr.len() != self.n_rows + 1 || self.indptr[0] != 0 {
            return false;
        }
        if *self.indptr.last().unwrap_or(&0) as usize != self.values.len() {
            return false;
        }
        if self.indices.len() != self.values.len() {
            return false;
        }
        for r in 0..self.n_rows {
            let (lo, hi) = (self.indptr[r] as usize, self.indptr[r + 1] as usize);
            if lo > hi || hi > self.indices.len() {
                return false;
            }
            for i in lo..hi {
                if self.indices[i] as usize >= self.n_cols {
                    return false;
                }
                if i > lo && self.indices[i] <= self.indices[i - 1] {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 3x3 the doc examples use: a symmetric tridiagonal with one duplicate contribution.
    fn tri() -> Coo {
        let mut a = Coo::new(3, 3);
        for (r, c, v) in [
            (0, 0, 2.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 1.0),
            (1, 1, 1.0), // the duplicate: two elements contributing to one node
            (1, 2, -1.0),
            (2, 1, -1.0),
            (2, 2, 2.0),
        ] {
            a.push(r, c, v).unwrap();
        }
        a
    }

    #[test]
    fn duplicates_are_summed_not_overwritten() {
        // The FE assembly's load-bearing property: a node shared by k elements adds k times.
        let csr = tri().to_csr().unwrap();
        let d = csr.diagonal().unwrap();
        assert_eq!(d, vec![2.0, 2.0, 2.0], "the two 1.0 contributions must ADD");
    }

    #[test]
    fn a_diagonal_shift_reaches_listed_rows_only_and_inserts_an_absent_entry() {
        // Row 1 of this 3x3 carries no diagonal entry: the shift must insert it, not skip it.
        let a = Coo::from_triplets(
            3,
            3,
            vec![0, 1, 2, 2],
            vec![0, 2, 1, 2],
            vec![4.0, 1.0, 1.0, 5.0],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let shifted = a.with_diagonal_added(&[0, 1], 0.5).unwrap();
        assert!(shifted.check_invariants());
        assert_eq!(shifted.diagonal().unwrap(), vec![4.5, 0.5, 5.0]);
        assert_eq!(shifted.nnz(), a.nnz() + 1);
        assert_eq!(
            shifted.matvec(&[1.0, 1.0, 1.0]).unwrap(),
            vec![4.5, 1.5, 6.0]
        );
        assert!(matches!(
            a.with_diagonal_added(&[3], 1.0),
            Err(SparseError::IndexOutOfBounds { row: 3, .. })
        ));
    }

    #[test]
    fn the_csr_invariants_hold_after_compression() {
        let csr = tri().to_csr().unwrap();
        assert!(csr.check_invariants());
        assert_eq!(csr.nnz(), 7); // 8 triplets, one duplicate pair coalesced
    }

    #[test]
    fn matvec_agrees_with_the_dense_product() {
        let csr = tri().to_csr().unwrap();
        let x = [1.0, 2.0, 3.0];
        // dense: [2*1 - 1*2, -1*1 + 2*2 - 1*3, -1*2 + 2*3] = [0, 0, 4]
        assert_eq!(csr.matvec(&x).unwrap(), vec![0.0, 0.0, 4.0]);
    }

    #[test]
    fn matvec_refuses_a_vector_of_the_wrong_length() {
        let csr = tri().to_csr().unwrap();
        assert!(matches!(
            csr.matvec(&[1.0, 2.0]).unwrap_err(),
            SparseError::ShapeMismatch { .. }
        ));
    }

    #[test]
    fn an_index_outside_the_declared_shape_is_refused() {
        let mut a = Coo::new(2, 2);
        assert!(matches!(
            a.push(2, 0, 1.0).unwrap_err(),
            SparseError::IndexOutOfBounds { .. }
        ));
        // ...and the unchecked path still cannot escape: to_csr re-checks.
        a.push_unchecked(9, 9, 1.0);
        assert!(matches!(
            a.to_csr().unwrap_err(),
            SparseError::IndexOutOfBounds { .. }
        ));
    }

    #[test]
    fn the_shape_is_declared_not_inferred_from_the_maximum_index() {
        // A 4x4 whose last row and column are structurally empty -- exactly the shape a
        // constrained-away boundary node produces. An inferred shape would silently return 2x2.
        let mut a = Coo::new(4, 4);
        a.push(0, 0, 1.0).unwrap();
        a.push(1, 1, 1.0).unwrap();
        let csr = a.to_csr().unwrap();
        assert_eq!(csr.shape(), (4, 4));
        assert_eq!(csr.diagonal().unwrap(), vec![1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_cancellation_zero_is_kept_so_the_pattern_is_a_function_of_the_mesh_alone() {
        let mut a = Coo::new(2, 2);
        a.push(0, 1, 1.0).unwrap();
        a.push(0, 1, -1.0).unwrap();
        let csr = a.to_csr().unwrap();
        assert_eq!(csr.nnz(), 1, "the cancelled entry stays in the pattern");
        assert_eq!(csr.values(), &[0.0]);
    }

    #[test]
    fn columns_come_out_ascending_whatever_order_they_went_in() {
        let mut a = Coo::new(1, 5);
        for c in [4u32, 0, 3, 1] {
            a.push(0, c, f64::from(c)).unwrap();
        }
        let csr = a.to_csr().unwrap();
        assert_eq!(csr.indices(), &[0, 1, 3, 4]);
        assert_eq!(csr.values(), &[0.0, 1.0, 3.0, 4.0]);
        assert!(csr.check_invariants());
    }

    #[test]
    fn symmetry_is_measured_not_assumed() {
        assert!(tri().to_csr().unwrap().is_symmetric(1e-12));
        let mut a = Coo::new(2, 2);
        a.push(0, 1, 1.0).unwrap();
        a.push(1, 0, 2.0).unwrap();
        assert!(!a.to_csr().unwrap().is_symmetric(1e-12));
    }

    #[test]
    fn a_diagonal_is_refused_on_a_rectangular_matrix() {
        let a = Coo::<f64>::new(2, 3);
        assert!(matches!(
            a.to_csr().unwrap().diagonal().unwrap_err(),
            SparseError::NotSquare { .. }
        ));
    }

    #[test]
    fn ragged_triplet_arrays_are_refused() {
        assert!(matches!(
            Coo::from_triplets(2, 2, vec![0], vec![0, 1], vec![1.0]).unwrap_err(),
            SparseError::RaggedTriplets { .. }
        ));
    }

    #[test]
    fn values_mut_updates_the_numbers_and_leaves_the_pattern_alone() {
        // The property a cached symbolic factorization depends on.
        let mut csr = tri().to_csr().unwrap();
        let pattern = (csr.indptr().to_vec(), csr.indices().to_vec());
        for v in csr.values_mut() {
            *v *= 3.0;
        }
        assert_eq!((csr.indptr().to_vec(), csr.indices().to_vec()), pattern);
        assert_eq!(csr.diagonal().unwrap(), vec![6.0, 6.0, 6.0]);
    }

    #[test]
    fn an_empty_matrix_compresses_to_empty_rows_rather_than_failing() {
        let csr = Coo::new(3, 3).to_csr().unwrap();
        assert!(csr.check_invariants());
        assert_eq!(csr.nnz(), 0);
        assert_eq!(csr.matvec(&[1.0, 1.0, 1.0]).unwrap(), vec![0.0; 3]);
    }

    #[test]
    fn complex_duplicates_are_summed_and_the_product_is_complex() {
        let z = c64::new;
        let mut a = Coo::new(2, 2);
        a.push(0, 0, z(1.0, 1.0)).unwrap();
        a.push(0, 0, z(0.5, -2.0)).unwrap();
        a.push(0, 1, z(0.0, 1.0)).unwrap();
        a.push(1, 1, z(2.0, 0.0)).unwrap();
        let csr = a.to_csr().unwrap();
        assert_eq!(csr.nnz(), 3);
        assert_eq!(csr.diagonal().unwrap(), vec![z(1.5, -1.0), z(2.0, 0.0)]);
        // [(1.5-1i)(1+1i) + (1i)(2), 2*2] = [2.5+0.5i + 2i, 4]
        assert_eq!(
            csr.matvec(&[z(1.0, 1.0), z(2.0, 0.0)]).unwrap(),
            vec![z(2.5, 2.5), z(4.0, 0.0)]
        );
    }

    #[test]
    fn complex_symmetry_is_the_transpose_never_the_adjoint() {
        let z = c64::new;
        let pair = |lower: c64| {
            let mut a = Coo::new(2, 2);
            a.push(0, 1, z(1.0, 2.0)).unwrap();
            a.push(1, 0, lower).unwrap();
            a.to_csr().unwrap()
        };
        assert!(
            pair(z(1.0, 2.0)).is_symmetric(1e-12),
            "A = A^T is symmetric"
        );
        assert!(!pair(z(1.0, -2.0)).is_symmetric(1e-12), "A = A^H is not");
    }

    #[test]
    fn matmul_matches_dense_product_for_real_and_complex_and_refuses_mismatch() {
        let a = tri().to_csr().unwrap();
        let b = Coo::from_triplets(
            3,
            2,
            vec![0, 1, 1, 2],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let c = a.matmul(&b).unwrap();
        assert!(c.check_invariants());
        assert_eq!(c.shape(), (3, 2));
        // A = [[2,-1,0],[-1,2,-1],[0,-1,2]], B = [[1,0],[2,-1],[0,3]]
        // C = [[0, 1], [3, -5], [-2, 7]]
        assert_eq!(c.matvec(&[1.0, 0.0]).unwrap(), vec![0.0, 3.0, -2.0]);
        assert_eq!(c.matvec(&[0.0, 1.0]).unwrap(), vec![1.0, -5.0, 7.0]);

        assert!(matches!(
            b.matmul(&a),
            Err(SparseError::ShapeMismatch {
                expected: 2,
                got: 3
            })
        ));

        let ac = Coo::from_triplets(
            2,
            2,
            vec![0, 0, 1],
            vec![0, 1, 1],
            vec![c64::new(1.0, 1.0), c64::new(0.0, 2.0), c64::new(3.0, -1.0)],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let bc = Coo::from_triplets(
            2,
            1,
            vec![0, 1],
            vec![0, 0],
            vec![c64::new(2.0, 0.0), c64::new(1.0, -1.0)],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let cc = ac.matmul(&bc).unwrap();
        assert!(cc.check_invariants());
        assert_eq!(
            cc.matvec(&[c64::ONE]).unwrap(),
            vec![c64::new(4.0, 4.0), c64::new(2.0, -4.0)]
        );
    }
}
