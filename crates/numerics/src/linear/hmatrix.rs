//! Hierarchical matrix (`H`-matrix) compression via geometric cluster trees and partially pivoted
//! Adaptive Cross Approximation (ACA; Bebendorf 2000).
//!
//! Compresses dense asymptotically smooth kernel matrices `A_{ij} = K(x_i, y_j)` (such as 2-D
//! logarithmic partial-inductance matrices and 3-D Coulomb/BEM operators) into a block partition:
//!
//! - Near-field (inadmissible) leaf blocks are stored exactly as dense submatrices.
//! - Far-field (admissible) blocks satisfying the strong geometric admissibility condition
//!   `min(diam(t), diam(s)) <= eta * dist(t, s)` are approximated in rank-`k` factored form `U V^T`
//!   using partially pivoted ACA to relative Frobenius tolerance `tolerance` (falling back to dense
//!   whenever the achieved rank yields no storage reduction or reaches `max_rank`).
//!
//! Matrix-vector products [`HMatrix::matvec`] and [`HMatrix::matvec_transpose`] permute inputs once
//! into cluster order, evaluate every leaf block directly, and unpermute the result back into the
//! caller's original index ordering.

use std::fmt;

/// Configuration for building an [`HMatrix`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HMatrixOptions {
    /// Maximum cluster cardinality at a cluster-tree leaf (`>= 1`).
    pub leaf_size: usize,
    /// Geometric strong admissibility parameter `eta >= 0`: a block `(t, s)` is admissible when
    /// `min(diam(t), diam(s)) <= eta * dist(t, s)` and `dist(t, s) > 0`. `0.0` forces exact dense
    /// storage for every block.
    pub admissibility: f64,
    /// Relative Frobenius stopping tolerance for partially pivoted ACA (`> 0`).
    pub tolerance: f64,
    /// Upper bound on the rank attempted by ACA before falling back to dense storage (`>= 1`).
    pub max_rank: usize,
}

impl Default for HMatrixOptions {
    fn default() -> Self {
        Self {
            leaf_size: 32,
            admissibility: 1.5,
            tolerance: 1e-8,
            max_rank: 64,
        }
    }
}

impl HMatrixOptions {
    fn validate(&self) -> Result<(), HMatrixError> {
        if self.leaf_size == 0 {
            return Err(HMatrixError::InvalidOption("leaf_size must be >= 1"));
        }
        if !self.admissibility.is_finite() || self.admissibility < 0.0 {
            return Err(HMatrixError::InvalidOption(
                "admissibility must be finite and >= 0",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(HMatrixError::InvalidOption(
                "tolerance must be finite and > 0",
            ));
        }
        if self.max_rank == 0 {
            return Err(HMatrixError::InvalidOption("max_rank must be >= 1"));
        }
        Ok(())
    }
}

/// Named refusal from building or applying an [`HMatrix`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HMatrixError {
    /// An invalid build parameter.
    InvalidOption(&'static str),
    /// Row or column point list is empty.
    EmptyPoints,
    /// A point coordinate is NaN or infinite.
    NonFinitePoint,
    /// A kernel entry evaluated to NaN or infinity.
    NonFiniteEntry {
        /// Original row index.
        row: usize,
        /// Original column index.
        col: usize,
    },
    /// Input vector length does not match matrix dimensions.
    DimensionMismatch {
        /// Expected vector length.
        expected: usize,
        /// Actual vector length.
        got: usize,
    },
}

impl fmt::Display for HMatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOption(msg) => write!(f, "hmatrix: invalid option: {msg}"),
            Self::EmptyPoints => write!(f, "hmatrix: point list must not be empty"),
            Self::NonFinitePoint => write!(f, "hmatrix: point coordinates must be finite"),
            Self::NonFiniteEntry { row, col } => {
                write!(f, "hmatrix: kernel entry ({row}, {col}) is not finite")
            }
            Self::DimensionMismatch { expected, got } => {
                write!(
                    f,
                    "hmatrix: expected vector of length {expected}, got {got}"
                )
            }
        }
    }
}

impl std::error::Error for HMatrixError {}

/// Storage and block-partition diagnostics for a built [`HMatrix`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HMatrixStats {
    /// Number of exact dense leaf blocks.
    pub dense_blocks: usize,
    /// Number of ACA low-rank leaf blocks.
    pub low_rank_blocks: usize,
    /// Largest rank among low-rank blocks (0 if all blocks are dense).
    pub max_rank: usize,
    /// Total scalar entries stored across all dense and low-rank leaves.
    pub stored_entries: usize,
    /// Equivalent full dense entry count `rows * cols`.
    pub dense_entries: usize,
    /// `stored_entries / dense_entries` (`< 1.0` indicates compression).
    pub compression_ratio: f64,
}

#[derive(Clone, Debug)]
struct ClusterNode<const D: usize> {
    start: usize,
    end: usize,
    bbox_min: [f64; D],
    bbox_max: [f64; D],
    diameter: f64,
    children: Option<(usize, usize)>,
}

impl<const D: usize> ClusterNode<D> {
    fn bbox_distance(&self, other: &Self) -> f64 {
        let mut sq = 0.0;
        for axis in 0..D {
            let gap = if self.bbox_max[axis] < other.bbox_min[axis] {
                other.bbox_min[axis] - self.bbox_max[axis]
            } else if other.bbox_max[axis] < self.bbox_min[axis] {
                self.bbox_min[axis] - other.bbox_max[axis]
            } else {
                0.0
            };
            sq += gap * gap;
        }
        sq.sqrt()
    }

    fn is_admissible(&self, other: &Self, eta: f64) -> bool {
        if eta <= 0.0 {
            return false;
        }
        let dist = self.bbox_distance(other);
        dist > 0.0 && self.diameter.min(other.diameter) <= eta * dist
    }
}

#[derive(Clone, Debug)]
enum BlockData {
    Dense {
        /// Row-major `rows x cols` entries in permuted cluster order.
        values: Vec<f64>,
    },
    LowRank {
        /// Rank `k`: `u` is column-major `k` vectors of length `rows`, `v` is `k` vectors of length `cols`.
        rank: usize,
        u: Vec<f64>,
        v: Vec<f64>,
    },
}

#[derive(Clone, Debug)]
struct LeafBlock {
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
    data: BlockData,
}

/// Hierarchical matrix with geometric cluster trees and ACA-compressed far-field blocks.
#[derive(Clone, Debug)]
pub struct HMatrix {
    rows: usize,
    cols: usize,
    row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    blocks: Vec<LeafBlock>,
}

impl HMatrix {
    /// Build a square hierarchical matrix over `points` using entry evaluator `kernel(i, j)`.
    ///
    /// # Errors
    /// [`HMatrixError`] if options are invalid, `points` is empty or non-finite, or `kernel`
    /// returns a non-finite value.
    pub fn build<const D: usize, K>(
        points: &[[f64; D]],
        options: HMatrixOptions,
        kernel: K,
    ) -> Result<Self, HMatrixError>
    where
        K: FnMut(usize, usize) -> f64,
    {
        Self::build_rectangular(points, points, options, kernel)
    }

    /// Build a rectangular hierarchical matrix between `row_points` and `col_points` using
    /// entry evaluator `kernel(row_index, col_index)` in the caller's original indices.
    ///
    /// # Errors
    /// [`HMatrixError`] if options are invalid, either point slice is empty or non-finite, or
    /// `kernel` returns a non-finite value.
    pub fn build_rectangular<const D: usize, K>(
        row_points: &[[f64; D]],
        col_points: &[[f64; D]],
        options: HMatrixOptions,
        mut kernel: K,
    ) -> Result<Self, HMatrixError>
    where
        K: FnMut(usize, usize) -> f64,
    {
        options.validate()?;
        if row_points.is_empty() || col_points.is_empty() {
            return Err(HMatrixError::EmptyPoints);
        }
        for p in row_points.iter().chain(col_points.iter()) {
            if p.iter().any(|c| !c.is_finite()) {
                return Err(HMatrixError::NonFinitePoint);
            }
        }

        let (row_perm, row_tree) = build_cluster_tree(row_points, options.leaf_size);
        let (col_perm, col_tree) = build_cluster_tree(col_points, options.leaf_size);

        let mut blocks = Vec::new();
        build_block_tree(
            0,
            0,
            &row_tree,
            &col_tree,
            &row_perm,
            &col_perm,
            options,
            &mut kernel,
            &mut blocks,
        )?;

        Ok(Self {
            rows: row_points.len(),
            cols: col_points.len(),
            row_perm,
            col_perm,
            blocks,
        })
    }

    /// Matrix dimensions `(rows, cols)`.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Multiply `y = H x` in the caller's original index ordering.
    ///
    /// # Errors
    /// [`HMatrixError::DimensionMismatch`] when `x.len() != self.cols`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, HMatrixError> {
        if x.len() != self.cols {
            return Err(HMatrixError::DimensionMismatch {
                expected: self.cols,
                got: x.len(),
            });
        }
        let xp: Vec<f64> = self.col_perm.iter().map(|&j| x[j]).collect();
        let mut yp = vec![0.0; self.rows];
        for block in &self.blocks {
            let nrows = block.row_end - block.row_start;
            let ncols = block.col_end - block.col_start;
            let x_slice = &xp[block.col_start..block.col_end];
            let y_slice = &mut yp[block.row_start..block.row_end];
            match &block.data {
                BlockData::Dense { values } => {
                    for (r, y_out) in y_slice.iter_mut().enumerate() {
                        let row = &values[r * ncols..(r + 1) * ncols];
                        let mut acc = 0.0;
                        for (&a, &xv) in row.iter().zip(x_slice) {
                            acc += a * xv;
                        }
                        *y_out += acc;
                    }
                }
                BlockData::LowRank { rank, u, v } => {
                    for k in 0..*rank {
                        let vk = &v[k * ncols..(k + 1) * ncols];
                        let mut dot = 0.0;
                        for (&vv, &xv) in vk.iter().zip(x_slice) {
                            dot += vv * xv;
                        }
                        let uk = &u[k * nrows..(k + 1) * nrows];
                        for (y_out, &uv) in y_slice.iter_mut().zip(uk) {
                            *y_out += uv * dot;
                        }
                    }
                }
            }
        }
        let mut y = vec![0.0; self.rows];
        for (perm_idx, &orig_row) in self.row_perm.iter().enumerate() {
            y[orig_row] = yp[perm_idx];
        }
        Ok(y)
    }

    /// Multiply `y = H^T x` in the caller's original index ordering.
    ///
    /// # Errors
    /// [`HMatrixError::DimensionMismatch`] when `x.len() != self.rows`.
    pub fn matvec_transpose(&self, x: &[f64]) -> Result<Vec<f64>, HMatrixError> {
        if x.len() != self.rows {
            return Err(HMatrixError::DimensionMismatch {
                expected: self.rows,
                got: x.len(),
            });
        }
        let xp: Vec<f64> = self.row_perm.iter().map(|&i| x[i]).collect();
        let mut yp = vec![0.0; self.cols];
        for block in &self.blocks {
            let nrows = block.row_end - block.row_start;
            let ncols = block.col_end - block.col_start;
            let x_slice = &xp[block.row_start..block.row_end];
            let y_slice = &mut yp[block.col_start..block.col_end];
            match &block.data {
                BlockData::Dense { values } => {
                    for (r, &xv) in x_slice.iter().enumerate() {
                        let row = &values[r * ncols..(r + 1) * ncols];
                        for (y_out, &a) in y_slice.iter_mut().zip(row) {
                            *y_out += a * xv;
                        }
                    }
                }
                BlockData::LowRank { rank, u, v } => {
                    for k in 0..*rank {
                        let uk = &u[k * nrows..(k + 1) * nrows];
                        let mut dot = 0.0;
                        for (&uv, &xv) in uk.iter().zip(x_slice) {
                            dot += uv * xv;
                        }
                        let vk = &v[k * ncols..(k + 1) * ncols];
                        for (y_out, &vv) in y_slice.iter_mut().zip(vk) {
                            *y_out += vv * dot;
                        }
                    }
                }
            }
        }
        let mut y = vec![0.0; self.cols];
        for (perm_idx, &orig_col) in self.col_perm.iter().enumerate() {
            y[orig_col] = yp[perm_idx];
        }
        Ok(y)
    }

    /// Expand the hierarchical representation into a row-major `rows x cols` dense matrix in
    /// original index order.
    #[must_use]
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0; self.rows * self.cols];
        for block in &self.blocks {
            let nrows = block.row_end - block.row_start;
            let ncols = block.col_end - block.col_start;
            match &block.data {
                BlockData::Dense { values } => {
                    for r in 0..nrows {
                        let orig_r = self.row_perm[block.row_start + r];
                        for c in 0..ncols {
                            let orig_c = self.col_perm[block.col_start + c];
                            dense[orig_r * self.cols + orig_c] = values[r * ncols + c];
                        }
                    }
                }
                BlockData::LowRank { rank, u, v } => {
                    for r in 0..nrows {
                        let orig_r = self.row_perm[block.row_start + r];
                        for c in 0..ncols {
                            let orig_c = self.col_perm[block.col_start + c];
                            let mut val = 0.0;
                            for k in 0..*rank {
                                val += u[k * nrows + r] * v[k * ncols + c];
                            }
                            dense[orig_r * self.cols + orig_c] = val;
                        }
                    }
                }
            }
        }
        dense
    }

    /// Block partition and compression statistics.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn stats(&self) -> HMatrixStats {
        let mut dense_blocks = 0usize;
        let mut low_rank_blocks = 0usize;
        let mut max_rank = 0usize;
        let mut stored_entries = 0usize;
        for block in &self.blocks {
            match &block.data {
                BlockData::Dense { values } => {
                    dense_blocks += 1;
                    stored_entries += values.len();
                }
                BlockData::LowRank { rank, u, v } => {
                    low_rank_blocks += 1;
                    max_rank = max_rank.max(*rank);
                    stored_entries += u.len() + v.len();
                }
            }
        }
        let dense_entries = self.rows * self.cols;
        let compression_ratio = if dense_entries == 0 {
            1.0
        } else {
            stored_entries as f64 / dense_entries as f64
        };
        HMatrixStats {
            dense_blocks,
            low_rank_blocks,
            max_rank,
            stored_entries,
            dense_entries,
            compression_ratio,
        }
    }
}

fn bounding_box<const D: usize>(
    points: &[[f64; D]],
    indices: &[usize],
) -> ([f64; D], [f64; D], f64) {
    let mut bmin = [f64::INFINITY; D];
    let mut bmax = [f64::NEG_INFINITY; D];
    for &idx in indices {
        let p = &points[idx];
        for axis in 0..D {
            bmin[axis] = bmin[axis].min(p[axis]);
            bmax[axis] = bmax[axis].max(p[axis]);
        }
    }
    let mut diag_sq = 0.0;
    for axis in 0..D {
        let span = bmax[axis] - bmin[axis];
        diag_sq += span * span;
    }
    (bmin, bmax, diag_sq.sqrt())
}

fn build_cluster_tree<const D: usize>(
    points: &[[f64; D]],
    leaf_size: usize,
) -> (Vec<usize>, Vec<ClusterNode<D>>) {
    let mut perm: Vec<usize> = (0..points.len()).collect();
    let mut nodes = Vec::new();
    build_cluster_node(points, &mut perm, 0, points.len(), leaf_size, &mut nodes);
    (perm, nodes)
}

fn build_cluster_node<const D: usize>(
    points: &[[f64; D]],
    perm: &mut [usize],
    start: usize,
    end: usize,
    leaf_size: usize,
    nodes: &mut Vec<ClusterNode<D>>,
) -> usize {
    let (bbox_min, bbox_max, diameter) = bounding_box(points, &perm[start..end]);
    let node_id = nodes.len();
    nodes.push(ClusterNode {
        start,
        end,
        bbox_min,
        bbox_max,
        diameter,
        children: None,
    });
    if end - start <= leaf_size || D == 0 {
        return node_id;
    }

    let mut split_axis = 0usize;
    let mut best_span = -1.0;
    for axis in 0..D {
        let span = bbox_max[axis] - bbox_min[axis];
        if span > best_span {
            best_span = span;
            split_axis = axis;
        }
    }

    let slice = &mut perm[start..end];
    let mid = if best_span > 0.0 {
        let pivot = f64::midpoint(bbox_min[split_axis], bbox_max[split_axis]);
        let mut left = 0usize;
        for i in 0..slice.len() {
            if points[slice[i]][split_axis] <= pivot {
                slice.swap(left, i);
                left += 1;
            }
        }
        if left == 0 || left == slice.len() {
            slice.len() / 2
        } else {
            left
        }
    } else {
        slice.len() / 2
    };

    let split = start + mid;
    let left_id = build_cluster_node(points, perm, start, split, leaf_size, nodes);
    let right_id = build_cluster_node(points, perm, split, end, leaf_size, nodes);
    nodes[node_id].children = Some((left_id, right_id));
    node_id
}

#[allow(clippy::too_many_arguments)]
fn build_block_tree<const D: usize, K>(
    row_node: usize,
    col_node: usize,
    row_tree: &[ClusterNode<D>],
    col_tree: &[ClusterNode<D>],
    row_perm: &[usize],
    col_perm: &[usize],
    options: HMatrixOptions,
    kernel: &mut K,
    blocks: &mut Vec<LeafBlock>,
) -> Result<(), HMatrixError>
where
    K: FnMut(usize, usize) -> f64,
{
    let r = &row_tree[row_node];
    let c = &col_tree[col_node];
    if r.is_admissible(c, options.admissibility) {
        let data = compress_block_aca(
            &row_perm[r.start..r.end],
            &col_perm[c.start..c.end],
            options.tolerance,
            options.max_rank,
            kernel,
        )?;
        blocks.push(LeafBlock {
            row_start: r.start,
            row_end: r.end,
            col_start: c.start,
            col_end: c.end,
            data,
        });
        return Ok(());
    }

    match (r.children, c.children) {
        (Some((rl, rr)), Some((cl, cr))) => {
            build_block_tree(
                rl, cl, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            build_block_tree(
                rl, cr, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            build_block_tree(
                rr, cl, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            build_block_tree(
                rr, cr, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            Ok(())
        }
        (Some((rl, rr)), None) => {
            build_block_tree(
                rl, col_node, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            build_block_tree(
                rr, col_node, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            Ok(())
        }
        (None, Some((cl, cr))) => {
            build_block_tree(
                row_node, cl, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            build_block_tree(
                row_node, cr, row_tree, col_tree, row_perm, col_perm, options, kernel, blocks,
            )?;
            Ok(())
        }
        (None, None) => {
            let data =
                build_dense_block(&row_perm[r.start..r.end], &col_perm[c.start..c.end], kernel)?;
            blocks.push(LeafBlock {
                row_start: r.start,
                row_end: r.end,
                col_start: c.start,
                col_end: c.end,
                data,
            });
            Ok(())
        }
    }
}

fn eval_entry<K: FnMut(usize, usize) -> f64>(
    kernel: &mut K,
    row: usize,
    col: usize,
) -> Result<f64, HMatrixError> {
    let val = kernel(row, col);
    if !val.is_finite() {
        return Err(HMatrixError::NonFiniteEntry { row, col });
    }
    Ok(val)
}

fn build_dense_block<K: FnMut(usize, usize) -> f64>(
    rows: &[usize],
    cols: &[usize],
    kernel: &mut K,
) -> Result<BlockData, HMatrixError> {
    let mut values = Vec::with_capacity(rows.len() * cols.len());
    for &orig_r in rows {
        for &orig_c in cols {
            values.push(eval_entry(kernel, orig_r, orig_c)?);
        }
    }
    Ok(BlockData::Dense { values })
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Partially pivoted Adaptive Cross Approximation (Bebendorf 2000) on a single admissible block.
fn compress_block_aca<K: FnMut(usize, usize) -> f64>(
    rows: &[usize],
    cols: &[usize],
    tolerance: f64,
    max_rank: usize,
    kernel: &mut K,
) -> Result<BlockData, HMatrixError> {
    let m = rows.len();
    let n = cols.len();
    let storage_limit = (m * n) / (m + n).max(1);
    let rank_cap = max_rank.min(m).min(n).min(storage_limit);
    if rank_cap == 0 {
        return build_dense_block(rows, cols, kernel);
    }

    let mut u_cols: Vec<Vec<f64>> = Vec::new();
    let mut v_cols: Vec<Vec<f64>> = Vec::new();
    let mut used_rows = vec![false; m];
    let mut used_cols = vec![false; n];
    let mut frob_sq = 0.0_f64;
    let mut next_row = Some(0usize);

    while let Some(pivot_row) = next_row {
        if u_cols.len() == rank_cap {
            return build_dense_block(rows, cols, kernel);
        }
        used_rows[pivot_row] = true;

        // Compute residual row r = A[pivot_row, :] - sum_{l<k} u_l[pivot_row] v_l.
        let mut row_res = Vec::with_capacity(n);
        let orig_r = rows[pivot_row];
        for (c, &orig_c) in cols.iter().enumerate() {
            let mut val = eval_entry(kernel, orig_r, orig_c)?;
            for (u_l, v_l) in u_cols.iter().zip(&v_cols) {
                val -= u_l[pivot_row] * v_l[c];
            }
            row_res.push(val);
        }

        // Choose largest-magnitude unused column pivot.
        let mut pivot_col = None;
        let mut max_abs = 0.0_f64;
        for (c, &val) in row_res.iter().enumerate() {
            if !used_cols[c] {
                let a = val.abs();
                if a > max_abs {
                    max_abs = a;
                    pivot_col = Some(c);
                }
            }
        }

        let Some(j_k) = pivot_col else {
            next_row = used_rows.iter().position(|&used| !used);
            continue;
        };
        if max_abs <= 1e-15 * frob_sq.sqrt().max(1.0) {
            next_row = used_rows.iter().position(|&used| !used);
            continue;
        }

        used_cols[j_k] = true;
        let pivot_val = row_res[j_k];
        let v_k: Vec<f64> = row_res.iter().map(|&x| x / pivot_val).collect();

        // Compute residual column u_k = A[:, j_k] - sum_{l<k} v_l[j_k] u_l.
        let orig_c = cols[j_k];
        let mut u_k = Vec::with_capacity(m);
        for (r, &r_orig) in rows.iter().enumerate() {
            let mut val = eval_entry(kernel, r_orig, orig_c)?;
            for (u_l, v_l) in u_cols.iter().zip(&v_cols) {
                val -= v_l[j_k] * u_l[r];
            }
            u_k.push(val);
        }

        let u_norm_sq = dot_slice(&u_k, &u_k);
        let v_norm_sq = dot_slice(&v_k, &v_k);
        let cross: f64 = u_cols
            .iter()
            .zip(&v_cols)
            .map(|(u_l, v_l)| dot_slice(&u_k, u_l) * dot_slice(&v_k, v_l))
            .sum();
        frob_sq = (frob_sq + 2.0 * cross + u_norm_sq * v_norm_sq).max(0.0);

        let step_norm_sq = u_norm_sq * v_norm_sq;
        let converged = step_norm_sq <= tolerance * tolerance * frob_sq;

        // Next pivot row: largest-magnitude unused entry in u_k.
        next_row = if converged {
            None
        } else {
            let mut best_r = None;
            let mut best_u = -1.0_f64;
            for (r, &val) in u_k.iter().enumerate() {
                if !used_rows[r] {
                    let a = val.abs();
                    if a > best_u {
                        best_u = a;
                        best_r = Some(r);
                    }
                }
            }
            best_r
        };

        u_cols.push(u_k);
        v_cols.push(v_k);
    }

    let rank = u_cols.len();
    let mut u = Vec::with_capacity(rank * m);
    let mut v = Vec::with_capacity(rank * n);
    for (u_k, v_k) in u_cols.into_iter().zip(v_cols) {
        u.extend(u_k);
        v.extend(v_k);
    }
    Ok(BlockData::LowRank { rank, u, v })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::{HMatrix, HMatrixError, HMatrixOptions};

    fn dense_matvec(n: usize, m: usize, dense: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; n];
        for r in 0..n {
            let mut acc = 0.0;
            for c in 0..m {
                acc += dense[r * m + c] * x[c];
            }
            y[r] = acc;
        }
        y
    }

    fn dense_matvec_t(n: usize, m: usize, dense: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; m];
        for r in 0..n {
            for c in 0..m {
                y[c] += dense[r * m + c] * x[r];
            }
        }
        y
    }

    fn rel_l2(a: &[f64], b: &[f64]) -> f64 {
        let num = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let den = b.iter().map(|y| y * y).sum::<f64>().sqrt().max(1e-30);
        num / den
    }

    #[test]
    fn compresses_2d_logarithmic_inductance_kernel_within_declared_tolerances() {
        // 32 x 32 = 1024 filaments on a 2-D grid with logarithmic mutual inductance kernel.
        let side = 32u32;
        let mut points = Vec::with_capacity((side * side) as usize);
        for y_idx in 0..side {
            for x_idx in 0..side {
                points.push([f64::from(x_idx) * 0.01, f64::from(y_idx) * 0.01]);
            }
        }
        let n = points.len();
        let kernel = |i: usize, j: usize| -> f64 {
            if i == j {
                0.5
            } else {
                let dx = points[i][0] - points[j][0];
                let dy = points[i][1] - points[j][1];
                -(dx * dx + dy * dy).sqrt().ln() / (2.0 * PI)
            }
        };
        let mut exact = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                exact[i * n + j] = kernel(i, j);
            }
        }
        let x: Vec<f64> = (0..u32::try_from(n).unwrap())
            .map(|i| (f64::from(i) * 0.37).sin())
            .collect();
        let y_exact = dense_matvec(n, n, &exact, &x);
        let transposed_exact = dense_matvec_t(n, n, &exact, &x);

        for (check_compression, tol) in [(false, 1e-4), (true, 1e-8), (false, 1e-12)] {
            let options = HMatrixOptions {
                leaf_size: 16,
                admissibility: 1.5,
                tolerance: tol,
                max_rank: 32,
            };
            let hmat = HMatrix::build(&points, options, kernel).expect("build H-matrix");
            let y = hmat.matvec(&x).expect("matvec");
            let yt = hmat.matvec_transpose(&x).expect("matvec_transpose");
            let err = rel_l2(&y, &y_exact);
            let err_t = rel_l2(&yt, &transposed_exact);
            assert!(
                err <= 10.0 * tol,
                "tol={tol}: matvec relative error {err} exceeded 10*tol"
            );
            assert!(
                err_t <= 10.0 * tol,
                "tol={tol}: transpose relative error {err_t} exceeded 10*tol"
            );
            if check_compression {
                let stats = hmat.stats();
                assert!(stats.low_rank_blocks > 0);
                assert!(
                    stats.compression_ratio < 0.70,
                    "expected compression < 0.70, got {}",
                    stats.compression_ratio
                );
            }
        }
    }

    #[test]
    fn compresses_3d_coulomb_kernel_and_matches_to_dense() {
        // Two separated 3-D point clouds (4x4x4 each, 128 points total) so far-field 64x64 blocks compress cleanly.
        let mut points = Vec::with_capacity(128);
        for offset in [0.0, 1.2] {
            for z_idx in 0..4 {
                for y_idx in 0..4 {
                    for x_idx in 0..4 {
                        points.push([
                            offset + f64::from(x_idx) * 0.1,
                            f64::from(y_idx) * 0.1,
                            f64::from(z_idx) * 0.1,
                        ]);
                    }
                }
            }
        }
        let n = points.len();
        let kernel = |i: usize, j: usize| -> f64 {
            if i == j {
                10.0
            } else {
                let dx = points[i][0] - points[j][0];
                let dy = points[i][1] - points[j][1];
                let dz = points[i][2] - points[j][2];
                1.0 / (dx * dx + dy * dy + dz * dz).sqrt()
            }
        };
        let options = HMatrixOptions {
            leaf_size: 16,
            admissibility: 1.5,
            tolerance: 1e-6,
            max_rank: 32,
        };
        let hmat = HMatrix::build(&points, options, kernel).expect("3D H-matrix");
        let x: Vec<f64> = (0..u32::try_from(n).unwrap())
            .map(|i| (f64::from(i) * 0.19).cos())
            .collect();
        let y = hmat.matvec(&x).expect("matvec");
        let expanded = hmat.to_dense();
        let y_expanded = dense_matvec(n, n, &expanded, &x);
        assert!(rel_l2(&y, &y_expanded) < 1e-13);

        let mut exact = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                exact[i * n + j] = kernel(i, j);
            }
        }
        let y_exact = dense_matvec(n, n, &exact, &x);
        assert!(rel_l2(&y, &y_exact) < 1e-5);
        assert!(hmat.stats().low_rank_blocks > 0);
        assert!(hmat.stats().compression_ratio < 0.85);
    }

    #[test]
    fn rectangular_rank_two_kernel_and_zero_admissibility_dense_fallback() {
        let row_pts: Vec<[f64; 2]> = (0..48).map(|i| [f64::from(i) * 0.02, 0.0]).collect();
        let col_pts: Vec<[f64; 2]> = (0..64).map(|j| [f64::from(j) * 0.02, 5.0]).collect();
        let kernel = |i: usize, j: usize| -> f64 {
            let x = row_pts[i][0];
            let y = col_pts[j][0];
            x.sin() * y.cos() + 0.5 * x * y
        };
        let hmat = HMatrix::build_rectangular(
            &row_pts,
            &col_pts,
            HMatrixOptions {
                leaf_size: 16,
                admissibility: 1.5,
                tolerance: 1e-12,
                max_rank: 16,
            },
            kernel,
        )
        .expect("rectangular H-matrix");
        assert_eq!(hmat.shape(), (48, 64));
        assert!(hmat.stats().low_rank_blocks > 0);
        assert!(hmat.stats().max_rank <= 2);

        let x: Vec<f64> = (0..64).map(|j| 1.0 + f64::from(j) * 0.1).collect();
        let y = hmat.matvec(&x).expect("rect matvec");
        let mut exact = vec![0.0; 48 * 64];
        for i in 0..48 {
            for j in 0..64 {
                exact[i * 64 + j] = kernel(i, j);
            }
        }
        assert!(rel_l2(&y, &dense_matvec(48, 64, &exact, &x)) < 1e-12);

        // Zero admissibility forces exact dense leaves everywhere.
        let dense_only = HMatrix::build_rectangular(
            &row_pts,
            &col_pts,
            HMatrixOptions {
                leaf_size: 16,
                admissibility: 0.0,
                tolerance: 1e-8,
                max_rank: 8,
            },
            kernel,
        )
        .expect("dense fallback");
        assert_eq!(dense_only.stats().low_rank_blocks, 0);
        assert!(
            rel_l2(
                &dense_only.matvec(&x).expect("dense matvec"),
                &dense_matvec(48, 64, &exact, &x)
            ) < 1e-14
        );
    }

    #[test]
    fn refuses_invalid_options_empty_points_nonfinite_entries_and_dimension_mismatch() {
        let pts = [[0.0, 0.0], [1.0, 0.0]];
        assert!(matches!(
            HMatrix::build(
                &pts,
                HMatrixOptions {
                    leaf_size: 0,
                    ..Default::default()
                },
                |_, _| 1.0
            ),
            Err(HMatrixError::InvalidOption(_))
        ));
        assert!(matches!(
            HMatrix::build(
                &pts,
                HMatrixOptions {
                    admissibility: -0.1,
                    ..Default::default()
                },
                |_, _| 1.0
            ),
            Err(HMatrixError::InvalidOption(_))
        ));
        assert!(matches!(
            HMatrix::build(
                &pts,
                HMatrixOptions {
                    tolerance: 0.0,
                    ..Default::default()
                },
                |_, _| 1.0
            ),
            Err(HMatrixError::InvalidOption(_))
        ));
        assert!(matches!(
            HMatrix::build(
                &pts,
                HMatrixOptions {
                    max_rank: 0,
                    ..Default::default()
                },
                |_, _| 1.0
            ),
            Err(HMatrixError::InvalidOption(_))
        ));
        let empty: [[f64; 2]; 0] = [];
        assert_eq!(
            HMatrix::build(&empty, HMatrixOptions::default(), |_, _| 1.0).unwrap_err(),
            HMatrixError::EmptyPoints
        );
        assert_eq!(
            HMatrix::build(&[[f64::NAN, 0.0]], HMatrixOptions::default(), |_, _| 1.0).unwrap_err(),
            HMatrixError::NonFinitePoint
        );
        assert_eq!(
            HMatrix::build(
                &pts,
                HMatrixOptions::default(),
                |i, j| if i == 0 && j == 1 { f64::INFINITY } else { 1.0 }
            )
            .unwrap_err(),
            HMatrixError::NonFiniteEntry { row: 0, col: 1 }
        );
        let hmat = HMatrix::build(&pts, HMatrixOptions::default(), |_, _| 1.0).expect("valid");
        assert_eq!(
            hmat.matvec(&[1.0]).unwrap_err(),
            HMatrixError::DimensionMismatch {
                expected: 2,
                got: 1
            }
        );
        assert_eq!(
            hmat.matvec_transpose(&[1.0, 2.0, 3.0]).unwrap_err(),
            HMatrixError::DimensionMismatch {
                expected: 2,
                got: 3
            }
        );
    }
}
