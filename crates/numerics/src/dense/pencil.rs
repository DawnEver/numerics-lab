//! Dense real descriptor pencils, reduced by QZ without forming an inverse of the mass matrix.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::gevd::{gevd_cplx, gevd_scratch, ComputeEigenvectors};
use faer::linalg::temp_mat_scratch;
use faer::Spec;
use faer::{c64, Mat, Par};

/// One paired mode, with complex components stored as `[real, imaginary]`.
///
/// For the pencil `(A, E)`, the homogeneous eigenvalue is `alpha / beta`.
/// Zero `beta` with nonzero `alpha` means an infinite mode, not a failed solve.
/// Both vectors have the same homogeneous value: `beta A r = alpha E r`,
/// `beta lᴴ A = alpha lᴴ E`. No biorthogonal or participation normalization is imposed.
#[derive(Clone, Debug, PartialEq)]
pub struct PencilMode {
    pub alpha: [f64; 2],
    pub beta: [f64; 2],
    pub left: Vec<[f64; 2]>,
    pub right: Vec<[f64; 2]>,
}

fn packed(value: c64) -> [f64; 2] {
    [value.re, value.im]
}

fn is_zero(value: [f64; 2]) -> bool {
    value[0] == 0.0 && value[1] == 0.0
}

/// Compute paired left and right modes of row-major, real square matrices `A` and `E`.
///
/// Modes are returned in QZ order. Singular `E` is admissible when the pencil is regular;
/// an ordinary nonsymmetric matrix uses identity `E`.
///
/// # Errors
/// Refuses non-square or nonfinite inputs, inaccessible QZ workspace, failed decomposition,
/// indeterminate homogeneous pairs, or nonfinite or zero vectors.
pub fn generalized_modes(a: &[f64], e: &[f64], n: usize) -> Result<Vec<PencilMode>, String> {
    if n.checked_mul(n) != Some(a.len())
        || a.len() != e.len()
        || a.iter().chain(e).any(|x| !x.is_finite())
    {
        return Err("QZ requires two finite square matrices of the same declared dimension".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let qz_scratch = gevd_scratch::<c64>(
        n,
        ComputeEigenvectors::Yes,
        ComputeEigenvectors::Yes,
        Par::Seq,
        Spec::default(),
    );
    // `faer` 0.24.4 `gevd_scratch` omits the eigenvector pass (`qz_to_gevd_cplx`), which allocates two
    // `f64` and two `c64` length-`n` column buffers on `stack`; for small `n` (such as `n = 1`), those
    // exceed QR/QZ scratch and panic in `temp_mat_zeroed`. Combining with `StackReq::all_of` keeps the
    // workspace safe even if a future `faer` release holds QZ temporaries live alongside the eigenvector
    // buffers.
    let eigenvector_scratch = StackReq::all_of(&[
        temp_mat_scratch::<f64>(n, 1),
        temp_mat_scratch::<f64>(n, 1),
        temp_mat_scratch::<c64>(n, 1),
        temp_mat_scratch::<c64>(n, 1),
    ]);
    let mut workspace = MemBuffer::try_new(StackReq::all_of(&[qz_scratch, eigenvector_scratch]))
        .map_err(|_| {
            "QZ workspace allocation refused; use a smaller dense pencil or more memory"
        })?;
    let mut a = Mat::from_fn(n, n, |i, j| c64::new(a[i * n + j], 0.0));
    let mut e = Mat::from_fn(n, n, |i, j| c64::new(e[i * n + j], 0.0));
    let mut alpha = Diag::zeros(n);
    let mut beta = Diag::zeros(n);
    let mut left = Mat::zeros(n, n);
    let mut right = Mat::zeros(n, n);
    gevd_cplx(
        a.as_mut(),
        e.as_mut(),
        alpha.as_mut(),
        beta.as_mut(),
        Some(left.as_mut()),
        Some(right.as_mut()),
        Par::Seq,
        MemStack::new(&mut workspace),
        Spec::default(),
    )
    .map_err(|why| format!("QZ failed: {why:?}; inspect the descriptor pencil"))?;
    (0..n).map(|mode| {
        let alpha = packed(alpha.column_vector()[mode]);
        let beta = packed(beta.column_vector()[mode]);
        let left: Vec<_> = (0..n).map(|i| packed(left[(i, mode)])).collect();
        let right: Vec<_> = (0..n).map(|i| packed(right[(i, mode)])).collect();
        if is_zero(alpha) && is_zero(beta) {
            return Err(format!("QZ mode {mode} is indeterminate (alpha=beta=0); supply a regular descriptor pencil"));
        }
        if [alpha, beta].iter().chain(&left).chain(&right).flatten().any(|x| !x.is_finite())
            || left.iter().copied().all(is_zero) || right.iter().copied().all(is_zero)
        {
            return Err(format!("QZ mode {mode} has unusable coefficients or vectors; rescale the descriptor pencil"));
        }
        Ok(PencilMode { alpha, beta, left, right })
    }).collect()
}
