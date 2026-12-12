//! Dense real descriptor pencils, reduced by QZ without forming an inverse of the mass matrix.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::gevd::{gevd_cplx, gevd_scratch, ComputeEigenvectors, GevdParams};
use faer::{c64, Mat, Par, Spec};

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

fn admissible(a: &[f64], e: &[f64], n: usize) -> Result<(), String> {
    if n.checked_mul(n) != Some(a.len())
        || a.len() != e.len()
        || a.iter().chain(e).any(|x| !x.is_finite())
    {
        return Err("QZ requires two finite square matrices of the same declared dimension".into());
    }
    Ok(())
}

/// One homogeneous eigenvalue `(alpha, beta)`, each `[real, imaginary]`; the eigenvalue is `alpha / beta`.
pub type HomogeneousPair = ([f64; 2], [f64; 2]);

fn coefficients(mode: usize, alpha: c64, beta: c64) -> Result<HomogeneousPair, String> {
    let (alpha, beta) = (packed(alpha), packed(beta));
    if is_zero(alpha) && is_zero(beta) {
        return Err(format!("QZ mode {mode} is indeterminate (alpha=beta=0); supply a regular descriptor pencil"));
    }
    if [alpha, beta].iter().flatten().any(|x| !x.is_finite()) {
        return Err(format!("QZ mode {mode} has unusable coefficients; rescale the descriptor pencil"));
    }
    Ok((alpha, beta))
}

/// The homogeneous eigenvalues `(alpha, beta)` of row-major, real square matrices `A` and `E`, in QZ order, for a
/// sweep that reads only the spectrum: the eigenvectors are neither checked nor repaired. faer 0.24's
/// vector-free reduction returns indeterminate `alpha = beta = 0` pairs on regular pencils its vector-accumulating
/// reduction solves (a 64-dof rotor beam), so the reduction always accumulates.
///
/// # Errors
/// Refuses non-square or nonfinite inputs, inaccessible QZ workspace, failed decomposition, or indeterminate
/// homogeneous pairs.
pub fn generalized_eigenvalues(a: &[f64], e: &[f64], n: usize) -> Result<Vec<HomogeneousPair>, String> {
    admissible(a, e, n)?;
    let (alpha, beta, _, _) = reduce(a, e, n)?;
    (0..n).map(|mode| coefficients(mode, alpha[mode], beta[mode])).collect()
}

type Reduction = (Vec<c64>, Vec<c64>, Mat<c64>, Mat<c64>);

/// faer 0.24's QZ, with its multishift sweeps and aggressive early deflation held off: from its blocking threshold
/// (n = 75) that path never returns on a regular block-structured pencil with exactly repeated eigenvalues (a
/// 12-element isotropic rotor beam, n = 96), where its single-shift QZ, bounded at `30 n` sweeps, converges.
fn single_shift() -> Spec<GevdParams, c64> {
    let mut params = Spec::<GevdParams, c64>::default();
    params.schur.blocking_threshold = usize::MAX;
    params
}

/// The QZ reduction with left and right vectors accumulated: `(alpha, beta, left, right)`.
fn reduce(a: &[f64], e: &[f64], n: usize) -> Result<Reduction, String> {
    let mut workspace = MemBuffer::try_new(gevd_scratch::<c64>(
        n,
        ComputeEigenvectors::Yes,
        ComputeEigenvectors::Yes,
        Par::Seq,
        single_shift(),
    ))
    .map_err(|_| "QZ workspace allocation refused; use a smaller dense pencil or more memory")?;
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
        single_shift(),
    )
    .map_err(|why| format!("QZ failed: {why:?}; inspect the descriptor pencil"))?;
    let alpha = (0..n).map(|mode| alpha.column_vector()[mode]).collect();
    let beta = (0..n).map(|mode| beta.column_vector()[mode]).collect();
    Ok((alpha, beta, left, right))
}

/// Compute paired left and right modes of row-major, real square matrices `A` and `E`.
///
/// Modes are returned in QZ order. Singular `E` is admissible when the pencil is regular;
/// an ordinary nonsymmetric matrix uses identity `E`. A repeated eigenvalue gets independent vectors spanning
/// its eigenspace.
///
/// # Errors
/// Refuses non-square or nonfinite inputs, inaccessible QZ workspace, failed decomposition,
/// indeterminate homogeneous pairs, or a defective eigenvalue (no complete eigenvector set).
pub fn generalized_modes(a: &[f64], e: &[f64], n: usize) -> Result<Vec<PencilMode>, String> {
    admissible(a, e, n)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let (alpha, beta, left, right) = reduce(a, e, n)?;
    let original_a = Mat::from_fn(n, n, |i, j| c64::new(a[i * n + j], 0.0));
    let original_e = Mat::from_fn(n, n, |i, j| c64::new(e[i * n + j], 0.0));
    let mut modes = Vec::with_capacity(n);
    for mode in 0..n {
        let (a_m, b_m) = coefficients(mode, alpha[mode], beta[mode])?;
        modes.push(PencilMode {
            alpha: a_m,
            beta: b_m,
            left: (0..n).map(|i| packed(left[(i, mode)])).collect(),
            right: (0..n).map(|i| packed(right[(i, mode)])).collect(),
        });
    }
    repair_repeated(&mut modes, &alpha, &beta, original_a.as_ref(), original_e.as_ref())?;
    Ok(modes)
}

fn usable(vector: &[[f64; 2]]) -> bool {
    vector.iter().flatten().all(|x| x.is_finite()) && !vector.iter().copied().all(is_zero)
}

/// The homogeneous pair scaled to unit norm.
fn unit(alpha: c64, beta: c64) -> (c64, c64) {
    let norm = alpha.norm().hypot(beta.norm());
    (alpha / norm, beta / norm)
}

/// faer's triangular eigenvector back-solve divides by `beta_j s_ii - alpha_j t_ii`, exactly zero for a repeated
/// eigenvalue of a decoupled pencil (an isotropic rotor's whirl pair), and returns nonfinite vectors where LAPACK's
/// `ztgevc` would perturb the pivot. Each cluster of equal eigenvalues holding such a mode takes its vectors from the
/// null spaces of `beta A - alpha E`: the right and left singular vectors of its smallest singular values, one per
/// member. A cluster whose null space is smaller than the cluster is defective (no complete eigenvector set): refused.
fn repair_repeated(
    modes: &mut [PencilMode],
    alpha: &[c64],
    beta: &[c64],
    a: faer::MatRef<'_, c64>,
    e: faer::MatRef<'_, c64>,
) -> Result<(), String> {
    let n = modes.len();
    let scale = a.norm_l2().hypot(e.norm_l2()).max(f64::MIN_POSITIVE);
    let tolerance = 1.0e3 * n as f64 * f64::EPSILON;
    let mut repaired = vec![false; n];
    for mode in 0..n {
        if repaired[mode] || (usable(&modes[mode].left) && usable(&modes[mode].right)) {
            continue;
        }
        let (am, bm) = unit(alpha[mode], beta[mode]);
        let cluster: Vec<usize> = (0..n)
            .filter(|&other| {
                let (ao, bo) = unit(alpha[other], beta[other]);
                (am * bo - ao * bm).norm() <= tolerance.sqrt()
            })
            .collect();
        let shifted = Mat::from_fn(n, n, |i, j| bm * a[(i, j)] - am * e[(i, j)]);
        let svd = shifted
            .svd()
            .map_err(|why| format!("QZ mode {mode}: null-space SVD failed: {why:?}; inspect the descriptor pencil"))?;
        let k = cluster.len();
        let smallest = svd.S().column_vector()[n - k].re;
        if smallest.is_nan() || smallest > tolerance * scale {
            return Err(format!(
                "QZ mode {mode} is defective (multiplicity {k}, singular value {smallest:.3e} above {:.3e}): \
                 it has no complete eigenvector set",
                tolerance * scale
            ));
        }
        for (slot, &member) in cluster.iter().enumerate() {
            let column = n - k + slot;
            modes[member].right = (0..n).map(|i| packed(svd.V()[(i, column)])).collect();
            modes[member].left = (0..n).map(|i| packed(svd.U()[(i, column)])).collect();
            repaired[member] = true;
        }
    }
    Ok(())
}
