//! Real symmetric dense eigenpairs.

/// The numerical method used for symmetric eigenpairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SymmetricEigenMethod {
    /// Sweep every off-diagonal pair in index order.
    CyclicJacobi { max_sweeps: usize },
    /// Jacobi with every choice an option ([`JacobiOptions`]): the pivot order, cap, stopping tolerance and its
    /// reference, the eigenvalue order, and what reaching the cap does. No input scaling and no diagonal shortcut:
    /// the rotations run on the matrix as given.
    Jacobi(JacobiOptions),
    /// Householder tridiagonalization and faer's self-adjoint solve, on the matrix scaled by its largest entry (a
    /// unit-free spectrum: unscaled entries of order 1e12 spoil small Ritz residuals). Eigenvalues ascending.
    Tridiagonal,
}

/// Which off-diagonal entries a Jacobi pass rotates away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JacobiPivot {
    /// Every `(p, q)`, `p < q`, in row order per sweep; the cap counts sweeps; stops when
    /// `sqrt(sum_{p<q} a_pq^2) <= tolerance * reference`.
    Cyclic,
    /// The largest `|a_pq|` alone per step (classical Jacobi); the cap counts rotations; stops when
    /// `max |a_pq| < tolerance * reference`.
    Largest,
}

/// The scale a Jacobi stopping tolerance is relative to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JacobiReference {
    /// The Frobenius norm of the input matrix.
    Frobenius,
    /// The norm of the current diagonal, `sqrt(sum a_kk^2)`.
    Diagonal,
    /// One: the tolerance is absolute.
    Absolute,
}

/// The order of the returned eigenvalues (and their eigenvector columns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EigenOrder {
    /// As the rotations leave the diagonal.
    Unsorted,
    /// Least first.
    Ascending,
}

/// What reaching the iteration cap before the stopping test does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JacobiCap {
    /// Return the diagonal and rotations as they stand.
    Return,
    /// Refuse: the iteration did not converge.
    Refuse,
}

/// The options of [`SymmetricEigenMethod::Jacobi`]; the presets are a downstream geometry crate's callers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacobiOptions {
    pub pivot: JacobiPivot,
    /// Sweeps for [`JacobiPivot::Cyclic`], rotations for [`JacobiPivot::Largest`].
    pub max_iterations: usize,
    pub tolerance: f64,
    pub reference: JacobiReference,
    pub order: EigenOrder,
    pub cap: JacobiCap,
}

impl JacobiOptions {
    /// 100 cyclic sweeps to `1e-15` of the Frobenius norm, unsorted: the photo readers' normal matrices.
    pub const CYCLIC: Self = Self {
        pivot: JacobiPivot::Cyclic,
        max_iterations: 100,
        tolerance: 1e-15,
        reference: JacobiReference::Frobenius,
        order: EigenOrder::Unsorted,
        cap: JacobiCap::Return,
    };
    /// 64 cyclic sweeps to `1e-17` of the diagonal norm, ascending: the mesh-section and template-fit 3x3 form.
    pub const SORTED_3X3: Self = Self {
        pivot: JacobiPivot::Cyclic,
        max_iterations: 64,
        tolerance: 1e-17,
        reference: JacobiReference::Diagonal,
        order: EigenOrder::Ascending,
        cap: JacobiCap::Return,
    };
    /// 30 largest-pivot rotations to an absolute `1e-15`, unsorted: the winding calibration's planarity test.
    pub const CLASSICAL_3X3: Self = Self {
        pivot: JacobiPivot::Largest,
        max_iterations: 30,
        tolerance: 1e-15,
        reference: JacobiReference::Absolute,
        order: EigenOrder::Unsorted,
        cap: JacobiCap::Return,
    };
    /// 100 cyclic sweeps until the full off-diagonal sum `sum_{i != j} a_ij^2 <= 1e-30 sum a_kk^2`, i.e. the upper
    /// triangle's norm within `1e-15 / sqrt(2)` of the diagonal norm, unsorted: [`pseudo_inverse_diagonal`] (the
    /// view fit's parameter uncertainty).
    pub const PSEUDO_INVERSE: Self = Self {
        pivot: JacobiPivot::Cyclic,
        max_iterations: 100,
        tolerance: 1e-15 * std::f64::consts::FRAC_1_SQRT_2,
        reference: JacobiReference::Diagonal,
        order: EigenOrder::Unsorted,
        cap: JacobiCap::Return,
    };
}

/// The `index` diagonal entry of the pseudo-inverse of `J^T J` for the Jacobian `columns` (numpy's `pinv` cut:
/// eigenvalues at or below `1e-15` of the largest are zeroed), through [`JacobiOptions::PSEUDO_INVERSE`]. `NaN` for
/// a non-finite normal matrix.
#[must_use]
pub fn pseudo_inverse_diagonal(columns: &[Vec<f64>], index: usize) -> f64 {
    let n = columns.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let normal: Vec<f64> = (0..n * n)
        .map(|q| dot(&columns[q / n], &columns[q % n]))
        .collect();
    let Ok((values, vectors)) = symmetric_eigen(
        &normal,
        n,
        SymmetricEigenMethod::Jacobi(JacobiOptions::PSEUDO_INVERSE),
    ) else {
        return f64::NAN;
    };
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    (0..n)
        .filter(|&k| values[k] > 1e-15 * largest)
        .map(|k| vectors[index * n + k] * vectors[index * n + k] / values[k])
        .sum()
}

/// The Moore-Penrose inverse of the row-major symmetric `matrix`, whose LOWER triangle defines the operator: every
/// eigenvalue of magnitude at most `rcond` times the largest is dropped. The eigenpairs come from [`symmetric_eigen`]
/// under `method`; the result is exactly symmetric.
///
/// # Errors
/// A non-finite or negative `rcond`, and as [`symmetric_eigen`].
pub fn symmetric_pseudoinverse(
    matrix: &[f64],
    n: usize,
    rcond: f64,
    method: SymmetricEigenMethod,
) -> Result<Vec<f64>, String> {
    if !rcond.is_finite() || rcond < 0.0 {
        return Err("symmetric pseudoinverse needs a finite nonnegative relative cutoff".into());
    }
    let mut full = matrix.to_vec();
    if n.checked_mul(n) == Some(full.len()) {
        mirror_lower(&mut full, n);
    }
    let (values, vectors) = symmetric_eigen(&full, n, method)?;
    let cutoff = rcond * values.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let mut out = vec![0.0; full.len()];
    for (k, &value) in values.iter().enumerate() {
        if value.abs() <= cutoff {
            continue;
        }
        for i in 0..n {
            for j in 0..=i {
                out[i * n + j] += vectors[i * n + k] * vectors[j * n + k] / value;
            }
        }
    }
    mirror_lower(&mut out, n);
    Ok(out)
}

/// Copy the lower triangle of a row-major `n x n` matrix onto its upper one.
pub(crate) fn mirror_lower(matrix: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            matrix[j * n + i] = matrix[i * n + j];
        }
    }
}

/// Return eigenvalues and their orthonormal eigenvectors as columns of a row-major matrix. Input is a nonempty,
/// exactly symmetric row-major square matrix. [`SymmetricEigenMethod::Jacobi`] follows its [`JacobiOptions`]; the
/// rest of this paragraph is [`SymmetricEigenMethod::CyclicJacobi`]: eigenvalues ascending.
/// Signs and the basis of a repeated eigenvalue are not part of the contract.
/// Jacobi stops when each off-diagonal entry is within eight machine epsilons
/// of the input's largest absolute entry. This is a matrix-scale criterion,
/// not a relative-accuracy guarantee for individual small eigenvalues.
///
/// # Errors
/// Refuses invalid inputs, scaling outside binary64 range, and exhausted sweeps.
// Symmetry is checked by exact equality on purpose.
#[allow(clippy::float_cmp)]
pub fn symmetric_eigen(
    matrix: &[f64],
    n: usize,
    method: SymmetricEigenMethod,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n == 0 || n.checked_mul(n) != Some(matrix.len()) {
        return Err(format!(
            "symmetric eigenpairs: expected nonempty square shape {n}x{n}, got {} entries",
            matrix.len()
        ));
    }
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err("symmetric eigenpairs: supply only finite entries".into());
    }
    let mut diagonal = true;
    for p in 0..n {
        for q in p + 1..n {
            let entry = matrix[p * n + q];
            if entry != matrix[q * n + p] {
                return Err(format!(
                    "symmetric eigenpairs: entries ({p}, {q}) and ({q}, {p}) must be symmetric"
                ));
            }
            diagonal &= entry == 0.0;
        }
    }
    let mut vectors = vec![0.0; matrix.len()];
    for i in 0..n {
        vectors[i * n + i] = 1.0;
    }
    let max_sweeps = match method {
        SymmetricEigenMethod::Tridiagonal => return tridiagonal(matrix, n),
        SymmetricEigenMethod::CyclicJacobi { max_sweeps } => max_sweeps,
        SymmetricEigenMethod::Jacobi(options) => {
            return jacobi(matrix.to_vec(), vectors, n, &options)
        }
    };
    if max_sweeps == 0 {
        return Err("symmetric eigenpairs: set at least one Jacobi sweep".into());
    }
    if diagonal {
        return ordered(matrix, &vectors, n, 1.0);
    }
    let scale = matrix.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let mut work: Vec<_> = matrix.iter().map(|x| x / scale).collect();
    if work.iter().zip(matrix).any(|(&v, &x)| v == 0.0 && x != 0.0) {
        return Err("symmetric eigenpairs: input dynamic range loses entries under scaling".into());
    }
    let tolerance = 8.0 * f64::EPSILON;
    for sweep in 0..=max_sweeps {
        if (0..n).all(|p| (p + 1..n).all(|q| work[p * n + q].abs() <= tolerance)) {
            return ordered(&work, &vectors, n, scale);
        }
        if sweep == max_sweeps {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if work[p * n + q].abs() > tolerance {
                    rotate(&mut work, &mut vectors, n, p, q);
                }
            }
        }
    }
    Err(format!(
        "symmetric eigenpairs: Jacobi did not converge in {max_sweeps} sweeps"
    ))
}

/// [`SymmetricEigenMethod::Jacobi`] on the unscaled `work`.
fn jacobi(
    mut work: Vec<f64>,
    mut vectors: Vec<f64>,
    n: usize,
    options: &JacobiOptions,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let frobenius = work.iter().map(|v| v * v).sum::<f64>().sqrt();
    let reference = |work: &[f64]| match options.reference {
        JacobiReference::Frobenius => frobenius,
        JacobiReference::Diagonal => (0..n)
            .map(|k| work[k * n + k] * work[k * n + k])
            .sum::<f64>()
            .sqrt(),
        JacobiReference::Absolute => 1.0,
    };
    let converged = |work: &[f64]| match options.pivot {
        JacobiPivot::Cyclic => {
            let off: f64 = (0..n)
                .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
                .map(|(p, q)| work[p * n + q].powi(2))
                .sum();
            off <= f64::MIN_POSITIVE || off.sqrt() <= options.tolerance * reference(work)
        }
        JacobiPivot::Largest => {
            let largest = (0..n)
                .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
                .map(|(p, q)| work[p * n + q].abs())
                .fold(0.0, f64::max);
            n < 2 || largest < options.tolerance * reference(work)
        }
    };
    let mut stopped = false;
    for _ in 0..options.max_iterations {
        if converged(&work) {
            stopped = true;
            break;
        }
        match options.pivot {
            JacobiPivot::Cyclic => {
                for p in 0..n {
                    for q in p + 1..n {
                        rotate_full(&mut work, &mut vectors, n, p, q);
                    }
                }
            }
            JacobiPivot::Largest => {
                let mut pivot = (0, 1, 0.0_f64);
                for p in 0..n {
                    for q in p + 1..n {
                        if work[p * n + q].abs() > pivot.2 {
                            pivot = (p, q, work[p * n + q].abs());
                        }
                    }
                }
                rotate_full(&mut work, &mut vectors, n, pivot.0, pivot.1);
            }
        }
    }
    if !stopped && options.cap == JacobiCap::Refuse && !converged(&work) {
        return Err(format!(
            "symmetric eigenpairs: Jacobi did not converge in {} iterations; raise max_iterations or choose JacobiCap::Return",
            options.max_iterations
        ));
    }
    let mut order: Vec<usize> = (0..n).collect();
    if options.order == EigenOrder::Ascending {
        order.sort_by(|&i, &j| work[i * n + i].total_cmp(&work[j * n + j]));
    }
    let values: Vec<f64> = order.iter().map(|&k| work[k * n + k]).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("symmetric eigenpairs: an eigenvalue is outside the finite range".into());
    }
    let columns = vectors
        .chunks_exact(n)
        .flat_map(|row| order.iter().map(move |&k| row[k]))
        .collect();
    Ok((values, columns))
}

/// The `(cosine, sine)` of the Jacobi rotation zeroing the off-diagonal `off` of the symmetric 2 x 2
/// `[[at_p, off], [off, at_q]]`: the smaller angle, `tan = sign(theta) / (|theta| + sqrt(theta^2 + 1))` with
/// `theta = (at_q - at_p) / (2 off)`; an exact tie takes the 45-degree turn. Shared by [`rotate_full`] and the
/// one-sided Jacobi SVD (`dense::svd`, where the 2 x 2 is the Gram matrix of two columns).
#[allow(clippy::float_cmp)] // an exact tie takes the 45-degree turn
pub(crate) fn jacobi_rotation(at_p: f64, at_q: f64, off: f64) -> (f64, f64) {
    let theta = (at_q - at_p) / (2.0 * off);
    let tangent = if theta == 0.0 {
        1.0
    } else {
        theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
    };
    let cosine = 1.0 / (tangent * tangent + 1.0).sqrt();
    (cosine, tangent * cosine)
}

/// One Jacobi rotation in the `(p, q)` plane zeroing `work[p][q]`, applied to the full matrix (rows then columns)
/// and accumulated into `vectors`' columns -- the arithmetic of the geometry crate's solver, kept for its callers.
fn rotate_full(work: &mut [f64], vectors: &mut [f64], n: usize, p: usize, q: usize) {
    let off = work[p * n + q];
    if off.abs() <= f64::MIN_POSITIVE {
        return;
    }
    let (cosine, sine) = jacobi_rotation(work[p * n + p], work[q * n + q], off);
    for row in work.chunks_exact_mut(n) {
        let (at_p, at_q) = (row[p], row[q]);
        row[p] = cosine * at_p - sine * at_q;
        row[q] = sine * at_p + cosine * at_q;
    }
    for k in 0..n {
        let (at_p, at_q) = (work[p * n + k], work[q * n + k]);
        work[p * n + k] = cosine * at_p - sine * at_q;
        work[q * n + k] = sine * at_p + cosine * at_q;
    }
    for row in vectors.chunks_exact_mut(n) {
        let (at_p, at_q) = (row[p], row[q]);
        row[p] = cosine * at_p - sine * at_q;
        row[q] = sine * at_p + cosine * at_q;
    }
}

// Mathematical notation of the Jacobi rotation.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn rotate(work: &mut [f64], vectors: &mut [f64], n: usize, p: usize, q: usize) {
    let (pp, qq, pq) = (p * n + p, q * n + q, p * n + q);
    let off = work[pq];
    let half_gap = 0.5 * (work[qq] - work[pp]);
    let t = if half_gap == 0.0 {
        1.0
    } else {
        half_gap.signum() * (off / (half_gap.abs() + half_gap.hypot(off)))
    };
    let c = 1.0 / t.hypot(1.0);
    let s = c * t;
    work[pp] -= t * off;
    work[qq] += t * off;
    work[pq] = 0.0;
    work[q * n + p] = 0.0;
    for k in 0..n {
        let (kp, kq) = (k * n + p, k * n + q);
        if k != p && k != q {
            let (x, y) = (work[kp], work[kq]);
            work[kp] = c * x - s * y;
            work[kq] = s * x + c * y;
            work[p * n + k] = work[kp];
            work[q * n + k] = work[kq];
        }
        let (x, y) = (vectors[kp], vectors[kq]);
        vectors[kp] = c * x - s * y;
        vectors[kq] = s * x + c * y;
    }
}

/// [`SymmetricEigenMethod::Tridiagonal`]: faer's self-adjoint eigensolve on the max-scaled lower triangle.
#[cfg(feature = "threaded")]
fn tridiagonal(matrix: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let largest = matrix.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let scale = if largest == 0.0 { 1.0 } else { largest };
    let scaled = faer::Mat::from_fn(n, n, |i, j| {
        if j <= i {
            matrix[i * n + j] / scale
        } else {
            0.0
        }
    });
    let eigen = scaled
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| format!("symmetric eigenpairs: the tridiagonal solve refused ({e:?})"))?;
    let (u, s) = (eigen.U(), eigen.S().column_vector());
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| s[i].total_cmp(&s[j]));
    let values: Vec<_> = order.iter().map(|&k| s[k] * scale).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("symmetric eigenpairs: an eigenvalue is outside the finite range".into());
    }
    let vectors = (0..n)
        .flat_map(|i| order.iter().map(move |&k| u[(i, k)]))
        .collect();
    Ok((values, vectors))
}

#[cfg(not(feature = "threaded"))]
fn tridiagonal(_matrix: &[f64], _n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    Err("UNSUPPORTED: SymmetricEigenMethod::Tridiagonal requires the `threaded` feature; select SymmetricEigenMethod::Jacobi for a thread-free build".into())
}

fn ordered(
    work: &[f64],
    vectors: &[f64],
    n: usize,
    scale: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| work[i * n + i].total_cmp(&work[j * n + j]));
    let values: Vec<_> = order.iter().map(|&i| scale * work[i * n + i]).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("symmetric eigenpairs: an eigenvalue is outside the finite range".into());
    }
    let columns = vectors
        .chunks_exact(n)
        .flat_map(|row| order.iter().map(move |&i| row[i]))
        .collect();
    Ok((values, columns))
}
