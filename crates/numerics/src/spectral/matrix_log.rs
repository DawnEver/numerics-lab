//! A real principal matrix logarithm by inverse scaling and squaring.
//!
//! This uses the Schur approach of Al-Mohy and Higham,
//! SIAM J. Sci. Comput. 34 (2012), C153–C169, doi:10.1137/110852553.
//! A norm-controlled atanh series replaces their adaptive Padé evaluation.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::{
    c64,
    linalg::{
        evd::{hessenberg, ComputeEigenvectors},
        gevd::{qz_real, GeneralizedSchurParams},
        householder,
        qr::no_pivoting,
        solvers::Solve,
    },
    Col, Conj, Mat, Par, Scale,
};

fn norm(matrix: &Mat<c64>) -> f64 {
    matrix
        .col_iter()
        .map(|column| column.iter().map(|x| x.norm()).sum())
        .fold(0.0, f64::max)
}

fn finite(matrix: &Mat<c64>) -> bool {
    matrix
        .col_iter()
        .all(|col| col.iter().all(|x| x.is_finite()))
}

/// Faer's public QZ with (A,I) gives Q* A Z=S and Q* Z=T. Thus
/// A=Z(T⁻¹S)Z*, an ordinary unitary Schur form. Only Z is needed.
fn real_schur(matrix: &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String> {
    let n = matrix.nrows();
    let mut s = matrix.clone();
    let mut z = Mat::<f64>::identity(n, n);
    if (0..n).all(|j| (j + 1..n).all(|i| s[(i, j)] == 0.0)) {
        return Ok((s, z));
    }
    let par = Par::Seq;
    let bs = no_pivoting::factor::recommended_block_size::<f64>(n - 1, n - 1);
    let hess = Default::default();
    let qz: GeneralizedSchurParams = faer::auto!(f64);
    let req = StackReq::any_of(&[
        hessenberg::hessenberg_in_place_scratch(n, bs, par, hess),
        householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<f64>(
            n - 1,
            bs,
            n - 1,
        ),
        qz_real::hessenberg_to_qz_scratch::<f64>(n, par, qz),
    ]);
    let mut memory = MemBuffer::new(req);
    let stack = MemStack::new(&mut memory);
    let mut householder = Mat::<f64>::zeros(bs, n - 1);
    hessenberg::hessenberg_in_place(s.as_mut(), householder.as_mut(), par, stack, hess);
    householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
        s.as_ref().submatrix(1, 0, n - 1, n - 1),
        householder.as_ref(),
        Conj::No,
        z.as_mut().submatrix_mut(1, 1, n - 1, n - 1),
        par,
        stack,
    );
    for j in 0..n {
        for i in j + 2..n {
            s[(i, j)] = 0.0;
        }
    }
    let mut t = Mat::<f64>::identity(n, n);
    qz_real::hessenberg_to_qz(
        s.as_mut(),
        t.as_mut(),
        None,
        Some(z.as_mut()),
        Col::<f64>::zeros(n).as_mut(),
        Col::<f64>::zeros(n).as_mut(),
        Col::<f64>::zeros(n).as_mut(),
        ComputeEigenvectors::Yes,
        par,
        qz,
        stack,
    );
    t.solve_upper_triangular_in_place(&mut s);
    Ok((s, z))
}

fn complexify(matrix: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
        c64::new(matrix[(i, j)], 0.0)
    })
}

fn schur(matrix: &Mat<f64>) -> Result<(Mat<c64>, Mat<c64>), String> {
    let n = matrix.nrows();
    let (s, z) = real_schur(matrix)?;
    let mut basis = Mat::<c64>::identity(n, n);
    let mut pairs = Vec::new();
    let mut i = 0;
    while i + 1 < n {
        let j = i + 1;
        let c = s[(j, i)];
        if c == 0.0 {
            i += 1;
            continue;
        }
        let b = s[(i, j)];
        let mean = 0.5 * s[(i, i)] + 0.5 * s[(j, j)];
        let diff = 0.5 * s[(i, i)] - 0.5 * s[(j, j)];
        let magnitude = if b.is_sign_positive() == c.is_sign_positive() {
            0.0
        } else {
            b.abs().sqrt() * c.abs().sqrt()
        };
        let eta = (magnitude - diff.abs()).sqrt() * (magnitude + diff.abs()).sqrt();
        if !eta.is_finite() || eta == 0.0 {
            return Err("principal matrix logarithm found an unresolved real Schur block".into());
        }
        let centered = c64::new(diff, 0.0);
        let eig = c64::new(0.0, eta);
        let (x, y) = if b.abs() >= c.abs() {
            (c64::new(b, 0.0), eig - centered)
        } else {
            (eig + centered, c64::new(c, 0.0))
        };
        let length = x.norm().hypot(y.norm());
        let (x, y) = (x / length, y / length);
        let (u, v) = (-y.conj(), x.conj());
        basis[(i, i)] = x;
        basis[(j, i)] = y;
        basis[(i, j)] = u;
        basis[(j, j)] = v;
        // Do not mix the common (possibly large) real part into the off
        // diagonal: a near-cut normal pair needs accuracy on its small gap.
        let off = x.conj() * (centered * u + b * v) + y.conj() * (c * u - centered * v);
        pairs.push((i, c64::new(mean, eta), off));
        i += 2;
    }
    let mut triangle = (basis.adjoint() * complexify(&s)) * &basis;
    let unitary = complexify(&z) * &basis;
    for (i, lambda, off) in pairs {
        triangle[(i, i)] = lambda;
        triangle[(i + 1, i + 1)] = lambda.conj();
        triangle[(i, i + 1)] = off;
    }
    for j in 0..n {
        for i in j + 1..n {
            triangle[(i, j)] = c64::ZERO;
        }
    }
    let input = complexify(matrix);
    let defect = &(&input * &unitary) - &(&unitary * &triangle);
    if !finite(&defect) || norm(&defect) > 128.0 * f64::EPSILON * n as f64 * norm(&input) {
        return Err("principal matrix logarithm Schur form failed its residual bound".into());
    }
    Ok((triangle, unitary))
}

fn triangular_root(matrix: &Mat<c64>) -> Mat<c64> {
    let n = matrix.nrows();
    let mut root = Mat::<c64>::zeros(n, n);
    for i in 0..n {
        root[(i, i)] = matrix[(i, i)].sqrt();
    }
    for width in 1..n {
        for i in 0..n - width {
            let j = i + width;
            let sum = (i + 1..j).map(|k| root[(i, k)] * root[(k, j)]).sum::<c64>();
            root[(i, j)] = (matrix[(i, j)] - sum) / (root[(i, i)] + root[(j, j)]);
        }
    }
    root
}

fn expm1(z: c64) -> c64 {
    let (s, c) = z.im.sin_cos();
    c64::new(
        z.re.exp_m1() * c - 2.0 * (z.im * 0.5).sin().powi(2),
        z.re.exp() * s,
    )
}

/// Row-major logarithm of a finite real square matrix, with the principal
/// branch. A mode on the closed negative real axis is outside that domain,
/// even when a nonprincipal real logarithm would exist.
pub fn real_principal_log(values: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if n.checked_mul(n) != Some(values.len()) || values.iter().any(|v| !v.is_finite()) {
        return Err("a principal matrix logarithm requires a finite square matrix".into());
    }
    if values.is_empty() {
        return Ok(Vec::new());
    }
    let identity = Mat::<c64>::identity(n, n);
    let matrix = Mat::from_fn(n, n, |i, j| values[i * n + j]);
    let close = norm(&(&complexify(&matrix) - &identity)) <= 0.25;
    if !close {
        // An exactly singular matrix can acquire a small positive Schur
        // diagonal through roundoff. Check the pivots, not their product.
        let lu = matrix.partial_piv_lu();
        if (0..n).any(|i| lu.U()[(i, i)] == 0.0) {
            return Err("singular matrix has no real principal matrix logarithm".into());
        }
    }
    let (mut root, basis) = if close {
        (complexify(&matrix), identity.clone())
    } else {
        schur(&matrix)?
    };
    if !close && (0..n).any(|i| root[(i, i)].im == 0.0 && root[(i, i)].re <= 0.0) {
        return Err(
            "singular or nonpositive real mode has no real principal matrix logarithm".into(),
        );
    }
    let logs: Vec<_> = (0..n).map(|i| root[(i, i)].ln()).collect();
    let mut delta = &root - &identity;
    let mut squarings = 0;
    while norm(&delta) > 0.25 {
        if squarings == 64 {
            return Err(
                "principal matrix logarithm could not scale the map into its convergence ball"
                    .into(),
            );
        }
        root = triangular_root(&root);
        squarings += 1;
        delta = root.clone();
        for i in 0..n {
            // Form root minus one before rounding the root itself. Otherwise
            // restoring the scaling amplifies cancellation on the diagonal.
            delta[(i, i)] = expm1(logs[i] * 2.0_f64.powi(-squarings));
        }
        if !finite(&delta) {
            return Err("principal matrix logarithm inverse scaling is non-finite".into());
        }
    }

    // log(I+X)=2 atanh(X(2I+X)^-1). Here ||X||₁ <= 1/4 implies
    // ||Y||₁ <= 1/7. Omitted terms after degree 21 are below f64 roundoff.
    let y = (&identity * Scale(c64::new(2.0, 0.0)) + &delta)
        .partial_piv_lu()
        .solve(&delta);
    let square = &y * &y;
    let mut power = y.clone();
    let mut sum = y;
    for k in 1..=10 {
        power = &power * &square;
        sum = &sum + &power * Scale(c64::new(1.0 / f64::from(2 * k + 1), 0.0));
    }
    let log =
        &(&basis * &sum) * basis.adjoint() * Scale(c64::new(2.0_f64.powi(squarings + 1), 0.0));
    if !finite(&log) {
        return Err("principal matrix logarithm is non-finite".into());
    }
    let bound = 128.0 * f64::EPSILON * n as f64 * norm(&log).max(1.0);
    if log
        .col_iter()
        .any(|column| column.iter().any(|x| x.im.abs() > bound))
    {
        return Err("discrete map does not resolve a finite real principal logarithm".into());
    }
    let log = &log;
    Ok((0..n)
        .flat_map(|i| (0..n).map(move |j| log[(i, j)].re))
        .collect())
}
