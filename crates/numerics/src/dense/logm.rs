//! The principal real matrix logarithm `logm` by the Schur form with inverse scaling and squaring (Al-Mohy and
//! Higham, SIAM Journal on Scientific Computing 34 (2012), C153-C169, doi:10.1137/110852553).
//!
//! `log A = 2^s log(A^(1/2^s))`: square roots of the complex Schur triangle bring it within `||X - I||_1 <= 1/4`,
//! where the odd series `log X = 2 atanh((X - I)(X + I)^-1)` replaces their adaptive Pade evaluation. The diagonal of
//! `X - I` is formed from the logarithms of the eigenvalues before any root is rounded, so small generators, widely
//! spread poles and defective (Jordan) blocks keep their digits. A real principal logarithm exists exactly when no
//! eigenvalue lies on the closed negative real axis, which is refused by name. It inverts `expm` on matrices whose
//! eigenvalues have imaginary parts in `(-pi, pi)`, and so recovers a continuous flow from its exact sampled
//! transition.

use core::fmt;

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

/// Why a matrix has no real principal logarithm here.
#[derive(Debug, Clone, PartialEq)]
pub enum LogmError {
    /// `a` does not hold `n * n` entries.
    Shape { len: usize, n: usize },
    /// An entry is NaN or infinite.
    NonFinite { index: usize },
    /// An eigenvalue on the closed negative real axis (zero included): no real principal logarithm.
    NoRealLogarithm { eigenvalue: f64 },
    /// The eigenvalues, or a square root iteration, did not converge.
    NotConverged { what: &'static str },
}

impl fmt::Display for LogmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { len, n } => write!(f, "logm needs {n} x {n} = {} entries, got {len}", n * n),
            Self::NonFinite { index } => write!(f, "logm: entry {index} is not finite"),
            Self::NoRealLogarithm { eigenvalue } => write!(
                f,
                "logm: the eigenvalue {eigenvalue} lies on the closed negative real axis, so no real principal \
                 logarithm exists (a sampled flow there needs a shorter period or a complex logarithm)"
            ),
            Self::NotConverged { what } => write!(f, "logm: the {what} did not converge; rescale the matrix"),
        }
    }
}

impl std::error::Error for LogmError {}

/// `128 eps n`, the relative round-off a residual of an `n x n` form may carry.
#[allow(clippy::cast_precision_loss)] // a dimension far below 2^52
fn roundoff(n: usize) -> f64 {
    128.0 * f64::EPSILON * n as f64
}

/// Square roots taken before the inverse scaling is refused.
const MAX_ROOTS: i32 = 64;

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

#[allow(clippy::default_trait_access)] // faer's generic parameter packs have no short names
/// Faer's public QZ with (A,I) gives Q* A Z=S and Q* Z=T. Thus
/// A=Z(T^-1 S)Z*, an ordinary unitary Schur form. Only Z is needed.
fn real_schur(matrix: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = matrix.nrows();
    let mut s = matrix.clone();
    let mut z = Mat::<f64>::identity(n, n);
    if (0..n).all(|j| (j + 1..n).all(|i| s[(i, j)] == 0.0)) {
        return (s, z);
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
    (s, z)
}

fn complexify(matrix: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
        c64::new(matrix[(i, j)], 0.0)
    })
}

#[allow(clippy::many_single_char_names)] // the 2 x 2 block [[., b], [c, .]] and its unitary basis
fn schur(matrix: &Mat<f64>) -> Result<(Mat<c64>, Mat<c64>), LogmError> {
    let n = matrix.nrows();
    let (s, z) = real_schur(matrix);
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
            return Err(LogmError::NotConverged {
                what: "split of a real Schur block",
            });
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
    if !finite(&defect) || norm(&defect) > roundoff(n) * norm(&input) {
        return Err(LogmError::NotConverged {
            what: "Schur form (residual bound)",
        });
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

/// The principal logarithm of the row-major real `n x n` matrix `a`. A mode on the closed negative real axis is
/// outside its domain, even where a nonprincipal real logarithm exists.
///
/// # Errors
/// [`LogmError`]: a wrong size, a non-finite entry, an eigenvalue on the closed negative real axis, or an iteration
/// that does not converge.
pub fn logm(a: &[f64], n: usize) -> Result<Vec<f64>, LogmError> {
    if n.checked_mul(n) != Some(a.len()) {
        return Err(LogmError::Shape { len: a.len(), n });
    }
    if let Some(index) = a.iter().position(|x| !x.is_finite()) {
        return Err(LogmError::NonFinite { index });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let identity = Mat::<c64>::identity(n, n);
    let matrix = Mat::from_fn(n, n, |i, j| a[i * n + j]);
    let close = norm(&(&complexify(&matrix) - &identity)) <= 0.25;
    if !close {
        // An exactly singular matrix can acquire a small positive Schur
        // diagonal through roundoff. Check the pivots, not their product.
        let lu = matrix.partial_piv_lu();
        if (0..n).any(|i| lu.U()[(i, i)] == 0.0) {
            return Err(LogmError::NoRealLogarithm { eigenvalue: 0.0 });
        }
    }
    let (mut root, basis) = if close {
        (complexify(&matrix), identity.clone())
    } else {
        schur(&matrix)?
    };
    if !close {
        if let Some(on_cut) = (0..n)
            .map(|i| root[(i, i)])
            .find(|l| l.im == 0.0 && l.re <= 0.0)
        {
            return Err(LogmError::NoRealLogarithm {
                eigenvalue: on_cut.re,
            });
        }
    }
    let logs: Vec<_> = (0..n).map(|i| root[(i, i)].ln()).collect();
    let mut delta = &root - &identity;
    let mut squarings = 0;
    while norm(&delta) > 0.25 {
        if squarings == MAX_ROOTS {
            return Err(LogmError::NotConverged {
                what: "inverse scaling (square roots)",
            });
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
            return Err(LogmError::NotConverged {
                what: "inverse scaling (a root left the finite range)",
            });
        }
    }

    // log(I+X)=2 atanh(X(2I+X)^-1). Here ||X||_1 <= 1/4 implies
    // ||Y||_1 <= 1/7. Omitted terms after degree 21 are below f64 roundoff.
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
        return Err(LogmError::NotConverged {
            what: "logarithm (it left the finite range)",
        });
    }
    let bound = roundoff(n) * norm(&log).max(1.0);
    if log
        .col_iter()
        .any(|column| column.iter().any(|x| x.im.abs() > bound))
    {
        return Err(LogmError::NotConverged {
            what: "logarithm (an imaginary residue)",
        });
    }
    let log = &log;
    Ok((0..n)
        .flat_map(|i| (0..n).map(move |j| log[(i, j)].re))
        .collect())
}
