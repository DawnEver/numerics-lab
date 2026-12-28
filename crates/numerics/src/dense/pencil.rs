//! Dense real descriptor pencils, reduced by QZ without forming an inverse of the mass matrix.
//!
//! `faer` supplies the generalized Schur form `(S, T) = (Qᴴ A Z, Qᴴ E Z)`; the paired eigenvectors are
//! back-substituted here. `faer` 0.24.4's own pass (`qz_to_gevd_cplx`, through `solve_shifted_1x1`) still
//! divides by a shifted diagonal it has already found below the perturbation floor, so a repeated
//! homogeneous eigenvalue whose shifted diagonal vanishes exactly -- the two algebraic modes of an RC
//! descriptor, or `A = 2I`, `E = I` -- comes back as `NaN` vectors. Here such a diagonal is replaced by the
//! floor, as LAPACK `ztgevc` does.
//!
//! The reduction is backward stable against the whole matrices, not against each entry, so a pencil whose rows are in
//! different units loses the small ones: the identity rows of `[[0, I], [-K, -C]]` beside a stiffness of 1e9. The pencil
//! is therefore balanced first, as Lemonnier and Van Dooren (2006) do, and its unknown rescaled with it.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::gevd::gen_hessenberg::{generalized_hessenberg, generalized_hessenberg_scratch};
use faer::linalg::gevd::qz_cplx::{hessenberg_to_qz, hessenberg_to_qz_scratch};
use faer::linalg::gevd::ComputeEigenvectors;
use faer::linalg::gevd::GeneralizedSchurParams;
use faer::{auto, c64, Mat, MatRef, Par};

/// One paired mode, with complex components stored as `[real, imaginary]`.
///
/// For the pencil `(A, E)`, the homogeneous eigenvalue is `alpha / beta`.
/// Zero `beta` with nonzero `alpha` is an infinite mode (an algebraic row of a singular `E`), a
/// result and not a failed solve; a caller reads it as such instead of dividing.
/// Both vectors have the same homogeneous value: `beta A r = alpha E r`,
/// `beta lᴴ A = alpha lᴴ E`. Each is unit 2-norm; no biorthogonal or participation normalization is imposed.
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

/// Largest column 1-norm of an upper-triangular matrix.
fn triangular_norm(m: MatRef<'_, c64>) -> f64 {
    (0..m.ncols())
        .map(|j| (0..=j).map(|i| m[(i, j)].norm()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Divide by a shifted diagonal, raised to `floor` when it vanishes below it (LAPACK `zlaln2`).
fn shifted_quotient(numerator: c64, diagonal: c64, floor: f64) -> c64 {
    if diagonal.norm() < floor {
        numerator / floor
    } else {
        numerator / diagonal
    }
}

/// Rescale a partial vector once a component grows past `1 / sqrt(MIN_POSITIVE)`, so a chain of
/// floored divisions (a defective eigenvalue) stays finite; the direction is all that is kept.
fn keep_finite(vector: &mut [c64], component: usize) {
    let size = vector[component].norm();
    if size > f64::MIN_POSITIVE.sqrt().recip() {
        for value in vector.iter_mut() {
            *value /= size;
        }
    }
}

/// The generalized Schur form `(S, T)` of a balanced pencil, `L A R = Q S Zᴴ` and `L E R = Q T Zᴴ`, its bases handed on
/// as `L Q` and `R Z`, which carry a Schur vector to the pencil as given.
struct Schur {
    s: Mat<c64>,
    t: Mat<c64>,
    q: Mat<c64>,
    z: Mat<c64>,
}

impl Schur {
    /// Entry `(i, j)` of `beta S - alpha T`, singular at the diagonal of the mode `(alpha, beta)`.
    fn shifted(&self, (alpha, beta): (c64, c64), i: usize, j: usize) -> c64 {
        beta * self.s[(i, j)] - alpha * self.t[(i, j)]
    }

    /// Floor of a shifted diagonal: rounding level of `|beta| |S| + |alpha| |T|` (LAPACK `ztgevc`).
    fn floor(&self, (alpha, beta): (c64, c64)) -> f64 {
        let size = beta.norm() * triangular_norm(self.s.as_ref())
            + alpha.norm() * triangular_norm(self.t.as_ref());
        (f64::EPSILON * size).max(f64::MIN_POSITIVE)
    }

    /// Right vector of the mode at diagonal `mode`: `(beta S - alpha T) y = 0` with `y[mode] = 1` and
    /// `y` zero below it, back-substituted upward; mapped back through `Z`.
    fn right(&self, pair: (c64, c64), mode: usize) -> Vec<[f64; 2]> {
        let floor = self.floor(pair);
        let mut y = vec![c64::new(0.0, 0.0); self.s.nrows()];
        y[mode] = c64::new(1.0, 0.0);
        for j in (0..mode).rev() {
            let sum: c64 = (j + 1..=mode)
                .map(|m| self.shifted(pair, j, m) * y[m])
                .sum();
            y[j] = shifted_quotient(-sum, self.shifted(pair, j, j), floor);
            keep_finite(&mut y, j);
        }
        unit(self.z.as_ref(), &y)
    }

    /// Left vector of the mode at diagonal `mode`: `wᴴ (beta S - alpha T) = 0` with `w[mode] = 1` and
    /// `w` zero above it, forward-substituted downward; mapped back through `Q`.
    fn left(&self, pair: (c64, c64), mode: usize) -> Vec<[f64; 2]> {
        let floor = self.floor(pair);
        let n = self.s.nrows();
        let mut w = vec![c64::new(0.0, 0.0); n];
        w[mode] = c64::new(1.0, 0.0);
        for j in mode + 1..n {
            let sum: c64 = (mode..j)
                .map(|m| self.shifted(pair, m, j).conj() * w[m])
                .sum();
            w[j] = shifted_quotient(-sum, self.shifted(pair, j, j).conj(), floor);
            keep_finite(&mut w, j);
        }
        unit(self.q.as_ref(), &w)
    }
}

/// Map a Schur-basis vector back through `basis` and normalize it to unit 2-norm.
fn unit(basis: MatRef<'_, c64>, schur: &[c64]) -> Vec<[f64; 2]> {
    let mapped: Vec<c64> = (0..basis.nrows())
        .map(|i| {
            schur
                .iter()
                .enumerate()
                .map(|(k, x)| basis[(i, k)] * x)
                .sum()
        })
        .collect();
    let size = mapped.iter().map(c64::norm_sqr).sum::<f64>().sqrt();
    mapped.into_iter().map(|c| packed(c / size)).collect()
}

/// The passes over rows, columns and the unknown that [`Balance::of`] makes at most.
const BALANCE_PASSES: usize = 32;

/// The diagonal scalings `L`, `R` and the unknown's unit `u` that make the rows and columns of `|L A R|^2 + |u L E R|^2`
/// alike in size and its two terms too. All are powers of two, so scaling rounds nothing: the pencil `(L A R, u L E R)`
/// has the eigenvalues over `u`, the right vectors `R^-1 x` and the left ones `L^-1 w`.
struct Balance {
    left: Vec<f64>,
    right: Vec<f64>,
    unit: f64,
}

impl Balance {
    fn of(a: &[f64], e: &[f64], n: usize) -> Self {
        let mut balance = Self {
            left: vec![1.0; n],
            right: vec![1.0; n],
            unit: 1.0,
        };
        for _ in 0..BALANCE_PASSES {
            let mut settled = true;
            for by_row in [true, false] {
                let mut sums = vec![0.0_f64; n];
                let mut terms = [0.0_f64; 2];
                for i in 0..n {
                    for j in 0..n {
                        let scale = balance.left[i] * balance.right[j];
                        let of_a = (scale * a[i * n + j]).powi(2);
                        let of_e = (scale * balance.unit * e[i * n + j]).powi(2);
                        sums[if by_row { i } else { j }] += of_a + of_e;
                        terms = [terms[0] + of_a, terms[1] + of_e];
                    }
                }
                let scales = if by_row {
                    &mut balance.left
                } else {
                    &mut balance.right
                };
                for (scale, sum) in scales.iter_mut().zip(sums) {
                    settled &= rescale(scale, sum, 1.0);
                }
                settled &= rescale(&mut balance.unit, terms[1], terms[0]);
            }
            if settled {
                break;
            }
        }
        balance
    }

    /// `(L A R, u L E R)`.
    fn apply(&self, a: &[f64], e: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.left.len();
        let scaled = |m: &[f64], unit: f64| {
            (m.iter().enumerate())
                .map(|(at, value)| value * self.left[at / n] * self.right[at % n] * unit)
                .collect()
        };
        (scaled(a, 1.0), scaled(e, self.unit))
    }
}

/// Multiplies `scale` by the power of two nearest `sqrt(target / sum)`, unless either is zero or the change is within
/// a factor of two; whether it was left alone.
fn rescale(scale: &mut f64, sum: f64, target: f64) -> bool {
    let factor = (0.5 * (target / sum).log2()).round();
    if !factor.is_finite() || factor.abs() < 1.0 {
        return true;
    }
    let next = *scale * factor.exp2();
    if !next.is_normal() {
        return true;
    }
    *scale = next;
    false
}

/// faer 0.24's QZ with its multishift sweeps and aggressive early deflation held off: from its blocking threshold
/// (n = 75) that path does not return on a regular pencil of exactly repeated eigenvalues (an isotropic rotor beam),
/// where the single-shift QZ, bounded at `30 n` sweeps, converges.
fn single_shift() -> GeneralizedSchurParams {
    let mut params: GeneralizedSchurParams = auto!(c64);
    params.blocking_threshold = usize::MAX;
    params
}

/// Reduce `(A, E)` to generalized Schur form: QR of `E`, Hessenberg-triangular reduction, then QZ.
fn schur(a: &[f64], e: &[f64], n: usize) -> Result<(Schur, Vec<(c64, c64)>), String> {
    let mut workspace = MemBuffer::try_new(StackReq::any_of(&[
        generalized_hessenberg_scratch::<c64>(n, auto!(c64)),
        hessenberg_to_qz_scratch::<c64>(n, Par::Seq, single_shift()),
    ]))
    .map_err(|_| "QZ workspace allocation refused; use a smaller dense pencil or more memory")?;
    let mass = Mat::from_fn(n, n, |i, j| c64::new(e[i * n + j], 0.0)).qr();
    let triangle = mass.R();
    let mut q = mass.compute_Q();
    let mut form = Schur {
        s: q.adjoint() * Mat::from_fn(n, n, |i, j| c64::new(a[i * n + j], 0.0)),
        t: Mat::from_fn(n, n, |i, j| {
            if i <= j {
                triangle[(i, j)]
            } else {
                c64::new(0.0, 0.0)
            }
        }),
        q: Mat::new(),
        z: Mat::identity(n, n),
    };
    generalized_hessenberg(
        form.s.as_mut(),
        form.t.as_mut(),
        Some(q.as_mut()),
        Some(form.z.as_mut()),
        Par::Seq,
        MemStack::new(&mut workspace),
        auto!(c64),
    );
    let mut alpha = Mat::<c64>::zeros(n, 1);
    let mut beta = Mat::<c64>::zeros(n, 1);
    loop {
        hessenberg_to_qz(
            form.s.as_mut(),
            form.t.as_mut(),
            Some(q.as_mut()),
            Some(form.z.as_mut()),
            alpha.col_mut(0),
            beta.col_mut(0),
            ComputeEigenvectors::Yes,
            Par::Seq,
            single_shift(),
            MemStack::new(&mut workspace),
        );
        let coupled = |s: &Mat<c64>| (1..n).filter(|&k| s[(k, k - 1)].norm() > 0.0).count();
        let left = coupled(&form.s);
        if left == 0 {
            break;
        }
        // faer ends a mode once its subdiagonal is within epsilon of the largest ENTRY, where the rounding of a long
        // pencil stands above it: the sweeps run out and the pairs above it are never written. LAPACK's `zhgeqz` takes
        // the Frobenius norm; so does this, and hands the pencil back.
        let negligible = f64::EPSILON * form.s.norm_l2();
        for k in 1..n {
            if form.s[(k, k - 1)].norm() <= negligible {
                form.s[(k, k - 1)] = c64::new(0.0, 0.0);
            }
        }
        if coupled(&form.s) == left {
            return Err(format!(
                "the QZ iteration did not converge: {left} of {n} modes stay coupled after 30 sweeps a mode; rescale \
                 the descriptor pencil"
            ));
        }
    }
    form.q = q;
    let pairs = (0..n).map(|k| (alpha[(k, 0)], beta[(k, 0)])).collect();
    Ok((form, pairs))
}

/// The generalized Schur form of a pencil admitted as finite, square and regular, with its eigenvalues; both empty for
/// `n = 0`.
fn regular_schur(a: &[f64], e: &[f64], n: usize) -> Result<(Schur, Vec<(c64, c64)>), String> {
    if n.checked_mul(n) != Some(a.len())
        || a.len() != e.len()
        || a.iter().chain(e).any(|x| !x.is_finite())
    {
        return Err("QZ requires two finite square matrices of the same declared dimension".into());
    }
    if n == 0 {
        let none = Mat::new;
        return Ok((
            Schur {
                s: none(),
                t: none(),
                q: none(),
                z: none(),
            },
            Vec::new(),
        ));
    }
    let balance = Balance::of(a, e, n);
    let (a, e) = &balance.apply(a, e);
    let frobenius = |m: &[f64]| m.iter().map(|x| x * x).sum::<f64>().sqrt();
    #[allow(clippy::cast_precision_loss)] // a dimension far below 2^52
    let rounding = f64::EPSILON * n as f64;
    let (a_level, e_level) = (rounding * frobenius(a), rounding * frobenius(e));
    let (mut form, mut pairs) = schur(a, e, n)?;
    if let Some(mode) = pairs
        .iter()
        .position(|pair| pair.0.norm() <= a_level && pair.1.norm() <= e_level)
    {
        return Err(format!(
            "QZ mode {mode} is indeterminate (alpha and beta both at rounding level): the descriptor \
             pencil is singular, det(sE - A) vanishes for every s; remove the redundant equation or \
             variable so the pencil is regular"
        ));
    }
    // Back to the pencil as given: `s = u s'`, and each basis mapped by its side's scaling.
    for (_, beta) in &mut pairs {
        *beta /= balance.unit;
    }
    for column in form.t.col_iter_mut() {
        for value in column.iter_mut() {
            *value /= balance.unit;
        }
    }
    for (basis, scales) in [(&mut form.q, &balance.left), (&mut form.z, &balance.right)] {
        for (i, scale) in scales.iter().enumerate() {
            for value in basis.row_mut(i).iter_mut() {
                *value *= *scale;
            }
        }
    }
    Ok((form, pairs))
}

/// One homogeneous eigenvalue `(alpha, beta)`, each `[real, imaginary]`; the eigenvalue is `alpha / beta`.
pub type HomogeneousPair = ([f64; 2], [f64; 2]);

/// The homogeneous eigenvalues of the row-major, real square matrices `A` and `E`, in QZ order, without the
/// back-substitution of any vector: for a sweep that reads only the spectrum. The reduction and its refusals are those
/// of [`generalized_modes`]; it still accumulates its transformations, because faer 0.24's reduction without them
/// returns `alpha = beta = 0` on regular pencils it otherwise solves (a 64-dof rotor beam).
///
/// # Errors
/// As [`generalized_modes`], vectors aside.
pub fn generalized_eigenvalues(
    a: &[f64],
    e: &[f64],
    n: usize,
) -> Result<Vec<HomogeneousPair>, String> {
    let (_, pairs) = regular_schur(a, e, n)?;
    pairs
        .into_iter()
        .enumerate()
        .map(|(mode, (alpha, beta))| {
            if alpha.is_finite() && beta.is_finite() {
                Ok((packed(alpha), packed(beta)))
            } else {
                Err(nonfinite(mode))
            }
        })
        .collect()
}

fn nonfinite(mode: usize) -> String {
    format!("QZ mode {mode} has nonfinite coefficients or vectors; rescale the descriptor pencil")
}

/// Compute paired left and right modes of row-major, real square matrices `A` and `E`.
///
/// Modes are returned in QZ order. Singular `E` is admissible when the pencil is regular: each
/// algebraic mode comes back infinite (`beta = 0`). An ordinary nonsymmetric matrix uses identity `E`.
///
/// # Errors
/// Refuses non-square or nonfinite inputs, inaccessible QZ workspace, a singular pencil
/// (`det(sE - A)` identically zero, seen as a mode with `alpha` and `beta` both at rounding level of
/// `A` and `E`), or nonfinite coefficients or vectors.
pub fn generalized_modes(a: &[f64], e: &[f64], n: usize) -> Result<Vec<PencilMode>, String> {
    let (form, pairs) = regular_schur(a, e, n)?;
    pairs
        .into_iter()
        .enumerate()
        .map(|(mode, pair)| {
            let (alpha, beta) = (packed(pair.0), packed(pair.1));
            let (left, right) = (form.left(pair, mode), form.right(pair, mode));
            if [alpha, beta]
                .iter()
                .chain(&left)
                .chain(&right)
                .flatten()
                .any(|x| !x.is_finite())
            {
                return Err(nonfinite(mode));
            }
            Ok(PencilMode {
                alpha,
                beta,
                left,
                right,
            })
        })
        .collect()
}
