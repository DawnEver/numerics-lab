//! Dense real descriptor pencils, reduced by QZ without forming an inverse of the mass matrix.
//!
//! `faer` supplies the Hessenberg-triangular form and [`super::qz`] the generalized Schur form `(S, T) = (Qᴴ A Z, Qᴴ E Z)`
//! of it; the paired eigenvectors are back-substituted here. `faer` 0.24.4's own pass (`qz_to_gevd_cplx`, through `solve_shifted_1x1`) still
//! divides by a shifted diagonal it has already found below the perturbation floor, so a repeated
//! homogeneous eigenvalue whose shifted diagonal vanishes exactly -- the two algebraic modes of an RC
//! descriptor, or `A = 2I`, `E = I` -- comes back as `NaN` vectors. Here such a diagonal is replaced by the
//! floor, as LAPACK `ztgevc` does.
//!
//! The reduction is backward stable against the whole matrices, not against each entry, so a pencil whose rows are in
//! different units loses the small ones: the identity rows of `[[0, I], [-K, -C]]` beside a stiffness of 1e9. The pencil
//! is therefore balanced first, and its unknown rescaled with it.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::gevd::gen_hessenberg::{generalized_hessenberg, generalized_hessenberg_scratch};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::{auto, c64, Mat, MatRef, Par, Spec};

use super::qz::Pair;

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

/// Read as the generalized Schur form of a balanced pencil, `L A R = Q S Zᴴ` and `L E R = Q T Zᴴ`, its bases handed on as
/// `L Q` and `R Z`, which carry a Schur vector to the pencil as given.
impl Pair {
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

/// The passes over rows and columns that [`Balance::of`] makes at most; a few settle a pencil of hundreds.
const BALANCE_PASSES: usize = 100;

/// The diagonal scalings `L`, `R` and the unknown's unit `u` that make the nonzero entries of every row and of every
/// column of `L A R` and `u L E R` together, and those of `u L E R` alone, one in the root mean square; each pass is
/// exact in the rows, then in the columns. All are powers of two, so scaling rounds nothing: the pencil
/// `(L A R, u L E R)` has the eigenvalues over `u`, the right vectors `R^-1 x` and the left ones `L^-1 w`.
///
/// Such a scaling exists for every pencil: a scaling to given sums of squares of rows and columns does wherever some
/// matrix of the same zeros has them (Menon 1968), and that of ones has these. Rows and columns of EQUAL norm do not
/// always: where an entry lies on no permutation without a zero (an algebraic unknown no other equation reads), the
/// search for them runs off until the finite eigenvalues drown in the rounding of the rest. The mean of the logarithms
/// (Ward 1981) exists always too, but hardly sees one large entry (the inertia of a disk on a finely cut shaft), whose
/// rounding then keeps the small modes from ending.
struct Balance {
    left: Vec<f64>,
    right: Vec<f64>,
    unit: f64,
}

/// The root mean square of `count` values held by their binary logarithms: the largest, and the sum of squares over its.
#[derive(Clone, Copy)]
struct RootMeanSquare {
    largest: f64,
    squares: f64,
    count: f64,
}

impl RootMeanSquare {
    const NONE: Self = Self {
        largest: f64::NEG_INFINITY,
        squares: 0.0,
        count: 0.0,
    };

    fn add(&mut self, log: f64) {
        if log > self.largest {
            self.squares *= (2.0 * (self.largest - log)).exp2();
            self.largest = log;
        }
        self.squares += (2.0 * (log - self.largest)).exp2();
        self.count += 1.0;
    }

    /// Its binary logarithm, zero for none.
    fn log(self) -> f64 {
        if self.count > 0.0 {
            self.largest + 0.5 * (self.squares / self.count).log2()
        } else {
            0.0
        }
    }
}

impl Balance {
    fn of(a: &[f64], e: &[f64], n: usize) -> Self {
        let entries: Vec<(usize, usize, f64, bool)> = [(a, false), (e, true)]
            .into_iter()
            .flat_map(|(term, of_e)| {
                (term.iter().enumerate())
                    .filter(|(_, value)| **value != 0.0)
                    .map(move |(at, value)| (at / n, at % n, value.abs().log2(), of_e))
            })
            .collect();
        let [mut left, mut right] = [vec![0.0_f64; n], vec![0.0_f64; n]];
        let mut unit = 0.0_f64;
        for _ in 0..BALANCE_PASSES {
            let mut moved = 0.0_f64;
            for by_row in [true, false] {
                let mut sizes = vec![RootMeanSquare::NONE; n];
                for &(i, j, size, of_e) in &entries {
                    let other = if by_row { right[j] } else { left[i] };
                    sizes[if by_row { i } else { j }]
                        .add(size + other + if of_e { unit } else { 0.0 });
                }
                let scales = if by_row { &mut left } else { &mut right };
                for (scale, size) in scales.iter_mut().zip(sizes) {
                    let next = -size.log();
                    moved = moved.max((next - *scale).abs());
                    *scale = next;
                }
                let mut of_unit = RootMeanSquare::NONE;
                for &(i, j, size, _) in entries.iter().filter(|entry| entry.3) {
                    of_unit.add(size + left[i] + right[j]);
                }
                let next = -of_unit.log();
                moved = moved.max((next - unit).abs());
                unit = next;
            }
            // What the rounding to powers of two leaves anyway is a factor of `sqrt 2`.
            if moved < 0.1 {
                break;
            }
        }
        let power = |scale: f64| scale.round().exp2();
        Self {
            left: left.into_iter().map(power).collect(),
            right: right.into_iter().map(power).collect(),
            unit: power(unit),
        }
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

/// Reduce `(A, E)` to generalized Schur form: QR of `E`, Hessenberg-triangular reduction, then QZ.
fn schur(a: &[f64], e: &[f64], n: usize) -> Result<(Pair, Vec<(c64, c64)>), String> {
    // The QR of `E` beside `A` and the identity leaves `Qᴴ A` and `Qᴴ` in their places. On one thread, as the sweeps are:
    // faer's own `qr` takes every one of the machine, whose handing over of so small a block outlasts the rest by far.
    let (rows, columns) = (n, 3 * n);
    let block = recommended_block_size::<c64>(rows, columns);
    let mut workspace = MemBuffer::try_new(StackReq::any_of(&[
        qr_in_place_scratch::<c64>(rows, columns, block, Par::Seq, Spec::default()),
        generalized_hessenberg_scratch::<c64>(n, auto!(c64)),
    ]))
    .map_err(|_| "QZ workspace allocation refused; use a smaller dense pencil or more memory")?;
    let mut beside = Mat::from_fn(rows, columns, |i, j| {
        let value = match (j / n, j % n) {
            (0, j) => e[i * n + j],
            (1, j) => a[i * n + j],
            (_, j) => f64::from(u8::from(i == j)),
        };
        c64::new(value, 0.0)
    });
    qr_in_place(
        beside.as_mut(),
        Mat::zeros(block, n).as_mut(),
        Par::Seq,
        MemStack::new(&mut workspace),
        Spec::default(),
    );

    let mut form = Pair {
        s: beside.submatrix(0, n, n, n).to_owned(),
        t: Mat::from_fn(n, n, |i, j| {
            if i <= j {
                beside[(i, j)]
            } else {
                c64::new(0.0, 0.0)
            }
        }),
        q: beside.submatrix(0, 2 * n, n, n).adjoint().to_owned(),
        z: Mat::identity(n, n),
    };
    generalized_hessenberg(
        form.s.as_mut(),
        form.t.as_mut(),
        Some(form.q.as_mut()),
        Some(form.z.as_mut()),
        Par::Seq,
        MemStack::new(&mut workspace),
        auto!(c64),
    );
    form.reduce().map_err(|mode| {
        format!(
            "the QZ iteration did not converge: mode {mode} of {n} stays coupled after 30 sweeps a mode; rescale the \
             descriptor pencil"
        )
    })?;
    let pairs = (0..n).map(|k| (form.s[(k, k)], form.t[(k, k)])).collect();
    Ok((form, pairs))
}

/// The generalized Schur form of a pencil admitted as finite, square and regular, with its eigenvalues; both empty for
/// `n = 0`.
fn regular_schur(a: &[f64], e: &[f64], n: usize) -> Result<(Pair, Vec<(c64, c64)>), String> {
    if n.checked_mul(n) != Some(a.len())
        || a.len() != e.len()
        || a.iter().chain(e).any(|x| !x.is_finite())
    {
        return Err("QZ requires two finite square matrices of the same declared dimension".into());
    }
    if n == 0 {
        let none = Mat::new;
        return Ok((
            Pair {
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
/// of [`generalized_modes`].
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
