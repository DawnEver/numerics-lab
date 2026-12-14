//! Linear time-invariant state space `(A, B, C, D)`: realization of a transfer function, exact zero-order-hold
//! discretization, interconnection and frequency response.
//!
//! `(A, B, C, D)` are row-major, `n` states, `m` inputs, `p` outputs. Continuous: `dx/dt = A x + B u`; discrete:
//! `x[k+1] = A x[k] + B u[k]`; both output `y = C x + D u`. The state is the caller's, passed in and out.
//!
//! - A transfer function `num(s)/den(s)` (descending powers, `2s + 3` is `[2, 3]`) realizes in controllable
//!   canonical form ([`transfer_function`]): `den` normalized to a monic `[1, a1..an]`, `A` the companion matrix
//!   (ones on the superdiagonal, last row `[-an .. -a1]`), `B = e_n`, `D = b0`, `C = [bn - an b0 .. b1 - a1 b0]`.
//!   A numerator's leading zeros are not a degree; an improper `num` and a zero-leading `den` are refused.
//! - A continuous system discretizes EXACTLY under a zero-order hold ([`StateSpace::zoh`], [`zoh_flow`]) by Van
//!   Loan's block exponential `expm([[A, B], [0, 0]] T) = [[Phi, Gamma], [0, I]]`: `x[k+1] = Phi x[k] + Gamma u[k]`.
//! - Interconnection (`series`, `parallel`, `feedback`) is block-matrix algebra on the state union `[x1; x2]`;
//!   feedback solves its algebraic loop `(I - s D1 D2)` once and refuses an ill-posed one.
//! - The transfer matrix at a complex point `G(s) = C (s I - A)^-1 B + D` ([`StateSpace::transfer_at`]) solves the
//!   real `2n` block `[[Re s I - A, -Im s I], [Im s I, Re s I - A]]`; `s = j w` is the continuous frequency
//!   response, `z = e^(j w T)` the discrete one, `s = 0` / `z = 1` the DC gain. [`StateSpace::bode`] reads it on a
//!   grid as magnitude (dB) and phase (degrees, unwrapped along the grid).

use core::fmt;

use faer::c64;

use crate::dense::{expm, DenseLu};

/// Why a state space, or an operation on one, is refused.
#[derive(Debug, Clone, PartialEq)]
pub enum StateSpaceError {
    /// A matrix or vector has the wrong number of entries.
    Width {
        what: &'static str,
        expected: usize,
        found: usize,
    },
    /// A dimension that must be positive is zero.
    Empty { what: &'static str },
    /// An entry is NaN or infinite.
    NonFinite {
        what: &'static str,
        element: usize,
        value: f64,
    },
    /// A size product overflows `usize`.
    MatrixShape { rows: usize, cols: usize },
    /// `deg num > deg den`: no proper realization.
    Improper {
        numerator_degree: usize,
        denominator_degree: usize,
    },
    /// A leading coefficient is zero.
    LeadingZero { what: &'static str },
    /// A sample period that is not finite and positive.
    SampleTime { period: f64 },
    /// The block exponential of the zero-order hold refused.
    Discretization { period: f64, cause: String },
    /// A linear solve is singular.
    Singular { what: &'static str },
}

impl fmt::Display for StateSpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Width { what, expected, found } => write!(f, "{what} needs {expected} entries, got {found}"),
            Self::Empty { what } => write!(f, "{what} must not be empty"),
            Self::NonFinite { what, element, value } => write!(f, "{what} entry {element} is not finite ({value})"),
            Self::MatrixShape { rows, cols } => write!(f, "a {rows} x {cols} matrix overflows the address space"),
            Self::Improper { numerator_degree, denominator_degree } => write!(
                f,
                "an improper transfer function (numerator degree {numerator_degree} > denominator degree \
                 {denominator_degree}) has no state-space realization: add the missing poles"
            ),
            Self::LeadingZero { what } => write!(f, "the leading coefficient of the {what} is zero: drop it"),
            Self::SampleTime { period } => write!(f, "a sample period must be finite and positive, got {period}"),
            Self::Discretization { period, cause } => {
                write!(f, "the zero-order hold at period {period} refused: {cause}")
            }
            Self::Singular { what } => write!(f, "the {what} is singular"),
        }
    }
}

impl std::error::Error for StateSpaceError {}

fn finite(what: &'static str, v: &[f64]) -> Result<(), StateSpaceError> {
    match v.iter().position(|x| !x.is_finite()) {
        Some(element) => Err(StateSpaceError::NonFinite {
            what,
            element,
            value: v[element],
        }),
        None => Ok(()),
    }
}

fn sized(what: &'static str, v: &[f64], rows: usize, cols: usize) -> Result<(), StateSpaceError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(StateSpaceError::MatrixShape { rows, cols })?;
    if v.len() == expected {
        Ok(())
    } else {
        Err(StateSpaceError::Width {
            what,
            expected,
            found: v.len(),
        })
    }
}

fn period_ok(period: f64) -> Result<(), StateSpaceError> {
    if period.is_finite() && period > 0.0 {
        Ok(())
    } else {
        Err(StateSpaceError::SampleTime { period })
    }
}

/// The exact zero-order-hold pair `(Phi, Gamma)` of the flow `x' = A x + B u` (row-major `A` `n x n`, `B` `n x m`)
/// held over `period`: `expm([[A, B], [0, 0]] period) = [[Phi, Gamma], [0, I]]`.
///
/// # Errors
/// `SampleTime`; `Width` (a matrix of the wrong size, named `A` or `B`); `MatrixShape`; `Discretization` (the
/// block exponential refused, its cause named).
pub fn zoh_flow(
    a: &[f64],
    b: &[f64],
    n: usize,
    m: usize,
    period: f64,
) -> Result<(Vec<f64>, Vec<f64>), StateSpaceError> {
    period_ok(period)?;
    sized("A", a, n, n)?;
    sized("B", b, n, m)?;
    if n == 0 {
        return Ok((vec![], vec![]));
    }
    let width = n
        .checked_add(m)
        .ok_or(StateSpaceError::MatrixShape { rows: n, cols: m })?;
    let cells = width
        .checked_mul(width)
        .ok_or(StateSpaceError::MatrixShape {
            rows: width,
            cols: width,
        })?;
    let mut big = vec![0.0; cells];
    for r in 0..n {
        for c in 0..n {
            big[r * width + c] = a[r * n + c] * period;
        }
        for c in 0..m {
            big[r * width + n + c] = b[r * m + c] * period;
        }
    }
    let ex = expm(&big, width).map_err(|why| StateSpaceError::Discretization {
        period,
        cause: why.to_string(),
    })?;
    let phi = (0..n)
        .flat_map(|r| ex[r * width..r * width + n].to_vec())
        .collect();
    let gamma = (0..n)
        .flat_map(|r| ex[r * width + n..(r + 1) * width].to_vec())
        .collect();
    Ok((phi, gamma))
}

/// A linear system `(A, B, C, D)`, read continuously or at discrete hits.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpace {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    n: usize,
    m: usize,
    p: usize,
}

/// `M v` for a row-major `rows x v.len()` matrix, summed in column order.
fn product(mat: &[f64], v: &[f64], rows: usize) -> Vec<f64> {
    (0..rows)
        .map(|i| {
            mat[i * v.len()..(i + 1) * v.len()]
                .iter()
                .zip(v)
                .map(|(x, y)| x * y)
                .sum()
        })
        .collect()
}

/// `lhs (rows x inner) * rhs (inner x cols)`, row-major.
fn matmul(lhs: &[f64], rhs: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for row in 0..rows {
        for mid in 0..inner {
            let entry = lhs[row * inner + mid];
            for col in 0..cols {
                out[row * cols + col] += entry * rhs[mid * cols + col];
            }
        }
    }
    out
}

/// Row-major block matrix from a grid of blocks, each `rows[i] x cols[j]` (a `None` block is zero).
fn blocks(grid: &[&[Option<&[f64]>]], rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let width: usize = cols.iter().sum();
    let mut out = vec![0.0; rows.iter().sum::<usize>() * width];
    let mut r0 = 0;
    for (bi, row) in grid.iter().enumerate() {
        let mut c0 = 0;
        for (bj, block) in row.iter().enumerate() {
            if let Some(m) = block {
                for i in 0..rows[bi] {
                    for j in 0..cols[bj] {
                        out[(r0 + i) * width + c0 + j] = m[i * cols[bj] + j];
                    }
                }
            }
            c0 += cols[bj];
        }
        r0 += rows[bi];
    }
    out
}

/// Magnitude and phase of a transfer matrix on a frequency grid (see [`StateSpace::bode`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Bode {
    /// `20 log10 |G_ij(w_k)|`, entry-major: `[i * m + j][k]`.
    pub magnitude_db: Vec<Vec<f64>>,
    /// `arg G_ij(w_k)` in degrees, unwrapped along the grid (no jump above 180 between neighbours).
    pub phase_deg: Vec<Vec<f64>>,
}

impl StateSpace {
    /// A state space from row-major `A` (`n x n`), `B` (`n x m`), `C` (`p x n`) and `D` (`p x m`, or one value
    /// expanded to every entry).
    ///
    /// # Errors
    /// `Empty` (`m` or `p` zero); `Width` (a matrix of the wrong size, named); `MatrixShape`; `NonFinite`.
    #[allow(
        clippy::many_single_char_names,
        reason = "the four matrices A B C D and their sizes n m p"
    )]
    pub fn new(
        a: Vec<f64>,
        b: Vec<f64>,
        c: Vec<f64>,
        d: Vec<f64>,
        n: usize,
        m: usize,
        p: usize,
    ) -> Result<Self, StateSpaceError> {
        if m == 0 {
            return Err(StateSpaceError::Empty {
                what: "state-space inputs",
            });
        }
        if p == 0 {
            return Err(StateSpaceError::Empty {
                what: "state-space outputs",
            });
        }
        sized("state-space A", &a, n, n)?;
        sized("state-space B", &b, n, m)?;
        sized("state-space C", &c, p, n)?;
        let d = if d.len() == 1 {
            vec![
                d[0];
                p.checked_mul(m)
                    .ok_or(StateSpaceError::MatrixShape { rows: p, cols: m })?
            ]
        } else {
            d
        };
        sized("state-space D", &d, p, m)?;
        for (what, v) in [
            ("state-space A", &a),
            ("state-space B", &b),
            ("state-space C", &c),
            ("state-space D", &d),
        ] {
            finite(what, v)?;
        }
        Ok(Self {
            a,
            b,
            c,
            d,
            n,
            m,
            p,
        })
    }

    #[must_use]
    pub fn states(&self) -> usize {
        self.n
    }
    #[must_use]
    pub fn inputs(&self) -> usize {
        self.m
    }
    #[must_use]
    pub fn outputs(&self) -> usize {
        self.p
    }
    #[must_use]
    pub fn a(&self) -> &[f64] {
        &self.a
    }
    #[must_use]
    pub fn b(&self) -> &[f64] {
        &self.b
    }
    #[must_use]
    pub fn c(&self) -> &[f64] {
        &self.c
    }
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.d
    }

    /// Whether the input feeds the output through (`D` has a nonzero entry).
    #[must_use]
    pub fn feedthrough(&self) -> bool {
        self.d.iter().any(|&x| x != 0.0)
    }

    /// This CONTINUOUS system discretized exactly under a zero-order hold at `period` (see [`zoh_flow`]); `C` and
    /// `D` kept.
    ///
    /// # Errors
    /// As [`zoh_flow`].
    pub fn zoh(&self, period: f64) -> Result<Self, StateSpaceError> {
        let (a, b) = zoh_flow(&self.a, &self.b, self.n, self.m, period)?;
        Ok(Self {
            a,
            b,
            ..self.clone()
        })
    }

    fn check(&self, x: &[f64], u: &[f64]) -> Result<(), StateSpaceError> {
        sized("state-space state", x, self.n, 1)?;
        sized("state-space input", u, self.m, 1)?;
        finite("state-space state", x)?;
        finite("state-space input", u)
    }

    /// `y = C x + D u`.
    ///
    /// # Errors
    /// `Width`; `NonFinite`.
    pub fn output(&self, x: &[f64], u: &[f64]) -> Result<Vec<f64>, StateSpaceError> {
        self.check(x, u)?;
        Ok(product(&self.c, x, self.p)
            .into_iter()
            .zip(product(&self.d, u, self.p))
            .map(|(a, b)| a + b)
            .collect())
    }

    /// `A x + B u`: the derivative of a continuous system, the next state `x[k+1]` of a discrete one.
    ///
    /// # Errors
    /// `Width`; `NonFinite`.
    pub fn dynamics(&self, x: &[f64], u: &[f64]) -> Result<Vec<f64>, StateSpaceError> {
        self.check(x, u)?;
        Ok(product(&self.a, x, self.n)
            .into_iter()
            .zip(product(&self.b, u, self.n))
            .map(|(a, b)| a + b)
            .collect())
    }

    #[allow(
        clippy::many_single_char_names,
        reason = "the four matrices A B C D and their sizes n m p"
    )]
    fn joined(
        a: Vec<f64>,
        b: Vec<f64>,
        c: Vec<f64>,
        d: Vec<f64>,
        n: usize,
        m: usize,
        p: usize,
    ) -> Self {
        Self {
            a,
            b,
            c,
            d,
            n,
            m,
            p,
        }
    }

    /// `next` driven by `self`: `u -> self -> next -> y`, state `[x_self; x_next]`.
    ///
    /// # Errors
    /// `Width` (`next` takes not as many inputs as `self` gives outputs).
    #[allow(
        clippy::many_single_char_names,
        reason = "state-space matrices A B C D and dimensions m k p"
    )]
    pub fn series(&self, next: &Self) -> Result<Self, StateSpaceError> {
        if next.m != self.p {
            return Err(StateSpaceError::Width {
                what: "series inputs of the second system",
                expected: self.p,
                found: next.m,
            });
        }
        let (n1, n2, m, k, p) = (self.n, next.n, self.m, self.p, next.p);
        let b2c1 = matmul(&next.b, &self.c, n2, k, n1);
        let a = blocks(
            &[&[Some(&self.a), None], &[Some(&b2c1), Some(&next.a)]],
            &[n1, n2],
            &[n1, n2],
        );
        let b_next_d_self = matmul(&next.b, &self.d, n2, k, m);
        let b = blocks(
            &[&[Some(&self.b)], &[Some(&b_next_d_self)]],
            &[n1, n2],
            &[m],
        );
        let d2c1 = matmul(&next.d, &self.c, p, k, n1);
        let c = blocks(&[&[Some(&d2c1), Some(&next.c)]], &[p], &[n1, n2]);
        let d = matmul(&next.d, &self.d, p, k, m);
        Ok(Self::joined(a, b, c, d, n1 + n2, m, p))
    }

    /// `self + other` on a shared input: `y = y_self + y_other`, state `[x_self; x_other]`.
    ///
    /// # Errors
    /// `Width` (the input or output counts differ).
    #[allow(
        clippy::many_single_char_names,
        reason = "state-space matrices A B C D and dimensions m p"
    )]
    pub fn parallel(&self, other: &Self) -> Result<Self, StateSpaceError> {
        if other.m != self.m {
            return Err(StateSpaceError::Width {
                what: "parallel inputs",
                expected: self.m,
                found: other.m,
            });
        }
        if other.p != self.p {
            return Err(StateSpaceError::Width {
                what: "parallel outputs",
                expected: self.p,
                found: other.p,
            });
        }
        let (n1, n2, m, p) = (self.n, other.n, self.m, self.p);
        let a = blocks(
            &[&[Some(&self.a), None], &[None, Some(&other.a)]],
            &[n1, n2],
            &[n1, n2],
        );
        let b = blocks(&[&[Some(&self.b)], &[Some(&other.b)]], &[n1, n2], &[m]);
        let c = blocks(&[&[Some(&self.c), Some(&other.c)]], &[p], &[n1, n2]);
        let d = self.d.iter().zip(&other.d).map(|(x, y)| x + y).collect();
        Ok(Self::joined(a, b, c, d, n1 + n2, m, p))
    }

    /// `self` closed through `back`: `e = u + sign y_back`, `y = self(e)`, `y_back = back(y)`; `sign = -1.0` is
    /// negative feedback. State `[x_self; x_back]`. The algebraic loop `(I - sign D_self D_back) y = ...` is solved
    /// once.
    ///
    /// # Errors
    /// `Width` (`back` does not map `self`'s outputs onto its inputs); `NonFinite` (`sign`); `Singular` (an
    /// ill-posed algebraic loop).
    #[allow(
        clippy::many_single_char_names,
        reason = "state-space matrices A B C D, dimensions n m p, and loop signals e y"
    )]
    pub fn feedback(&self, back: &Self, sign: f64) -> Result<Self, StateSpaceError> {
        finite("feedback sign", &[sign])?;
        if back.m != self.p {
            return Err(StateSpaceError::Width {
                what: "feedback path inputs",
                expected: self.p,
                found: back.m,
            });
        }
        if back.p != self.m {
            return Err(StateSpaceError::Width {
                what: "feedback path outputs",
                expected: self.m,
                found: back.p,
            });
        }
        let (n1, n2, m, p) = (self.n, back.n, self.m, self.p);
        // y = C1 x1 + D1 (u + s (C2 x2 + D2 y))  =>  (I - s D1 D2) y = [C1, s D1 C2, D1] [x1; x2; u]
        let mut loop_matrix = matmul(&self.d, &back.d, p, m, p);
        for (k, v) in loop_matrix.iter_mut().enumerate() {
            *v = f64::from(u8::from(k % (p + 1) == 0)) - sign * *v;
        }
        let d1c2: Vec<f64> = matmul(&self.d, &back.c, p, m, n2)
            .iter()
            .map(|x| sign * x)
            .collect();
        let rhs = blocks(
            &[&[Some(&self.c), Some(&d1c2), Some(&self.d)]],
            &[p],
            &[n1, n2, m],
        );
        let singular = StateSpaceError::Singular {
            what: "feedback algebraic loop",
        };
        let lu = DenseLu::factor(&loop_matrix, p).ok_or_else(|| singular.clone())?;
        let w = n1 + n2 + m;
        let y = lu.solve_many(&rhs, w);
        if y.iter().any(|x| !x.is_finite()) {
            return Err(singular);
        }
        // e = u + s (C2 x2 + D2 y)
        let mut e = vec![0.0; m * w];
        let d2y = matmul(&back.d, &y, m, p, w);
        for i in 0..m {
            for j in 0..w {
                let own = if j >= n1 && j < n1 + n2 {
                    back.c[i * n2 + j - n1]
                } else {
                    0.0
                };
                let input = f64::from(u8::from(j == n1 + n2 + i));
                e[i * w + j] = input + sign * (own + d2y[i * w + j]);
            }
        }
        // [x1'; x2'] = [B1 e; B2 y] + [A1 x1; A2 x2]
        let b1e = matmul(&self.b, &e, n1, m, w);
        let b2y = matmul(&back.b, &y, n2, p, w);
        let n = n1 + n2;
        let mut a = blocks(
            &[&[Some(&self.a), None], &[None, Some(&back.a)]],
            &[n1, n2],
            &[n1, n2],
        );
        let mut b = vec![0.0; n * m];
        for (r, row) in b1e.chunks(w).chain(b2y.chunks(w)).enumerate() {
            for j in 0..n {
                a[r * n + j] += row[j];
            }
            b[r * m..(r + 1) * m].copy_from_slice(&row[n..]);
        }
        let (mut c, mut d) = (vec![0.0; p * n], vec![0.0; p * m]);
        for (r, row) in y.chunks(w).enumerate() {
            c[r * n..(r + 1) * n].copy_from_slice(&row[..n]);
            d[r * m..(r + 1) * m].copy_from_slice(&row[n..]);
        }
        Ok(Self::joined(a, b, c, d, n, m, p))
    }

    /// The transfer matrix `G(s) = C (s I - A)^-1 B + D` at the complex point `s` (row-major `p x m`).
    ///
    /// # Errors
    /// `NonFinite` (`s`); `Singular` (`s` is a pole: `s I - A` exactly singular).
    #[allow(
        clippy::many_single_char_names,
        reason = "transfer evaluation point s, dimensions n m p, and solve vector x"
    )]
    pub fn transfer_at(&self, s: c64) -> Result<Vec<c64>, StateSpaceError> {
        finite("transfer evaluation point", &[s.re, s.im])?;
        let (n, m, p) = (self.n, self.m, self.p);
        let w = 2 * n;
        let mut big = vec![0.0; w * w];
        for i in 0..n {
            for j in 0..n {
                let diag = if i == j { s.re } else { 0.0 };
                big[i * w + j] = diag - self.a[i * n + j];
                big[(n + i) * w + n + j] = diag - self.a[i * n + j];
            }
            big[i * w + n + i] = -s.im;
            big[(n + i) * w + i] = s.im;
        }
        let mut rhs = vec![0.0; w * m];
        rhs[..n * m].copy_from_slice(&self.b);
        let singular = StateSpaceError::Singular {
            what: "transfer evaluation (s I - A)",
        };
        let x = if n == 0 {
            vec![]
        } else {
            DenseLu::factor(&big, w)
                .ok_or_else(|| singular.clone())?
                .solve_many(&rhs, m)
        };
        if x.iter().any(|v| !v.is_finite()) {
            return Err(singular);
        }
        let re = matmul(&self.c, &x[..n * m], p, n, m);
        let im = matmul(&self.c, &x[n * m..], p, n, m);
        Ok((0..p * m)
            .map(|k| c64::new(re[k] + self.d[k], im[k]))
            .collect())
    }

    /// Magnitude (dB) and unwrapped phase (degrees) of every transfer entry on the grid `omegas` (rad/s):
    /// continuous at `s = j w` when `period` is `None`, discrete at `z = e^(j w period)` otherwise.
    ///
    /// # Errors
    /// `SampleTime`; `NonFinite` (the grid); as [`Self::transfer_at`] (a grid point on a pole).
    pub fn bode(&self, omegas: &[f64], period: Option<f64>) -> Result<Bode, StateSpaceError> {
        finite("Bode frequency grid", omegas)?;
        if let Some(t) = period {
            period_ok(t)?;
        }
        let entries = self.p * self.m;
        let mut out = Bode {
            magnitude_db: vec![vec![]; entries],
            phase_deg: vec![vec![]; entries],
        };
        for &omega in omegas {
            let point = period.map_or(c64::new(0.0, omega), |t| c64::from_polar(1.0, omega * t));
            for (k, g) in self.transfer_at(point)?.into_iter().enumerate() {
                out.magnitude_db[k].push(20.0 * g.norm().log10());
                let mut phase = g.arg().to_degrees();
                if let Some(&last) = out.phase_deg[k].last() {
                    phase -= 360.0 * ((phase - last) / 360.0).round();
                }
                out.phase_deg[k].push(phase);
            }
        }
        Ok(out)
    }
}

/// `num/den` (descending powers) in controllable canonical form.
///
/// # Errors
/// `Empty` (`den` empty); `LeadingZero` (`den[0]` zero); `Improper`; `NonFinite`.
pub fn transfer_function(num: &[f64], den: &[f64]) -> Result<StateSpace, StateSpaceError> {
    finite("transfer function numerator", num)?;
    finite("transfer function denominator", den)?;
    let Some(&lead) = den.first() else {
        return Err(StateSpaceError::Empty {
            what: "transfer function denominator",
        });
    };
    if lead == 0.0 {
        return Err(StateSpaceError::LeadingZero {
            what: "transfer function denominator",
        });
    }
    let start = num.iter().position(|&x| x != 0.0).unwrap_or(num.len());
    let num = &num[start..];
    let n = den.len() - 1;
    if num.len() > den.len() {
        return Err(StateSpaceError::Improper {
            numerator_degree: num.len() - 1,
            denominator_degree: n,
        });
    }
    let a_coef: Vec<f64> = den.iter().map(|x| x / lead).collect();
    let mut b_coef = vec![0.0; den.len() - num.len()];
    b_coef.extend(num.iter().map(|x| x / lead));
    let d0 = b_coef[0];
    let mut a = vec![0.0; n * n];
    for i in 0..n.saturating_sub(1) {
        a[i * n + i + 1] = 1.0;
    }
    if n > 0 {
        for j in 0..n {
            a[(n - 1) * n + j] = -a_coef[n - j];
        }
    }
    let mut b = vec![0.0; n];
    if n > 0 {
        b[n - 1] = 1.0;
    }
    let c: Vec<f64> = (0..n).map(|j| b_coef[n - j] - a_coef[n - j] * d0).collect();
    StateSpace::new(a, b, c, vec![d0], n, 1, 1)
}
