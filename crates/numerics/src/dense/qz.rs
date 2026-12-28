//! The single-shift QZ iteration on a complex Hessenberg-triangular pair, after LAPACK's `zhgeqz`.
//!
//! `faer` 0.24 has both the single-shift iteration and a blocked one. Its shift is the older of LAPACK's two formulas,
//! `t + sqrt(t^2 + ad12 ad21 - ad11 ad22)`: where the two eigenvalues it is read from nearly agree the root cancels to
//! half the digits, and the subdiagonal stands still above rounding. The two planes of a spinning shaft are such a
//! pencil: thousands of sweeps on one mode, where the later formula, a product in the place of the difference, takes six.

#![allow(clippy::many_single_char_names)] // the rotation `(c, s)` and the matrices of the pencil

use faer::{c64, Mat, MatMut};

/// Sweeps a mode: LAPACK's budget, one for all modes together. Two or three a mode are usual.
const SWEEPS_A_MODE: usize = 30;
/// Every so many sweeps without an ending the shift is an exceptional one, to leave a cycle.
const EXCEPTIONAL: usize = 10;

/// The pair being reduced, `A = Q S Z^H` and `E = Q T Z^H` throughout.
pub(super) struct Pair {
    pub s: Mat<c64>,
    pub t: Mat<c64>,
    pub q: Mat<c64>,
    pub z: Mat<c64>,
}

const ZERO: c64 = c64::new(0.0, 0.0);

fn size(value: c64) -> f64 {
    value.re.abs() + value.im.abs()
}

/// `(c, s)` with `c f + s g = r` and `-conj(s) f + c g = 0`, and `r`.
fn rotation(f: c64, g: c64) -> (f64, c64, c64) {
    if g == ZERO {
        return (1.0, ZERO, f);
    }
    if f == ZERO {
        let length = g.norm();
        return (0.0, g.conj() / length, c64::new(length, 0.0));
    }
    let length = f.norm().hypot(g.norm());
    let phase = f / f.norm();
    (f.norm() / length, phase * g.conj() / length, phase * length)
}

/// Rows `at` and `at + 1` of `m` from column `from` on, turned by `(c, s)`.
fn turn_rows(m: &mut Mat<c64>, at: usize, from: usize, (c, s): (f64, c64)) {
    for j in from..m.ncols() {
        let (upper, lower) = (m[(at, j)], m[(at + 1, j)]);
        m[(at, j)] = upper * c + lower * s;
        m[(at + 1, j)] = lower * c - upper * s.conj();
    }
}

/// Columns `at` and `at + 1` of the first `rows` rows of `m`: the one `ahead` becomes `c ahead + s other`.
fn turn_columns(m: MatMut<'_, c64>, at: usize, rows: usize, (c, s): (f64, c64), ahead_first: bool) {
    let (first, second) = m.get_mut(..rows, at..at + 2).split_at_col_mut(1);
    let (ahead, other) = if ahead_first {
        (first, second)
    } else {
        (second, first)
    };
    let pairs = ahead.col_mut(0).iter_mut().zip(other.col_mut(0).iter_mut());
    for (ahead, other) in pairs {
        let (x, y) = (*ahead, *other);
        *ahead = x * c + y * s;
        *other = y * c - x * s.conj();
    }
}

impl Pair {
    /// A rotation of rows `at`, `at + 1` from column `from` on, kept in `Q`.
    fn turn_left(&mut self, at: usize, from: usize, (c, s): (f64, c64)) {
        let n = self.q.nrows();
        turn_rows(&mut self.s, at, from, (c, s));
        turn_rows(&mut self.t, at, at, (c, s));
        turn_columns(self.q.as_mut(), at, n, (c, s.conj()), true);
    }

    /// A rotation of columns `at`, `at + 1` that turns onto the second, kept in `Z`.
    fn turn_right(&mut self, at: usize, rows: [usize; 2], turn: (f64, c64)) {
        let n = self.z.nrows();
        turn_columns(self.s.as_mut(), at, rows[0], turn, false);
        turn_columns(self.t.as_mut(), at, rows[1], turn, false);
        turn_columns(self.z.as_mut(), at, n, turn, false);
    }

    /// The zero `T[at, at]` carried down to `T[last, last]`, the pair kept Hessenberg-triangular.
    fn carry_zero(&mut self, at: usize, last: usize) {
        for k in at..last {
            let (c, s, r) = rotation(self.t[(k, k + 1)], self.t[(k + 1, k + 1)]);
            let from = k.saturating_sub(1);
            self.turn_left(k, from, (c, s));
            self.t[(k, k + 1)] = r;
            self.t[(k + 1, k + 1)] = ZERO;
            // The entry this sets two below the diagonal goes back into the one beside it.
            if k > 0 && self.s[(k + 1, k - 1)] != ZERO {
                let (c, s, r) = rotation(self.s[(k + 1, k)], self.s[(k + 1, k - 1)]);
                self.turn_right(k - 1, [k + 2, k], (c, s));
                self.s[(k + 1, k)] = r;
                self.s[(k + 1, k - 1)] = ZERO;
            }
        }
    }

    /// The eigenvalue of the trailing pair at `last` nearer its last diagonal, over the scales `(a, e)`.
    fn shift(&self, last: usize, (a, e): (f64, f64)) -> c64 {
        let s = |i: usize, j: usize| self.s[(i, j)] * a;
        let (first, second) = (self.t[(last - 1, last - 1)] * e, self.t[(last, last)] * e);
        let above = self.t[(last - 1, last)] * e / second;
        let (ad11, ad21) = (s(last - 1, last - 1) / first, s(last, last - 1) / first);
        let (ad12, ad22) = (s(last - 1, last) / second, s(last, last) / second);
        let near = ad22 - above * ad21;
        let coupling = (ad12 - above * ad11).sqrt() * ad21.sqrt();
        if coupling == ZERO {
            return near;
        }
        let half = (ad11 - near) * 0.5;
        let scale = size(coupling).max(size(half));
        let (x, y) = (half / scale, coupling / scale);
        let mut root = (x * x + y * y).sqrt();
        if x.re * root.re + x.im * root.im < 0.0 {
            root = -root;
        }
        near - coupling * (y / (x + root))
    }

    /// One sweep of the shift `(a, e)`-scaled over the block `first..=last`.
    fn sweep(
        &mut self,
        [first, last]: [usize; 2],
        shift: c64,
        (a, e): (f64, f64),
        negligible: f64,
    ) {
        let shifted = |pair: &Self, j: usize| pair.s[(j, j)] * a - shift * (pair.t[(j, j)] * e);
        // Two consecutive small subdiagonals let the sweep start between them.
        let start = (first + 1..last)
            .rev()
            .find(|&j| {
                let (here, below) = (size(shifted(self, j)), size(self.s[(j + 1, j)]) * a);
                size(self.s[(j, j - 1)]) * below <= here * negligible
            })
            .unwrap_or(first);
        let (mut c, mut s, _) = rotation(shifted(self, start), self.s[(start + 1, start)] * a);
        for j in start..last {
            if j > start {
                let r;
                (c, s, r) = rotation(self.s[(j, j - 1)], self.s[(j + 1, j - 1)]);
                self.s[(j, j - 1)] = r;
                self.s[(j + 1, j - 1)] = ZERO;
            }
            self.turn_left(j, j, (c, s));
            let r;
            (c, s, r) = rotation(self.t[(j + 1, j + 1)], self.t[(j + 1, j)]);
            self.turn_right(j, [(j + 3).min(last + 1), j + 1], (c, s));
            self.t[(j + 1, j + 1)] = r;
            self.t[(j + 1, j)] = ZERO;
        }
    }

    /// Reduces the Hessenberg-triangular pair to two triangles, `T`'s diagonal real and not negative, zero where the
    /// mode is infinite. An entry within epsilon of its matrix's Frobenius norm is zero.
    ///
    /// # Errors
    /// The modes still coupled when the budget of sweeps is spent.
    pub fn reduce(&mut self) -> Result<(), usize> {
        let n = self.s.nrows();
        let level = |m: &Mat<c64>| (f64::EPSILON * m.norm_l2()).max(f64::MIN_POSITIVE);
        let (small, flat) = (level(&self.s), level(&self.t));
        let scales = (f64::EPSILON / small, f64::EPSILON / flat);
        let mut last = n.saturating_sub(1);
        let (mut stuck, mut exceptional) = (0, ZERO);
        let mut budget = SWEEPS_A_MODE * n;
        while last > 0 {
            let ended = if size(self.s[(last, last - 1)]) <= small {
                true
            } else if size(self.t[(last, last)]) <= flat {
                self.t[(last, last)] = ZERO;
                true
            } else {
                false
            };
            if ended {
                if size(self.s[(last, last - 1)]) > small {
                    let (c, s, r) = rotation(self.s[(last, last)], self.s[(last, last - 1)]);
                    self.turn_right(last - 1, [last, last], (c, s));
                    self.s[(last, last)] = r;
                }
                self.s[(last, last - 1)] = ZERO;
                last -= 1;
                (stuck, exceptional) = (0, ZERO);
                continue;
            }
            // The active block ends above at a subdiagonal that is zero; a zero of T inside it goes down first.
            let mut first = last;
            let mut hole = None;
            while hole.is_none() && first > 0 {
                if first < last && size(self.s[(first, first - 1)]) <= small {
                    self.s[(first, first - 1)] = ZERO;
                    break;
                }
                first -= 1;
                if size(self.t[(first, first)]) <= flat {
                    hole = Some(first);
                }
            }
            if let Some(at) = hole {
                self.t[(at, at)] = ZERO;
                self.carry_zero(at, last);
                continue;
            }
            if budget == 0 {
                return Err(last);
            }
            budget -= 1;
            stuck += 1;
            let shift = if stuck % EXCEPTIONAL == 0 {
                exceptional +=
                    self.s[(last, last - 1)] * scales.0 / (self.t[(last - 1, last - 1)] * scales.1);
                exceptional
            } else {
                self.shift(last, scales)
            };
            self.sweep([first, last], shift, scales, small);
        }
        for k in 0..n {
            let length = self.t[(k, k)].norm();
            if length <= flat {
                self.t[(k, k)] = ZERO;
                continue;
            }
            let phase = self.t[(k, k)].conj() / length;
            for (m, rows) in [(&mut self.s, k + 1), (&mut self.t, k), (&mut self.z, n)] {
                for i in 0..rows {
                    m[(i, k)] *= phase;
                }
            }
            self.t[(k, k)] = c64::new(length, 0.0);
        }
        Ok(())
    }
}
