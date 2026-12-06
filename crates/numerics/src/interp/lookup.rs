//! Table lookups: [`RegularGrid`] (N-D multilinear on a rectilinear grid) and [`BreakpointTable`] (1-D over
//! non-decreasing breakpoints, where a repeated breakpoint is a jump).
//!
//! Both validate at construction and evaluate without panicking: every refusal is a [`LookupError`]. Out-of-range
//! inputs follow one [`OutOfRange`] option per table. Pure numerics: no unit.

/// What a lookup does with an input past an axis end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfRange {
    /// The input clamped to the axis: the end value is held.
    Clamp,
    /// The end cell (segment) continued linearly.
    Linear,
    /// Refused as [`LookupError::OutOfRange`].
    Refuse,
}

/// The memory order of a [`RegularGrid`] table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableOrder {
    /// Row-major (C order): the last axis varies fastest, `values[i, j, k] = f(x_i, y_j, z_k)`.
    LastFastest,
    /// Column-major (Fortran order): the first axis varies fastest.
    FirstFastest,
}

/// Why a lookup could not be declared or evaluated.
#[derive(Debug, Clone, PartialEq)]
pub enum LookupError {
    /// A grid with no axis.
    NoAxis,
    /// An axis with fewer than two (distinct, for a [`BreakpointTable`]) breakpoints.
    ShortAxis { axis: usize },
    /// A NaN or infinite breakpoint, value or input.
    NonFinite { what: &'static str },
    /// `axis[index] < axis[index - 1]`.
    Decreasing { axis: usize, index: usize },
    /// `axis[index] == axis[index - 1]` on a [`RegularGrid`] axis (strictly increasing required).
    Repeated { axis: usize, index: usize },
    /// The value count is not what the axes declare.
    TableShape { expected: usize, found: usize },
    /// The product of the axis lengths overflows `usize`.
    Overflow,
    /// A point with a coordinate count other than the axis count.
    Dimension { expected: usize, found: usize },
    /// An input past an axis end under [`OutOfRange::Refuse`].
    OutOfRange {
        axis: usize,
        value: f64,
        lower: f64,
        upper: f64,
    },
}

impl std::fmt::Display for LookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAxis => write!(f, "lookup needs at least one axis"),
            Self::ShortAxis { axis } => {
                write!(
                    f,
                    "lookup axis {axis} needs two or more distinct breakpoints"
                )
            }
            Self::NonFinite { what } => write!(f, "lookup needs finite {what}"),
            Self::Decreasing { axis, index } => {
                write!(f, "lookup axis {axis} decreases at breakpoint {index}")
            }
            Self::Repeated { axis, index } => write!(
                f,
                "lookup axis {axis} repeats breakpoint {index}; a grid axis must strictly increase"
            ),
            Self::TableShape { expected, found } => {
                write!(f, "lookup table needs {expected} values, found {found}")
            }
            Self::Overflow => write!(f, "lookup table size overflows"),
            Self::Dimension { expected, found } => {
                write!(
                    f,
                    "lookup point needs {expected} coordinates, found {found}"
                )
            }
            Self::OutOfRange {
                axis,
                value,
                lower,
                upper,
            } => write!(
                f,
                "lookup input {value} on axis {axis} is outside [{lower}, {upper}]"
            ),
        }
    }
}

impl std::error::Error for LookupError {}

fn finite(what: &'static str, v: &[f64]) -> Result<(), LookupError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(LookupError::NonFinite { what })
    }
}

/// Refuses a decreasing breakpoint, and a repeated one unless `repeats` admits it.
fn ascending(axis: usize, a: &[f64], repeats: bool) -> Result<(), LookupError> {
    finite("breakpoints", a)?;
    for (k, w) in a.windows(2).enumerate() {
        if w[1] < w[0] {
            return Err(LookupError::Decreasing { axis, index: k + 1 });
        }
        if w[1] <= w[0] && !repeats {
            return Err(LookupError::Repeated { axis, index: k + 1 });
        }
    }
    Ok(())
}

fn beyond(axis: usize, x: f64, a: &[f64], out: OutOfRange) -> Result<f64, LookupError> {
    let (lower, upper) = (a[0], a[a.len() - 1]);
    if (lower..=upper).contains(&x) {
        return Ok(x);
    }
    match out {
        OutOfRange::Linear => Ok(x),
        OutOfRange::Clamp => Ok(x.clamp(lower, upper)),
        OutOfRange::Refuse => Err(LookupError::OutOfRange {
            axis,
            value: x,
            lower,
            upper,
        }),
    }
}

/// N-D multilinear interpolation on a rectilinear grid: each axis strictly increasing with two or more
/// breakpoints, the table in a declared [`TableOrder`].
///
/// Exact for any function multilinear in the coordinates; a grid node returns its table value exactly. Past an
/// axis end, [`OutOfRange::Linear`] continues the end cell's multilinear form.
#[derive(Debug, Clone, PartialEq)]
pub struct RegularGrid {
    axes: Vec<Vec<f64>>,
    values: Vec<f64>,
    strides: Vec<usize>,
    order: TableOrder,
    out: OutOfRange,
}

impl RegularGrid {
    /// # Errors
    /// [`LookupError`] for no axis, a short axis, a non-finite breakpoint or value, a decreasing or repeated
    /// breakpoint, a value count other than the product of the axis lengths, or a size overflow.
    pub fn new(
        axes: Vec<Vec<f64>>,
        values: Vec<f64>,
        order: TableOrder,
        out: OutOfRange,
    ) -> Result<Self, LookupError> {
        if axes.is_empty() {
            return Err(LookupError::NoAxis);
        }
        let mut cells: usize = 1;
        for (i, a) in axes.iter().enumerate() {
            if a.len() < 2 {
                return Err(LookupError::ShortAxis { axis: i });
            }
            ascending(i, a, false)?;
            cells = cells.checked_mul(a.len()).ok_or(LookupError::Overflow)?;
        }
        if values.len() != cells {
            return Err(LookupError::TableShape {
                expected: cells,
                found: values.len(),
            });
        }
        finite("values", &values)?;
        let mut strides = vec![0; axes.len()];
        let mut s = 1;
        let mut place = |d: usize| {
            strides[d] = s;
            s *= axes[d].len();
        };
        match order {
            TableOrder::LastFastest => (0..axes.len()).rev().for_each(&mut place),
            TableOrder::FirstFastest => (0..axes.len()).for_each(&mut place),
        }
        Ok(Self {
            axes,
            values,
            strides,
            order,
            out,
        })
    }

    /// The axes.
    #[must_use]
    pub fn axes(&self) -> &[Vec<f64>] {
        &self.axes
    }

    /// The table, in [`Self::order`].
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The table's memory order.
    #[must_use]
    pub fn order(&self) -> TableOrder {
        self.order
    }

    /// The out-of-range option.
    #[must_use]
    pub fn out_of_range(&self) -> OutOfRange {
        self.out
    }

    /// The interpolant at `point` (one coordinate per axis).
    ///
    /// # Errors
    /// [`LookupError::Dimension`] for a wrong coordinate count, [`LookupError::NonFinite`] for a NaN or infinite
    /// coordinate, [`LookupError::OutOfRange`] past an end under [`OutOfRange::Refuse`].
    pub fn eval(&self, point: &[f64]) -> Result<f64, LookupError> {
        let d = self.axes.len();
        if point.len() != d {
            return Err(LookupError::Dimension {
                expected: d,
                found: point.len(),
            });
        }
        finite("inputs", point)?;
        let mut base = 0;
        let mut t = Vec::with_capacity(d);
        for (k, (a, &x)) in self.axes.iter().zip(point).enumerate() {
            let x = beyond(k, x, a, self.out)?;
            let i = a.partition_point(|&b| b <= x).clamp(1, a.len() - 1) - 1;
            base += i * self.strides[k];
            t.push((x - a[i]) / (a[i + 1] - a[i]));
        }
        let mut sum = 0.0;
        for corner in 0..(1usize << d) {
            let mut w = 1.0;
            let mut at = base;
            for (k, &tk) in t.iter().enumerate() {
                if corner >> k & 1 == 1 {
                    w *= tk;
                    at += self.strides[k];
                } else {
                    w *= 1.0 - tk;
                }
            }
            if w != 0.0 {
                sum += w * self.values[at];
            }
        }
        Ok(sum)
    }
}

/// Between two distinct breakpoints of a [`BreakpointTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Between {
    /// Linear from the right value of the lower breakpoint to the left value of the upper one.
    Linear,
    /// The right value of the lower breakpoint held (zero-order hold, piecewise constant).
    Hold,
}

/// Which value a [`BreakpointTable`] returns exactly at a breakpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The first value of a run of repeated breakpoints (left-continuous).
    Left,
    /// The last value of the run (right-continuous).
    Right,
}

/// A 1-D table over non-decreasing breakpoints, where a repeated breakpoint is a jump (PLECS step transition).
///
/// A run of equal breakpoints carries a left value (its first) and a right value (its last). Exactly at a
/// breakpoint the [`Side`] picks which; between breakpoints [`Between`] interpolates or holds. Past an end,
/// [`OutOfRange::Clamp`] holds the outer value (left value of the first run, right value of the last);
/// [`OutOfRange::Linear`] continues the end segment under [`Between::Linear`] and equals `Clamp` under
/// [`Between::Hold`] (a piecewise-constant table has no slope to continue).
#[derive(Debug, Clone, PartialEq)]
pub struct BreakpointTable {
    knots: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
    between: Between,
    side: Side,
    out: OutOfRange,
}

impl BreakpointTable {
    /// # Errors
    /// [`LookupError`] for a value count other than the breakpoint count, a non-finite breakpoint or value, a
    /// decreasing breakpoint, or fewer than two distinct breakpoints.
    pub fn new(
        breakpoints: &[f64],
        values: &[f64],
        between: Between,
        side: Side,
        out: OutOfRange,
    ) -> Result<Self, LookupError> {
        if values.len() != breakpoints.len() {
            return Err(LookupError::TableShape {
                expected: breakpoints.len(),
                found: values.len(),
            });
        }
        ascending(0, breakpoints, true)?;
        finite("values", values)?;
        let (mut knots, mut left, mut right) = (Vec::new(), Vec::new(), Vec::new());
        for (&x, &y) in breakpoints.iter().zip(values) {
            match right.last_mut() {
                Some(r) if knots.last() == Some(&x) => *r = y,
                _ => {
                    knots.push(x);
                    left.push(y);
                    right.push(y);
                }
            }
        }
        if knots.len() < 2 {
            return Err(LookupError::ShortAxis { axis: 0 });
        }
        Ok(Self {
            knots,
            left,
            right,
            between,
            side,
            out,
        })
    }

    /// The table at `x`.
    ///
    /// # Errors
    /// [`LookupError::NonFinite`] for a NaN or infinite `x`, [`LookupError::OutOfRange`] past an end under
    /// [`OutOfRange::Refuse`].
    pub fn eval(&self, x: f64) -> Result<f64, LookupError> {
        finite("inputs", &[x])?;
        let k = &self.knots;
        let n = k.len();
        if x < k[0] || x > k[n - 1] {
            beyond(0, x, k, self.out)?;
            let below = x < k[0];
            if self.out == OutOfRange::Clamp || self.between == Between::Hold {
                return Ok(if below {
                    self.left[0]
                } else {
                    self.right[n - 1]
                });
            }
            let i = if below { 0 } else { n - 2 };
            return Ok(self.segment(i, x));
        }
        let j = k.partition_point(|&b| b <= x);
        // `k[j - 1] <= x` by the partition, so `>=` here is exact equality: x sits on a breakpoint.
        if k[j - 1] >= x {
            return Ok(match self.side {
                Side::Left => self.left[j - 1],
                Side::Right => self.right[j - 1],
            });
        }
        Ok(match self.between {
            Between::Hold => self.right[j - 1],
            Between::Linear => self.segment(j - 1, x),
        })
    }

    fn segment(&self, i: usize, x: f64) -> f64 {
        let (x0, x1) = (self.knots[i], self.knots[i + 1]);
        let (y0, y1) = (self.right[i], self.left[i + 1]);
        let t = (x - x0) / (x1 - x0);
        (1.0 - t) * y0 + t * y1
    }
}
