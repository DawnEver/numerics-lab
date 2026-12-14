//! Gain and phase margins of a SISO loop `H(s) = num(s)/den(s)` from its frequency response.
//!
//! The GAIN margin is the factor the loop gain can rise before the open-loop phase reaches -180 deg, read at the
//! LOWEST phase crossover; the PHASE margin is `180 deg + arg H` at the LOWEST gain crossover `|H(jw)| = 1`. The
//! response is sampled on a log grid, a crossing is a sign change (or an exact zero node) of `|H| - 1` or of the
//! continuous phase `+ pi`, and `brentq` polishes each bracket in `log10 w`.
//!
//! The grid spans `[1e-3, 1e6]` rad/s widened two decades past the Cauchy bounds of the pole and zero magnitudes
//! (`min |root| >= |c_n| / (|c_n| + max_{k<n} |c_k|)`, `max |root| <= 1 + max_{k>0} |c_k / c_0|`), so a crossover
//! between the slowest and fastest root is inside it without a polynomial root finder. Strict stability of the
//! loop (`den` Hurwitz, [`super::stability::is_hurwitz`]) is required: margins of an unstable open loop are not
//! stability margins. Conventions: `gain_margin` is a LINEAR ratio (`inf` without a phase crossover);
//! `phase_margin` is in DEGREES (`180` when `|H| < 1` everywhere, then `gain_crossover = 0`).

use core::f64::consts::PI;
use core::fmt;

use faer::c64;

use super::stability::is_hurwitz;
use crate::nonlinear::roots::brentq;
/// The minimum band in `log10(rad/s)`.
const BAND: (f64, f64) = (-3.0, 6.0);
/// The decades kept past the slowest and fastest root bound.
const BAND_MARGIN_DECADES: f64 = 2.0;
/// Grid density, samples per decade (4096 over the minimum band).
const POINTS_PER_DECADE: f64 = 455.0;
/// The `log10 w` tolerance of the crossing polish.
const LOG_TOLERANCE: f64 = 1e-14;

/// The stability margins of a loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Margins {
    /// Linear ratio; `inf` when the phase never reaches -180 deg.
    pub gain_margin: f64,
    /// Degrees; `180` when `|H| < 1` at every frequency.
    pub phase_margin: f64,
    /// The phase crossover, rad/s; `inf` when there is none.
    pub phase_crossover: f64,
    /// The gain crossover, rad/s; `0` when there is none.
    pub gain_crossover: f64,
}

/// Why a loop has no margins.
#[derive(Debug, Clone, PartialEq)]
pub enum MarginError {
    /// An empty coefficient list.
    Empty { what: &'static str },
    /// A NaN or infinite coefficient.
    NotFinite,
    /// `deg num > deg den`: an improper loop has no finite high-frequency gain.
    Improper {
        numerator_degree: usize,
        denominator_degree: usize,
    },
    /// The leading denominator coefficient is not positive (scale the pair so it is).
    LeadingDenominator { value: f64 },
    /// A pole is not in the open left half-plane (Routh array).
    NotStrictlyStable,
}

impl fmt::Display for MarginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty { what } => write!(f, "the loop's {what} has no coefficients"),
            Self::NotFinite => write!(f, "the loop's coefficients must be finite"),
            Self::Improper { numerator_degree, denominator_degree } => write!(
                f,
                "an improper loop (numerator degree {numerator_degree} > denominator degree {denominator_degree}) has \
                 no margins: add the missing poles"
            ),
            Self::LeadingDenominator { value } => write!(
                f,
                "the leading denominator coefficient is {value:e}: negate numerator and denominator so it is positive"
            ),
            Self::NotStrictlyStable => write!(
                f,
                "the open loop has a pole outside the open left half-plane: its gain/phase margins are not stability \
                 margins (read the closed loop's poles, or the Nyquist encirclements, instead)"
            ),
        }
    }
}

impl std::error::Error for MarginError {}

/// `H(jw)` for descending-power coefficients.
#[must_use]
pub fn response(num: &[f64], den: &[f64], omega: f64) -> c64 {
    let s = c64::new(0.0, omega);
    let horner = |c: &[f64]| c.iter().fold(c64::new(0.0, 0.0), |acc, &k| acc * s + k);
    horner(num) / horner(den)
}

/// The gain and phase margins of `H = num/den` (descending powers).
///
/// # Errors
/// [`MarginError`] for an empty, non-finite, improper or not strictly stable loop, or a non-positive leading
/// denominator coefficient.
pub fn margins(num: &[f64], den: &[f64]) -> Result<Margins, MarginError> {
    if num.is_empty() {
        return Err(MarginError::Empty { what: "numerator" });
    }
    if den.is_empty() {
        return Err(MarginError::Empty {
            what: "denominator",
        });
    }
    if num.iter().chain(den).any(|v| !v.is_finite()) {
        return Err(MarginError::NotFinite);
    }
    let num = trim_leading_zeros(num);
    if num.len() > den.len() {
        return Err(MarginError::Improper {
            numerator_degree: num.len() - 1,
            denominator_degree: den.len() - 1,
        });
    }
    if den[0] <= 0.0 {
        return Err(MarginError::LeadingDenominator { value: den[0] });
    }
    if !is_hurwitz(den) {
        return Err(MarginError::NotStrictlyStable);
    }
    let grid = log_grid(num, den);
    let h: Vec<c64> = grid.iter().map(|&w| response(num, den, w)).collect();
    let phase = unwrap(&h.iter().map(|z| z.arg()).collect::<Vec<_>>());

    let gain = |w: f64| response(num, den, w).norm() - 1.0;
    let gain_crossover = lowest_crossing(
        &grid,
        &h.iter().map(|z| z.norm() - 1.0).collect::<Vec<_>>(),
        |_| move |w: f64| gain(w),
    )
    .unwrap_or(0.0);

    let continuous = |i: usize| {
        let (phase_i, h_i) = (phase[i], h[i]);
        move |w: f64| phase_i + (response(num, den, w) / h_i).arg() + PI
    };
    let phase_crossover = lowest_crossing(
        &grid,
        &phase.iter().map(|p| p + PI).collect::<Vec<_>>(),
        continuous,
    )
    .unwrap_or(f64::INFINITY);
    let gain_margin = if phase_crossover.is_finite() {
        1.0 / response(num, den, phase_crossover).norm()
    } else {
        f64::INFINITY
    };

    // The phase at the gain crossover, continued from DC (H(0) real: the branch is anchored there, not at the grid's
    // first principal angle).
    let phase_margin = if gain_crossover > 0.0 {
        const PHASE_PATH_POINTS: u32 = 12 * 455;
        let denom = f64::from(PHASE_PATH_POINTS - 1);
        let path: Vec<f64> = (0..PHASE_PATH_POINTS)
            .map(|k| gain_crossover * 10f64.powf(-12.0 * (1.0 - f64::from(k) / denom)))
            .collect();
        let angles = unwrap(
            &path
                .iter()
                .map(|&w| response(num, den, w).arg())
                .collect::<Vec<_>>(),
        );
        180.0 + angles[angles.len() - 1].to_degrees()
    } else {
        180.0
    };
    Ok(Margins {
        gain_margin,
        phase_margin,
        phase_crossover,
        gain_crossover,
    })
}

fn trim_leading_zeros(c: &[f64]) -> &[f64] {
    match c.iter().position(|v| *v != 0.0) {
        Some(first) => &c[first..],
        None => &c[c.len() - 1..],
    }
}

/// Cauchy bounds `(min, max)` on the nonzero root magnitudes of a descending-power polynomial (`None`: no root).
fn root_bounds(c: &[f64]) -> Option<(f64, f64)> {
    let c = &c[..=c.iter().rposition(|v| *v != 0.0)?];
    if c.len() < 2 {
        return None;
    }
    let lead = c[0].abs();
    let tail = c[c.len() - 1].abs();
    let upper = 1.0 + c[1..].iter().map(|k| k.abs() / lead).fold(0.0, f64::max);
    let lower = tail / (tail + c[..c.len() - 1].iter().map(|k| k.abs()).fold(0.0, f64::max));
    Some((lower, upper))
}

fn log_grid(num: &[f64], den: &[f64]) -> Vec<f64> {
    let (mut lo, mut hi) = BAND;
    for (min, max) in [root_bounds(num), root_bounds(den)].into_iter().flatten() {
        if min > 0.0 && min.is_finite() {
            lo = lo.min(min.log10() - BAND_MARGIN_DECADES);
        }
        if max.is_finite() {
            hi = hi.max(max.log10() + BAND_MARGIN_DECADES);
        }
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped positive integer grid count well within u32"
    )]
    let intervals = (POINTS_PER_DECADE * (hi - lo))
        .round()
        .clamp(1.0, f64::from(u32::MAX - 1)) as u32;
    let denom = f64::from(intervals);
    (0..=intervals)
        .map(|k| 10f64.powf(lo + (hi - lo) * f64::from(k) / denom))
        .collect()
}

/// numpy `unwrap`: a jump of at least `pi` between neighbours is folded by `2 pi`.
fn unwrap(angles: &[f64]) -> Vec<f64> {
    let mut out = angles.to_vec();
    let mut correction = 0.0;
    for k in 1..angles.len() {
        let step = angles[k] - angles[k - 1];
        if step.abs() >= PI {
            correction -= (step / (2.0 * PI)).round() * 2.0 * PI;
        }
        out[k] += correction;
    }
    out
}

/// The lowest zero of `values` sampled on `grid`: an exact zero node, or a sign-change bracket polished by `brentq`
/// on `function(i)` in `log10 w`.
fn lowest_crossing<F: Fn(f64) -> f64>(
    grid: &[f64],
    values: &[f64],
    function: impl Fn(usize) -> F,
) -> Option<f64> {
    for i in 0..values.len() {
        if values[i] == 0.0 {
            return Some(grid[i]);
        }
        if i + 1 < values.len()
            && values[i + 1] != 0.0
            && values[i].signum() != values[i + 1].signum()
        {
            let f = function(i);
            let (root, _) = brentq(
                |x: f64| Ok::<f64, core::convert::Infallible>(f(10f64.powf(x))),
                grid[i].log10(),
                grid[i + 1].log10(),
                LOG_TOLERANCE,
                4.0 * f64::EPSILON,
                200,
            )
            .ok()?;
            return Some(10f64.powf(root));
        }
    }
    None
}
