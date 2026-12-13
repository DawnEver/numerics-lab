//! Dormand-Prince 5(4): the explicit adaptive Runge-Kutta trial and Shampine's quartic dense
//! output.
//!
//! This one sits outside the [`super::TimeIntegrator`] affine-weights contract on purpose:
//! that contract describes an implicit step that a driver solves. An explicit step never
//! solves, so it is not an affine form. What it needs instead is a right-hand side `f(t, y)`
//! and an error-controlled step width. [`advance`] takes one accepted step (after retrying
//! any rejected ones), and [`dense_at`] evaluates the accepted step's continuous extension.
//!
//! FSAL: the seventh stage row is the rate at the accepted end. The caller passes it as the
//! next trial's `initial_rate`, so an accepted step costs six right-hand-side evaluations.
//! Step control uses the RMS norm of the embedded error scaled by
//! `atol + rtol * max(|y_n|, |y_{n+1}|)`, with a safety factor of 0.9 and the factor clamped
//! to `[0.2, 10]`. No growth is allowed right after a rejection.

/// Full tableau height, including the end rate reused by the next step.
pub const STAGES: usize = B.len() + 1;
pub const DENSE_TERMS: usize = 4;
const C: [f64; 5] = [1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0];
#[allow(clippy::unreadable_literal)]
const A: [&[f64]; 5] = [
    &[1.0 / 5.0],
    &[3.0 / 40.0, 9.0 / 40.0],
    &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
    &[
        19372.0 / 6561.0,
        -25360.0 / 2187.0,
        64448.0 / 6561.0,
        -212.0 / 729.0,
    ],
    &[
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
    ],
];
const B: [f64; 6] = [
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];
const DEFECT: [f64; STAGES] = [
    -71.0 / 57600.0,
    0.0,
    71.0 / 16695.0,
    -71.0 / 1920.0,
    17253.0 / 339_200.0,
    -22.0 / 525.0,
    1.0 / 40.0,
];

// Shampine's quartic continuous extension for this paired formula. Rows
// follow the same FSAL tableau, columns multiply x, x², x³ and x⁴.
#[allow(clippy::unreadable_literal)]
const P: [[f64; DENSE_TERMS]; STAGES] = [
    [
        1.0,
        -8048581381.0 / 2820520608.0,
        8663915743.0 / 2820520608.0,
        -12715105075.0 / 11282082432.0,
    ],
    [0.0; DENSE_TERMS],
    [
        0.0,
        131558114200.0 / 32700410799.0,
        -68118460800.0 / 10900136933.0,
        87487479700.0 / 32700410799.0,
    ],
    [
        0.0,
        -1754552775.0 / 470086768.0,
        14199869525.0 / 1410260304.0,
        -10690763975.0 / 1880347072.0,
    ],
    [
        0.0,
        127303824393.0 / 49829197408.0,
        -318862633887.0 / 49829197408.0,
        701980252875.0 / 199316789632.0,
    ],
    [
        0.0,
        -282668133.0 / 205662961.0,
        2019193451.0 / 616988883.0,
        -1453857185.0 / 822651844.0,
    ],
    [
        0.0,
        40617522.0 / 29380423.0,
        -110615467.0 / 29380423.0,
        69997945.0 / 29380423.0,
    ],
];

/// Every way a Dormand-Prince trial can refuse.
#[derive(Debug)]
pub enum DopriError<E> {
    /// Misaligned or non-finite inputs, or a callback that returned the wrong length.
    Invalid(&'static str),
    /// The right-hand side itself failed.
    Rhs(E),
}
pub struct Trial<'a> {
    pub time: f64,
    pub bound: f64,
    pub proposed_width: f64,
    pub max_width: f64,
    pub state: &'a [f64],
    pub initial_rate: &'a [f64],
    pub relative: &'a [f64],
    pub absolute: &'a [f64],
}

pub struct Accepted {
    pub time: f64,
    pub width: f64,
    pub next_width: f64,
    pub state: Vec<f64>,
    /// Seven consecutive full rate rows, including start and accepted end.
    pub stages: Vec<f64>,
}

impl Accepted {
    /// Dense polynomial coefficients per state, in ascending nonzero powers.
    #[must_use]
    pub fn dense_coefficients(&self) -> Vec<f64> {
        let n = self.state.len();
        (0..n)
            .flat_map(|state| {
                (0..DENSE_TERMS).map(move |power| {
                    P.iter()
                        .enumerate()
                        .map(|(stage, weights)| self.stages[stage * n + state] * weights[power])
                        .sum()
                })
            })
            .collect()
    }
}

/// Evaluate one accepted quartic, returning a row per state over all query times.
///
/// # Errors
/// Misaligned coefficient rows or non-finite clock labels.
pub fn dense_at(
    time: f64,
    width: f64,
    initial: &[f64],
    coefficients: &[f64],
    queries: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if initial.len().checked_mul(DENSE_TERMS) != Some(coefficients.len())
        || !time.is_finite()
        || !width.is_finite()
        || width == 0.0
        || queries.iter().any(|v| !v.is_finite())
    {
        return Err("DOPRI dense output needs aligned coefficient rows and finite clock labels");
    }
    let size = initial
        .len()
        .checked_mul(queries.len())
        .ok_or("DOPRI dense output shape overflows")?;
    let mut result = vec![0.0; size];
    for (i, &query) in queries.iter().enumerate() {
        let x = (query - time) / width;
        let mut powers = [x; DENSE_TERMS];
        for j in 1..DENSE_TERMS {
            powers[j] *= powers[j - 1];
        }
        for (row, (&value, weights)) in initial
            .iter()
            .zip(coefficients.chunks_exact(DENSE_TERMS))
            .enumerate()
        {
            let change = weights
                .iter()
                .zip(powers)
                .map(|(weight, power)| weight * power)
                .sum::<f64>();
            result[row * queries.len() + i] = value + width * change;
        }
    }
    Ok(result)
}

/// Advance one accepted step or report that no representable retry remains.
///
/// `Ok(None)` means the width fell below ten ulps of the clock: no representable retry remains.
///
/// # Errors
/// [`DopriError::Invalid`] for misaligned or non-finite inputs; [`DopriError::Rhs`] when the
/// right-hand side fails.
#[allow(clippy::too_many_lines, clippy::needless_pass_by_value)]
// A step count converts to f64 exactly; landing on the bound is an exact test.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub fn advance<E>(
    request: Trial<'_>,
    mut rhs: impl FnMut(f64, &[f64]) -> Result<Vec<f64>, E>,
) -> Result<Option<Accepted>, DopriError<E>> {
    let Trial {
        time,
        bound,
        proposed_width,
        max_width,
        state,
        initial_rate,
        relative,
        absolute,
    } = request;
    let n = state.len();
    let count = n
        .checked_mul(STAGES)
        .ok_or(DopriError::Invalid("DOPRI stage dimensions overflow"))?;
    if n == 0
        || [initial_rate.len(), relative.len(), absolute.len()]
            .iter()
            .any(|size| *size != n)
    {
        return Err(DopriError::Invalid(
            "DOPRI needs aligned nonempty state, rates and tolerance channels",
        ));
    }
    if !time.is_finite()
        || !bound.is_finite()
        || time == bound
        || proposed_width.is_nan()
        || proposed_width <= 0.0
        || max_width.is_nan()
        || max_width <= 0.0
        || relative
            .iter()
            .chain(absolute)
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(DopriError::Invalid("DOPRI needs finite distinct time labels, positive widths and finite nonnegative tolerances"));
    }
    let forward = bound > time;
    // Ten ulps of the clock in the march direction (`f64::next_up` needs Rust 1.86 > MSRV).
    let magnitude = time.abs();
    let ulp_up = f64::from_bits(magnitude.to_bits() + 1) - magnitude;
    let min_width = 10.0 * ulp_up;
    let mut width = if proposed_width > max_width {
        max_width
    } else {
        proposed_width.max(min_width)
    };
    let mut rejected = false;
    let mut stages = vec![0.0; count];
    stages[..n].copy_from_slice(initial_rate);
    let mut candidate = vec![0.0; n];
    let mut evaluate = |at, values: &[f64], output: &mut [f64]| {
        let rate = rhs(at, values).map_err(DopriError::Rhs)?;
        if rate.len() != n {
            return Err(DopriError::Invalid(
                "DOPRI callback must return one rate per state",
            ));
        }
        output.copy_from_slice(&rate);
        Ok(())
    };
    let advance_row = |weights: &[f64], stages: &[f64], target: &mut [f64], h: f64| {
        for col in 0..n {
            let weighted = weights
                .iter()
                .enumerate()
                .map(|(k, w)| w * stages[k * n + col])
                .sum::<f64>();
            target[col] = state[col] + h * weighted;
        }
    };
    loop {
        if width < min_width || !width.is_finite() {
            return Ok(None);
        }
        let end = if forward {
            (time + width).min(bound)
        } else {
            (time - width).max(bound)
        };
        let h = end - time;
        width = h.abs();
        for (i, (&c, weights)) in C.iter().zip(A).enumerate() {
            advance_row(weights, &stages, &mut candidate, h);
            let row = i + 1;
            evaluate(
                time + c * h,
                &candidate,
                &mut stages[row * n..(row + 1) * n],
            )?;
        }
        advance_row(&B, &stages, &mut candidate, h);
        evaluate(end, &candidate, &mut stages[(STAGES - 1) * n..])?;
        let error_sq = (0..n)
            .map(|col| {
                let scale =
                    absolute[col] + relative[col] * state[col].abs().max(candidate[col].abs());
                let defect = DEFECT
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * stages[k * n + col])
                    .sum::<f64>();
                (h * defect / scale).powi(2)
            })
            .sum::<f64>();
        let norm = error_sq.sqrt() / (n as f64).sqrt();
        let factor = 0.9 * norm.powf(-0.2);
        if norm < 1.0 {
            width *= factor.min(if rejected { 1.0 } else { 10.0 });
            return Ok(Some(Accepted {
                time: end,
                width: h,
                next_width: width,
                state: candidate,
                stages,
            }));
        }
        rejected = true;
        width *= factor.max(0.2);
    }
}
