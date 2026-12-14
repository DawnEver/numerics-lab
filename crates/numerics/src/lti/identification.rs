//! Sampled input/output identification of linear models.
//!
//! [`fit_arx`] fits the equation-error (ARX) model
//! `y[k] + a_1 y[k-1] + .. + a_na y[k-na] = b_0 u[k-nk] + .. + b_{nb-1} u[k-nk-nb+1] + e[k]`
//! by least squares over every sample whose lags are inside the record. The normal equations are factored by the
//! dense Cholesky; a design that is not of full column rank (an input that does not excite every tap, a record
//! shorter than the coefficients) is refused by name.
//!
//! [`fit_oe`] fits the output-error model `y[k] = q^-nk B(q)/F(q) u[k] + e[k]`: started from the ARX fit of the
//! same orders with every unstable start pole reflected inside the unit circle, then refined by Levenberg-Marquardt
//! ([`bounded_least_squares`], unbounded) on the SIMULATION error, so white output noise does not bias it as it
//! biases ARX. [`nrmse`] judges every fit against its record.
//!
//! [`fit_tf`] fits a continuous `H(s) = num(s)/den(s) e^{-s d T}` of chosen pole/zero counts through its EXACT
//! zero-order-hold sampling ([`StateSpace::zoh`]); each whole-sample delay `d` of the candidate range is fitted (OE
//! start, its poles mapped `s = ln(z)/T`, DC gain kept) and the best simulation fit wins.

use core::fmt;
use core::ops::RangeInclusive;

use faer::c64;

use super::state_space::{transfer_function, StateSpace};
use crate::dense::{polynomial_roots, CholeskyError, CholeskyOptions, DenseCholesky};
use crate::nonlinear::levenberg_marquardt::{bounded_least_squares, BoundedOptions};
/// The ARX orders: `na` output lags, `nb` numerator taps, `nk` input delay in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArxOrders {
    pub na: usize,
    pub nb: usize,
    pub nk: usize,
}

/// A fitted ARX model: `denominator = [1, a_1, .., a_na]`, `numerator = [b_0, .., b_{nb-1}]` (taps from `u[k-nk]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Arx {
    pub denominator: Vec<f64>,
    pub numerator: Vec<f64>,
    pub delay: usize,
}

/// Why a record identifies no ARX model.
#[derive(Debug, Clone, PartialEq)]
pub enum ArxError {
    /// Input and output records differ in length.
    LengthMismatch { input: usize, output: usize },
    /// `nb = 0`: a model without an input tap identifies nothing.
    NoNumeratorTap,
    /// A NaN or infinite sample.
    NotFinite,
    /// Fewer usable rows than coefficients.
    TooShort { rows: usize, coefficients: usize },
    /// The design has no full column rank (or is too ill-conditioned for the normal equations).
    RankDeficient(CholeskyError),
}

impl fmt::Display for ArxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { input, output } => {
                write!(f, "ARX input has {input} samples and output {output}: the records must align")
            }
            Self::NoNumeratorTap => write!(f, "ARX needs at least one numerator tap (nb >= 1)"),
            Self::NotFinite => write!(f, "ARX records must be finite"),
            Self::TooShort { rows, coefficients } => write!(
                f,
                "ARX has {rows} usable samples for {coefficients} coefficients: record longer, or lower the orders"
            ),
            Self::RankDeficient(cause) => write!(
                f,
                "the ARX design is not of full column rank ({cause}): excite every tap (a persistently exciting input), \
                 lower the orders, or solve the design by `dense::solve_linear_least_squares` with `LeastSquaresMethod::Svd`"
            ),
        }
    }
}

impl std::error::Error for ArxError {}

/// Fit the ARX model of `orders` to the aligned `input`/`output` records.
///
/// # Errors
/// [`ArxError`] for misaligned, non-finite or too short records, `nb = 0`, or a rank-deficient design.
pub fn fit_arx(input: &[f64], output: &[f64], orders: ArxOrders) -> Result<Arx, ArxError> {
    let ArxOrders { na, nb, nk } = orders;
    if input.len() != output.len() {
        return Err(ArxError::LengthMismatch {
            input: input.len(),
            output: output.len(),
        });
    }
    if nb == 0 {
        return Err(ArxError::NoNumeratorTap);
    }
    if input.iter().chain(output).any(|v| !v.is_finite()) {
        return Err(ArxError::NotFinite);
    }
    let columns = na + nb;
    let first = na.max(nk + nb - 1);
    let rows = input.len().saturating_sub(first);
    if rows < columns {
        return Err(ArxError::TooShort {
            rows,
            coefficients: columns,
        });
    }
    let mut gram = vec![0.0; columns * columns];
    let mut rhs = vec![0.0; columns];
    let mut row = vec![0.0; columns];
    for k in first..input.len() {
        for i in 0..na {
            row[i] = -output[k - 1 - i];
        }
        for j in 0..nb {
            row[na + j] = input[k - nk - j];
        }
        for (p, &rp) in row.iter().enumerate() {
            rhs[p] += rp * output[k];
            for (q, &rq) in row.iter().enumerate().take(p + 1) {
                gram[p * columns + q] += rp * rq;
            }
        }
    }
    let factor = DenseCholesky::factor(&gram, columns, CholeskyOptions::default())
        .map_err(ArxError::RankDeficient)?;
    let theta = factor.solve(&rhs);
    let mut denominator = Vec::with_capacity(na + 1);
    denominator.push(1.0);
    denominator.extend_from_slice(&theta[..na]);
    Ok(Arx {
        denominator,
        numerator: theta[na..].to_vec(),
        delay: nk,
    })
}

/// `||y - y_hat|| / ||y - mean(y)||` -- 0 a perfect fit, 1 no better than the record's mean;
/// `None` for a constant record (nothing to explain) or misaligned records.
#[must_use]
pub fn nrmse(output: &[f64], simulated: &[f64]) -> Option<f64> {
    if output.is_empty() || output.len() != simulated.len() {
        return None;
    }
    let count = f64::from(u32::try_from(output.len()).unwrap_or(u32::MAX));
    let mean = output.iter().sum::<f64>() / count;
    let spread = output
        .iter()
        .map(|y| (y - mean).powi(2))
        .sum::<f64>()
        .sqrt();
    let error = output
        .iter()
        .zip(simulated)
        .map(|(y, s)| (y - s).powi(2))
        .sum::<f64>()
        .sqrt();
    (spread > 0.0).then(|| error / spread)
}

/// `q^-delay numerator / denominator` driven from rest by `input` (`denominator = [1, a_1, ..]`).
#[must_use]
pub fn simulate(numerator: &[f64], denominator: &[f64], delay: usize, input: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; input.len()];
    for k in 0..input.len() {
        let mut v = 0.0;
        for (j, b) in numerator.iter().enumerate() {
            if k >= delay + j {
                v += b * input[k - delay - j];
            }
        }
        for (i, a) in denominator.iter().enumerate().skip(1) {
            if k >= i {
                v -= a * y[k - i];
            }
        }
        y[k] = v;
    }
    y
}

/// Roots of a start polynomial, the refusal carried as text.
fn roots(poly: &[f64]) -> Result<Vec<c64>, String> {
    polynomial_roots(poly).map_err(|why| why.to_string())
}

/// The real monic polynomial `prod (x - r)` of conjugate-closed `roots`, `[1, c_1, .., c_n]`.
fn monic_from_roots(roots: &[c64]) -> Vec<f64> {
    let mut poly = vec![c64::new(1.0, 0.0)];
    for r in roots {
        let mut next = vec![c64::new(0.0, 0.0); poly.len() + 1];
        for (i, c) in poly.iter().enumerate() {
            next[i] += c;
            next[i + 1] -= c * r;
        }
        poly = next;
    }
    poly.into_iter().map(|c| c.re).collect()
}

/// A fitted output-error model: `denominator = [1, f_1, .., f_nf]`, `numerator = [b_0, ..]` from `u[k-delay]`,
/// and its simulation [`nrmse`] against the record.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputError {
    pub denominator: Vec<f64>,
    pub numerator: Vec<f64>,
    pub delay: usize,
    pub nrmse: Option<f64>,
}

/// Why a record identifies no output-error model.
#[derive(Debug, Clone, PartialEq)]
pub enum OutputErrorError {
    /// The ARX start of the same orders is refused.
    Start(ArxError),
    /// The start's poles could not be computed.
    Poles(String),
}

impl fmt::Display for OutputErrorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start(cause) => write!(
                f,
                "the output-error fit starts from ARX, which refused: {cause}"
            ),
            Self::Poles(cause) => write!(
                f,
                "the output-error start poles could not be computed: {cause}"
            ),
        }
    }
}

impl std::error::Error for OutputErrorError {}

/// Fit the output-error model `q^-nk B(q)/F(q)` with `nf = orders.na` poles and `orders.nb` taps.
///
/// # Errors
/// [`OutputErrorError`]: the ARX start refused, or its poles not computable.
pub fn fit_oe(
    input: &[f64],
    output: &[f64],
    orders: ArxOrders,
) -> Result<OutputError, OutputErrorError> {
    let start = fit_arx(input, output, orders).map_err(OutputErrorError::Start)?;
    let stable: Vec<c64> = roots(&start.denominator)
        .map_err(OutputErrorError::Poles)?
        .into_iter()
        .map(|r| if r.norm() >= 1.0 { 0.95 / r.conj() } else { r })
        .collect();
    let nf = orders.na;
    let mut theta0 = monic_from_roots(&stable)[1..].to_vec();
    theta0.extend_from_slice(&start.numerator);
    let nk = orders.nk;
    let model = |theta: &[f64]| {
        let mut den = Vec::with_capacity(nf + 1);
        den.push(1.0);
        den.extend_from_slice(&theta[..nf]);
        (theta[nf..].to_vec(), den)
    };
    let residual = |theta: &[f64]| {
        let (num, den) = model(theta);
        simulate(&num, &den, nk, input)
            .iter()
            .zip(output)
            .map(|(s, y)| s - y)
            .collect::<Vec<_>>()
    };
    let width = theta0.len();
    let fit = bounded_least_squares(
        &residual,
        &theta0,
        &vec![f64::NEG_INFINITY; width],
        &vec![f64::INFINITY; width],
        &BoundedOptions::default(),
    );
    let (numerator, denominator) = model(&fit.x);
    let nrmse = nrmse(output, &simulate(&numerator, &denominator, nk, input));
    Ok(OutputError {
        denominator,
        numerator,
        delay: nk,
        nrmse,
    })
}

/// Pole and zero counts of a continuous `H(s)` (proper: `zeros <= poles`, `poles >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TfOrders {
    pub poles: usize,
    pub zeros: usize,
}

/// A fitted continuous model: descending powers of `s`, `denominator` monic, input dead time `delay` samples.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousFit {
    pub numerator: Vec<f64>,
    pub denominator: Vec<f64>,
    pub delay: usize,
    pub nrmse: Option<f64>,
}

/// Why a record identifies no continuous transfer function.
#[derive(Debug, Clone, PartialEq)]
pub enum TfFitError {
    /// `zeros > poles` (no causal realization) or no pole.
    Improper(TfOrders),
    /// The sample period is not positive and finite.
    Period(f64),
    /// The delay range is empty.
    NoDelay,
    /// The discrete start refused.
    Start(OutputErrorError),
    /// A start pole at `z = 0` has no continuous image `ln(z)/T`.
    PoleAtOrigin,
}

impl fmt::Display for TfFitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Improper(o) => {
                write!(f, "H(s) must be proper with at least one pole: got {} poles, {} zeros", o.poles, o.zeros)
            }
            Self::Period(t) => write!(f, "the sample period must be positive and finite, got {t}"),
            Self::NoDelay => write!(f, "the delay range is empty: give at least one candidate delay"),
            Self::Start(cause) => write!(f, "the transfer-function fit starts from output error, which refused: {cause}"),
            Self::PoleAtOrigin => write!(
                f,
                "a start pole at z = 0 has no continuous image: lower the pole count or sample faster than the plant"
            ),
        }
    }
}

impl std::error::Error for TfFitError {}

/// The ZOH-sampled response of `num/den` to `input` held between samples, `delay` samples late, from rest; `None`
/// when `num/den` has no realization or its hold refuses.
#[must_use]
pub fn zoh_response(
    num: &[f64],
    den: &[f64],
    period: f64,
    delay: usize,
    input: &[f64],
) -> Option<Vec<f64>> {
    let system: StateSpace = transfer_function(num, den).ok()?.zoh(period).ok()?;
    let mut x = vec![0.0; system.states()];
    let mut y = Vec::with_capacity(input.len());
    for k in 0..input.len() {
        let u = [if k >= delay { input[k - delay] } else { 0.0 }];
        y.push(system.output(&x, &u).ok()?[0]);
        x = system.dynamics(&x, &u).ok()?;
    }
    Some(y)
}

/// Fit `H(s) e^{-s d period}` of `orders` to the aligned records sampled at `period`, the delay `d` searched over
/// `delays` whole samples (one value fixes it).
///
/// # Errors
/// [`TfFitError`]: improper orders, a bad period, an empty delay range, a refused start, a start pole at `z = 0`.
pub fn fit_tf(
    input: &[f64],
    output: &[f64],
    period: f64,
    orders: TfOrders,
    delays: RangeInclusive<usize>,
) -> Result<ContinuousFit, TfFitError> {
    let TfOrders { poles, zeros } = orders;
    if poles == 0 || zeros > poles {
        return Err(TfFitError::Improper(orders));
    }
    if !(period.is_finite() && period > 0.0) {
        return Err(TfFitError::Period(period));
    }
    // ZOH sampling makes a strictly proper H one sample late and leaves a biproper one direct.
    let base = usize::from(zeros < poles);
    let split = |theta: &[f64]| {
        let mut den = vec![1.0];
        den.extend_from_slice(&theta[..poles]);
        (theta[poles..].to_vec(), den)
    };
    let mut best: Option<ContinuousFit> = None;
    for d in delays {
        let oe = fit_oe(
            input,
            output,
            ArxOrders {
                na: poles,
                nb: poles + 1 - base,
                nk: d + base,
            },
        )
        .map_err(TfFitError::Start)?;
        let poles_z = roots(&oe.denominator)
            .map_err(|why| TfFitError::Start(OutputErrorError::Poles(why)))?;
        if poles_z.iter().any(|z| z.norm() == 0.0) {
            return Err(TfFitError::PoleAtOrigin);
        }
        let poles_s: Vec<c64> = poles_z.iter().map(|z| z.ln() / period).collect();
        let den = monic_from_roots(&poles_s);
        let dc = oe.numerator.iter().sum::<f64>() / oe.denominator.iter().sum::<f64>();
        let mut theta0 = den[1..].to_vec();
        theta0.extend(core::iter::repeat_n(0.0, zeros));
        theta0.push(dc * den[poles]);
        let residual = |theta: &[f64]| {
            let (num, den) = split(theta);
            zoh_response(&num, &den, period, d, input).map_or_else(
                || vec![f64::INFINITY; output.len()],
                |y| y.iter().zip(output).map(|(s, o)| s - o).collect(),
            )
        };
        let width = theta0.len();
        let fit = bounded_least_squares(
            &residual,
            &theta0,
            &vec![f64::NEG_INFINITY; width],
            &vec![f64::INFINITY; width],
            &BoundedOptions::default(),
        );
        let (numerator, denominator) = split(&fit.x);
        let nrmse = zoh_response(&numerator, &denominator, period, d, input)
            .and_then(|y| nrmse(output, &y));
        let candidate = ContinuousFit {
            numerator,
            denominator,
            delay: d,
            nrmse,
        };
        let score = |c: &ContinuousFit| c.nrmse.unwrap_or(f64::INFINITY);
        if best.as_ref().is_none_or(|b| score(&candidate) < score(b)) {
            best = Some(candidate);
        }
    }
    best.ok_or(TfFitError::NoDelay)
}
