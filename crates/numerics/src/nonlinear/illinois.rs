//! Expanding positive bracket with Illinois false position, and a residual-slope line search; every
//! evaluation is caller-owned and issued once.

/// How a bracketed search ended without an error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outcome {
    Root(f64),
    Unbracketed,
    IterationLimit,
}

/// Why a bracketed search refused: its input, a sample, or the caller's evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum SearchError<E> {
    InvalidCoordinate,
    NonfiniteValue,
    FlatSecant,
    Evaluate(E),
}

/// # Errors
/// [`SearchError::InvalidCoordinate`] for an unusable input or trial, [`SearchError::NonfiniteValue`] for a
/// non-finite sample, [`SearchError::FlatSecant`] when two bracket values coincide, and the caller's own refusal
/// as [`SearchError::Evaluate`].
///
/// The lower endpoint is coordinate zero with an already measured negative
/// value. Each new physical sample is issued once. A repeated bound halves
/// its stale opposite value without inventing another evaluation.
#[allow(clippy::float_cmp)] // exact equality of two bracket values is the flat-secant sentinel
pub fn positive_root<E>(
    value_at_zero: f64,
    first: f64,
    ceiling: f64,
    relative_width: f64,
    max_iterations: usize,
    mut evaluate: impl FnMut(f64) -> Result<f64, E>,
) -> Result<Outcome, SearchError<E>> {
    if !value_at_zero.is_finite()
        || value_at_zero >= 0.0
        || !first.is_finite()
        || first <= 0.0
        || !ceiling.is_finite()
        || ceiling <= 0.0
        || !relative_width.is_finite()
        || relative_width < 0.0
    {
        return Err(SearchError::InvalidCoordinate);
    }
    let mut sample = |x: f64| {
        if !x.is_finite() || x <= 0.0 {
            return Err(SearchError::InvalidCoordinate);
        }
        let value = evaluate(x).map_err(SearchError::Evaluate)?;
        if !value.is_finite() {
            return Err(SearchError::NonfiniteValue);
        }
        Ok(value)
    };
    let (mut a, mut ga) = (0.0, value_at_zero);
    let mut b = first;
    let mut gb = sample(b)?;
    while gb <= 0.0 {
        if b >= ceiling {
            return Ok(Outcome::Unbracketed);
        }
        if gb == ga {
            return Err(SearchError::FlatSecant);
        }
        (a, ga, b) = (
            b,
            gb,
            (b - gb * (b - a) / (gb - ga)).max(2.0 * b).min(ceiling),
        );
        gb = sample(b)?;
    }
    let mut side = 0;
    let mut coordinate = b;
    for _ in 0..max_iterations {
        let previous = coordinate;
        if gb == ga {
            return Err(SearchError::FlatSecant);
        }
        coordinate = b - gb * (b - a) / (gb - ga);
        let g = sample(coordinate)?;
        if g > 0.0 {
            (b, gb) = (coordinate, g);
            if side == 1 {
                ga *= 0.5;
            }
            side = 1;
        } else {
            (a, ga) = (coordinate, g);
            if side == -1 {
                gb *= 0.5;
            }
            side = -1;
        }
        if (coordinate - previous).abs() <= relative_width * coordinate || g == 0.0 {
            return Ok(Outcome::Root(coordinate));
        }
    }
    Ok(Outcome::IterationLimit)
}

/// Search the bounded Newton direction using residual slopes only. A trial
/// outside its admissible domain returns `None`; other evaluation errors propagate.
/// Returns `None` if no trial can be evaluated.
///
/// # Errors
/// The residual's own hard error.
///
/// # Panics
/// Never: the accepted full step is read only after it was evaluated.
#[allow(clippy::float_cmp)]
// `s == 1.0` is the exact full-step sentinel
// `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
#[allow(clippy::manual_midpoint)]
pub fn directional_step<E>(
    mut residual: impl FnMut(&[f64]) -> Result<Option<Vec<f64>>, E>,
    u: &[f64],
    d: &[f64],
    r0: &[f64],
) -> Result<Option<Vec<f64>>, E> {
    const DIRECTIONAL_EVALS: usize = 12;
    const DIRECTIONAL_CURVATURE: f64 = 0.5;
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let point = |s: f64| -> Vec<f64> {
        if s == 1.0 {
            u.iter().zip(d).map(|(a, b)| a + b).collect()
        } else {
            u.iter().zip(d).map(|(a, b)| a + s * b).collect()
        }
    };
    let finite = |v: Option<Vec<f64>>| v.filter(|v| v.iter().all(|x| x.is_finite()));
    let g0 = dot(r0, d);
    let r1 = finite(residual(&point(1.0))?);
    let g1 = r1.as_ref().map(|r| dot(r, d));
    if r1.is_some() && (g0 >= 0.0 || g0.is_nan()) {
        return Ok(Some(point(1.0)));
    }
    if let Some(g1) = g1 {
        if g1 <= 0.0 {
            return Ok(Some(point(1.0)));
        }
        if g1 <= g0.abs() * DIRECTIONAL_CURVATURE
            && norm(r1.as_ref().expect("evaluated")) < norm(r0)
        {
            return Ok(Some(point(1.0)));
        }
    }
    let (mut lo, mut glo, mut hi, mut ghi) = (0.0_f64, g0, 1.0_f64, g1);
    let mut evaluated = g1.map(|_| 1.0);
    let mut side = 0i8;
    for _ in 0..DIRECTIONAL_EVALS {
        let s = match ghi {
            None => 0.5 * (lo + hi),
            Some(ghi) => {
                let t = lo - glo * (hi - lo) / (ghi - glo);
                if lo < t && t < hi {
                    t
                } else {
                    let diff = ghi - glo;
                    let ratio = glo / diff;
                    let t = lo - ratio * (hi - lo);
                    if diff != 0.0 && (-1.0..=0.0).contains(&ratio) && lo < t && t < hi {
                        t
                    } else {
                        0.5 * (lo + hi)
                    }
                }
            }
        };
        let Some(g) = finite(residual(&point(s))?).map(|r| dot(&r, d)) else {
            hi = s;
            ghi = None;
            side = 0;
            continue;
        };
        evaluated = Some(s);
        if -(g0.abs() * DIRECTIONAL_CURVATURE) <= g && g <= 0.0 {
            return Ok(Some(point(s)));
        }
        if g < 0.0 {
            lo = s;
            glo = g;
            if side == -1 {
                ghi = ghi.map(|v| v * 0.5);
            }
            side = -1;
        } else {
            hi = s;
            ghi = Some(g);
            if side == 1 {
                glo *= 0.5;
            }
            side = 1;
        }
    }
    if lo > 0.0 {
        return Ok(Some(point(lo)));
    }
    Ok(evaluated.map(point))
}
