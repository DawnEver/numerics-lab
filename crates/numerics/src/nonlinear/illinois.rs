//! Expanding positive bracket with Illinois false position; every evaluation is caller-owned and
//! issued once. The residual-slope line search is [`super::line_search::directional_line_search`].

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
