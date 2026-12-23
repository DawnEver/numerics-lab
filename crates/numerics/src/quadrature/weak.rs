//! Weak load reductions on already evaluated test functions and physical quadrature measures.

use std::fmt;

/// A weak reduction that cannot produce its declared load or support.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeakLoadError {
    /// An issued basis column is outside the global support, including a negative column.
    Column(isize),
    /// The reduced load is not finite.
    Nonfinite,
    /// The relative support threshold is negative or nonfinite.
    InvalidSupportRatio,
    /// The rule touches no test function.
    EmptySupport,
}

impl fmt::Display for WeakLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Column(column) => write!(
                formatter,
                "weak load column {column} lies outside the basis"
            ),
            Self::Nonfinite => formatter.write_str("weak load is nonfinite"),
            Self::InvalidSupportRatio => {
                formatter.write_str("basis support ratio must be finite and nonnegative")
            }
            Self::EmptySupport => {
                formatter.write_str("the quadrature rule touches no basis function")
            }
        }
    }
}

impl std::error::Error for WeakLoadError {}

/// Sum signed contributions into a new vector in the caller's encounter order.
///
/// # Errors
/// Returns the first column outside the declared support.
pub fn scatter(
    size: usize,
    entries: impl IntoIterator<Item = (isize, f64)>,
) -> Result<Vec<f64>, isize> {
    let mut sum = vec![0.0; size];
    scatter_into(&mut sum, entries)?;
    Ok(sum)
}

/// Add signed contributions to existing rows without reordering or zeroing untouched rows.
///
/// # Errors
/// Returns the first out-of-range column; earlier contributions have already been added.
pub fn scatter_into(
    sum: &mut [f64],
    entries: impl IntoIterator<Item = (isize, f64)>,
) -> Result<(), isize> {
    for (column, value) in entries {
        let index = usize::try_from(column).map_err(|_| column)?;
        *sum.get_mut(index).ok_or(column)? += value;
    }
    Ok(())
}

fn weighted_samples<'a>(
    [points, width]: [usize; 2],
    sample: &'a impl Fn(usize, usize) -> f64,
    measure: &'a impl Fn(usize) -> f64,
) -> impl Iterator<Item = (usize, usize, f64)> + 'a {
    (0..points).flat_map(move |point| {
        let weight = measure(point);
        (0..width).map(move |local| (point, local, sample(point, local) * weight))
    })
}

fn finite_load(load: Vec<f64>) -> Result<Vec<f64>, WeakLoadError> {
    if load.iter().any(|value| !value.is_finite()) {
        return Err(WeakLoadError::Nonfinite);
    }
    Ok(load)
}

/// Integrate a scalar weak load on point-local supports, then scale it by a constant density.
/// The signed measure may already include a pointwise source.
///
/// # Errors
/// Refuses an out-of-range support column or a nonfinite result.
pub fn value_load(
    size: usize,
    shape: [usize; 2],
    support: impl Fn(usize, usize) -> isize,
    sample: impl Fn(usize, usize) -> f64,
    measure: impl Fn(usize) -> f64,
    density: f64,
) -> Result<Vec<f64>, WeakLoadError> {
    let entries = weighted_samples(shape, &sample, &measure)
        .map(|(point, local, value)| (support(point, local), value));
    let mut load = scatter(size, entries).map_err(WeakLoadError::Column)?;
    for value in &mut load {
        *value *= density;
    }
    finite_load(load)
}

/// Reduce each cell's scalar weak load first; then scatter cell totals in issued order.
///
/// # Errors
/// Refuses an out-of-range support column or a nonfinite result.
pub fn batched_value_load(
    size: usize,
    [cells, points, width]: [usize; 3],
    support: impl Fn(usize, usize) -> isize,
    sample: impl Fn(usize, usize, usize) -> f64,
    measure: impl Fn(usize, usize) -> f64,
    density: impl Fn(usize) -> f64,
) -> Result<Vec<f64>, WeakLoadError> {
    let mut load = vec![0.0; size];
    let mut local_load = vec![0.0; width];
    for cell in 0..cells {
        let source = density(cell);
        local_load.fill(0.0);
        let cell_samples = |point, local| sample(cell, point, local);
        let cell_measure = |point| source * measure(cell, point);
        for (_, local, value) in weighted_samples([points, width], &cell_samples, &cell_measure) {
            local_load[local] += value;
        }
        let entries = local_load
            .iter()
            .enumerate()
            .map(|(local, &value)| (support(cell, local), value));
        scatter_into(&mut load, entries).map_err(WeakLoadError::Column)?;
    }
    finite_load(load)
}

/// Pair physical vector test values with an issued cell vector before scalar integration.
///
/// # Errors
/// Refuses an out-of-range support column or a nonfinite result.
pub fn batched_vector_pairing_load(
    size: usize,
    [cells, points, width, axes]: [usize; 4],
    support: impl Fn(usize, usize) -> isize,
    sample: impl Fn(usize, usize, usize, usize) -> f64,
    measure: impl Fn(usize, usize) -> f64,
    vector: impl Fn(usize, usize) -> f64,
    scale: impl Fn(usize) -> f64,
) -> Result<Vec<f64>, WeakLoadError> {
    batched_value_load(
        size,
        [cells, points, width],
        support,
        |cell, point, local| {
            (0..axes)
                .map(|axis| sample(cell, point, local, axis) * vector(cell, axis))
                .sum()
        },
        measure,
        scale,
    )
}

/// Mark a basis column whose absolute activity strictly exceeds the relative threshold.
///
/// # Errors
/// Refuses invalid ratios, invalid load inputs, or quadrature with no active support.
pub fn active_basis_support(
    size: usize,
    shape: [usize; 2],
    support: impl Fn(usize, usize) -> isize,
    sample: impl Fn(usize, usize) -> f64,
    measure: impl Fn(usize) -> f64,
    ratio: f64,
) -> Result<Vec<bool>, WeakLoadError> {
    if !ratio.is_finite() || ratio < 0.0 {
        return Err(WeakLoadError::InvalidSupportRatio);
    }
    let activity = value_load(
        size,
        shape,
        support,
        |point, local| sample(point, local).abs(),
        |point| measure(point).abs(),
        1.0,
    )?;
    let largest = activity.iter().copied().fold(0.0_f64, f64::max);
    if largest == 0.0 {
        return Err(WeakLoadError::EmptySupport);
    }
    let cutoff = ratio * largest;
    Ok(activity.into_iter().map(|value| value > cutoff).collect())
}
