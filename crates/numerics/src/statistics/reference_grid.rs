//! Two scattered result grids brought onto ONE grid, and the masks that clean one before comparing.
//!
//! A grid is rows of `(key, abscissa)`: the key groups rows (two keys within `key_atol` are the same
//! group) and only the abscissa is interpolated, linearly between the group's distinct abscissae.
//! Every reference row comes back accounted for -- a value, or a [`Reach`] naming why it has none --
//! in reference order. The cleaners return masks in the caller's row order and delete nothing.
//!
//! * [`resample`]: a source onto the reference rows, per key over the abscissa.
//! * [`Ladder::snap`] / [`reconcile`]: snap an achieved abscissa to its nominal rung; flag the rows
//!   the other run contradicts by more than a relative tolerance at the same ladder cell.
//! * [`local_spikes`]: per key, isolated outliers against a centered rolling median over the abscissa.
//! * [`spatial_outliers`]: isolated outliers against the median of the `k` nearest neighbors in the
//!   min-max normalized plane.

// Exact float equality is the algorithm: equal keys, a reference abscissa ON a solved one.
#![allow(clippy::float_cmp)]

use std::collections::HashMap;

use super::StatisticsError;

/// The nominal ladder `offset + i * step` that achieved abscissae aimed at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ladder {
    /// The rung spacing.
    pub step: f64,
    /// The abscissa of rung zero.
    pub offset: f64,
}

impl Ladder {
    /// `x` on its nearest rung, a tie going to the even rung.
    #[must_use]
    pub fn snap(self, x: f64) -> f64 {
        ((x - self.offset) / self.step).round_ties_even() * self.step + self.offset
    }

    /// The `(key, rung)` cell of a row, or `None` when either is NaN.
    fn cell(self, key: f64, x: f64) -> Option<(u64, u64)> {
        let rung = self.snap(x);
        if key.is_nan() || rung.is_nan() {
            return None;
        }
        // Round the actual binary value at decimal precision: rounding after scaling by 1e9
        // can turn values beside a decimal midpoint into exact ties.
        let bits = |v: f64| {
            let rounded: f64 = format!("{v:.9}").parse().expect("formatted non-NaN float");
            (rounded + 0.0).to_bits()
        };
        Some((bits(key), bits(rung)))
    }
}

/// `(keep_a, keep_b)`: a row is dropped when the OTHER run's median at its ladder cell is exceeded by
/// more than `tolerance` (relative), `value > (1 + tolerance) * other`. Rows are `[key, x, value]`.
///
/// Only the higher side is judged; a cell the other run never visited is kept.
#[must_use]
pub fn reconcile(
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    ladder: Ladder,
    tolerance: f64,
) -> (Vec<bool>, Vec<bool>) {
    type Cell = Option<(u64, u64)>;
    fn book(rows: &[[f64; 3]], ladder: Ladder) -> (Vec<Cell>, HashMap<(u64, u64), f64>) {
        let cells: Vec<_> = rows.iter().map(|&[k, x, _]| ladder.cell(k, x)).collect();
        let mut values = HashMap::<_, Vec<_>>::new();
        for (&cell, row) in cells.iter().zip(rows) {
            if let Some(cell) = cell {
                values.entry(cell).or_default().push(row[2]);
            }
        }
        let medians = values
            .into_iter()
            .map(|(c, mut v)| (c, median(&mut v)))
            .collect();
        (cells, medians)
    }
    fn keep(
        rows: &[[f64; 3]],
        cells: Vec<Cell>,
        other: &HashMap<(u64, u64), f64>,
        tol: f64,
    ) -> Vec<bool> {
        rows.iter()
            .zip(cells)
            .map(|(row, cell)| {
                !cell
                    .and_then(|c| other.get(&c))
                    .is_some_and(|&reference| row[2] > (1.0 + tol) * reference)
            })
            .collect()
    }
    let (cells_a, med_a) = book(a, ladder);
    let (cells_b, med_b) = book(b, ladder);
    (
        keep(a, cells_a, &med_b, tolerance),
        keep(b, cells_b, &med_a, tolerance),
    )
}

fn same_key(a: f64, b: f64, atol: f64) -> bool {
    a == b || (a - b).abs() <= atol
}

/// The median (mean of the middle two for an even count); NaN when any value is NaN. Sorts in place.
// `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
#[allow(clippy::manual_midpoint)]
fn median(values: &mut [f64]) -> f64 {
    if values.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// The test a spike fails.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Deviation {
    /// `|v - median| > tol`, in the value's own units (a bounded quantity).
    Absolute(f64),
    /// `v > factor * median` or `v < median / factor` (a strictly positive quantity spanning decades).
    Factor(f64),
}

/// Per key, rows deviating from the centered rolling median of `2 * half_window + 1` values over the
/// abscissa (the window clipped at the ends); the first and last row of each key are never flagged.
/// Rows are `[key, x, value]`.
///
/// # Errors
///
/// A [`Deviation::Factor`] of at most 1, or one over a value that is not strictly positive.
pub fn local_spikes(
    rows: &[[f64; 3]],
    key_atol: f64,
    half_window: usize,
    deviation: Deviation,
) -> Result<Vec<bool>, StatisticsError> {
    if let Deviation::Factor(factor) = deviation {
        if factor <= 1.0 {
            return Err(StatisticsError::Input("factor must be > 1".into()));
        }
        if rows.iter().any(|p| p[2] <= 0.0 || p[2].is_nan()) {
            return Err(StatisticsError::Input(
                "the multiplicative test needs a strictly positive quantity; use an absolute tolerance"
                    .into(),
            ));
        }
    }
    let mut keys: Vec<_> = rows.iter().map(|p| p[0]).filter(|v| !v.is_nan()).collect();
    keys.sort_unstable_by(f64::total_cmp);
    keys.dedup();
    let mut mask = vec![false; rows.len()];
    let mut window = Vec::new();
    for key in keys {
        let mut indices: Vec<_> = (0..rows.len())
            .filter(|&i| same_key(rows[i][0], key, key_atol))
            .collect();
        indices.sort_by(|&a, &b| {
            let x = |i: usize| {
                let t = rows[i][1];
                if t.is_nan() {
                    f64::NAN
                } else {
                    t + 0.0
                }
            };
            x(a).total_cmp(&x(b))
        });
        for (j, &i) in indices.iter().enumerate() {
            if j == 0 || j + 1 == indices.len() {
                mask[i] = false;
                continue;
            }
            window.clear();
            let start = j.saturating_sub(half_window);
            let end = j.saturating_add(half_window).min(indices.len() - 1);
            window.extend(indices[start..=end].iter().map(|&i| rows[i][2]));
            let m = median(&mut window);
            let v = rows[i][2];
            mask[i] = match deviation {
                Deviation::Absolute(tol) => (v - m).abs() > tol,
                Deviation::Factor(factor) => v > factor * m || v < m / factor,
            };
        }
    }
    Ok(mask)
}

/// Rows whose value differs by more than `tol` from the median of their `k` nearest neighbors in the
/// `(x, y)` plane, each axis min-max normalized over the finite rows. Rows are `[x, y, value]`; a row
/// with any non-finite entry takes no part and is never flagged.
///
/// # Errors
///
/// A negative `tol`, `k == 0`, at most `k` finite rows (no neighborhood could contradict a spike), or
/// a `tol` that flags every finite row (a deleted map, not a cleaned one).
pub fn spatial_outliers(
    rows: &[[f64; 3]],
    tol: f64,
    k: usize,
) -> Result<Vec<bool>, StatisticsError> {
    if tol < 0.0 {
        return Err(StatisticsError::Input(format!(
            "abs_tol must be >= 0, got {tol}"
        )));
    }
    if k == 0 {
        return Err(StatisticsError::Input("k must be >= 1".into()));
    }
    let indices: Vec<_> = (0..rows.len())
        .filter(|&i| rows[i].iter().all(|x| x.is_finite()))
        .collect();
    if indices.len() <= k {
        return Err(StatisticsError::Insufficient(format!(
            "only {} finite point(s) for a {k}-neighbor median: there is no neighborhood to \
             contradict a spike; a clean result would be vacuous",
            indices.len()
        )));
    }
    let scale = |axis: usize| {
        let (min, max) = indices
            .iter()
            .map(|&i| rows[i][axis])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), x| {
                (min.min(x), max.max(x))
            });
        let span = if max > min { max - min } else { 1.0 };
        indices
            .iter()
            .map(|&i| (rows[i][axis] - min) / span)
            .collect::<Vec<_>>()
    };
    let (xs, ys) = (scale(0), scale(1));
    let mut mask = vec![false; rows.len()];
    let mut neighbors = Vec::with_capacity(indices.len() - 1);
    let mut values = Vec::with_capacity(k);
    for (p, &i) in indices.iter().enumerate() {
        neighbors.clear();
        neighbors.extend(
            (0..indices.len())
                .filter(|&j| j != p)
                .map(|j| ((xs[j] - xs[p]).powi(2) + (ys[j] - ys[p]).powi(2), j)),
        );
        let (nearest, _, _) =
            neighbors.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        values.clear();
        values.extend(nearest.iter().map(|&(_, j)| rows[indices[j]][2]));
        values.push(rows[indices[neighbors[k - 1].1]][2]);
        mask[i] = (rows[i][2] - median(&mut values)).abs() > tol;
    }
    if indices.iter().all(|&i| mask[i]) {
        return Err(StatisticsError::Input(format!(
            "abs_tol={tol} flags every one of the {} finite points: that is not a denoised map but a \
             deleted one",
            indices.len()
        )));
    }
    Ok(mask)
}

/// How a reference row was reached by [`resample`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// Interpolated between (or equal to) the key's solved abscissae.
    Solved,
    /// Below the lowest solved abscissa, within the below-range budget: extrapolated on the first segment.
    Extrapolated,
    /// Fewer than two distinct source abscissae at this key: one point is not a line.
    KeyNotSolved,
    /// Below the lowest solved abscissa, beyond the budget.
    BelowSourceRange,
    /// Above the highest solved abscissa: the top of a sweep is the envelope, never extrapolated.
    AboveSourceRange,
}

/// The source rows of one key as `(abscissa, column means)`, sorted, repeated abscissae averaged.
fn curve(key: f64, source: &[[f64; 2]], columns: &[&[f64]], atol: f64) -> Vec<(f64, Vec<f64>)> {
    let mut indices: Vec<_> = (0..source.len())
        .filter(|&i| same_key(source[i][0], key, atol))
        .collect();
    let x = |i: usize| {
        let t = source[i][1];
        if t == 0.0 {
            0.0
        } else if t.is_nan() {
            f64::NAN
        } else {
            t
        }
    };
    indices.sort_by(|&a, &b| x(a).total_cmp(&x(b)));
    indices
        .chunk_by(|&a, &b| x(a).total_cmp(&x(b)).is_eq())
        .map(|rows| {
            #[allow(clippy::cast_precision_loss)]
            let n = rows.len() as f64;
            let means = columns
                .iter()
                .map(|c| rows.iter().map(|&i| c[i]).sum::<f64>() / n)
                .collect();
            (x(rows[0]), means)
        })
        .collect()
}

/// Every source column interpolated onto the reference rows `[key, x]`, per key over `x`.
///
/// Returns one full-length column per source column (NaN where unreached) and one [`Reach`] per
/// reference row, both in reference order. `below_budget` is a ceiling under the key's lowest solved
/// abscissa within which the first segment is extrapolated; nothing is extrapolated above.
///
/// # Errors
///
/// An empty reference, no columns, a column whose length is not the source's, or a negative
/// `key_atol` or `below_budget`.
pub fn resample(
    source: &[[f64; 2]],
    columns: &[&[f64]],
    reference: &[[f64; 2]],
    key_atol: f64,
    below_budget: f64,
) -> Result<(Vec<Vec<f64>>, Vec<Reach>), StatisticsError> {
    if reference.is_empty() || columns.is_empty() || columns.iter().any(|c| c.len() != source.len())
    {
        return Err(StatisticsError::Input(
            "reference and aligned source columns are required".into(),
        ));
    }
    if below_budget < 0.0 || key_atol < 0.0 {
        return Err(StatisticsError::Input(
            "key tolerance and below-range budget must be nonnegative".into(),
        ));
    }
    let mut cache = HashMap::new();
    let mut values = vec![vec![f64::NAN; reference.len()]; columns.len()];
    let mut reach = Vec::with_capacity(reference.len());
    for (row, &[key, x]) in reference.iter().enumerate() {
        let bits = if key == 0.0 { 0 } else { key.to_bits() };
        let xs = cache
            .entry(bits)
            .or_insert_with(|| curve(key, source, columns, key_atol));
        let status = if xs.len() < 2 {
            Reach::KeyNotSolved
        } else if x > xs[xs.len() - 1].0 {
            Reach::AboveSourceRange
        } else if x < xs[0].0 - below_budget {
            Reach::BelowSourceRange
        } else {
            let below = x < xs[0].0;
            if !x.is_nan() {
                let hi = xs.partition_point(|(t, _)| *t < x);
                let last = xs.len() - 1;
                if !below && xs[hi.min(last)].0 == x {
                    for (out, &y) in values.iter_mut().zip(&xs[hi.min(last)].1) {
                        out[row] = y;
                    }
                } else {
                    let hi = hi.clamp(1, last);
                    let (x0, y0) = &xs[hi - 1];
                    let (x1, y1) = &xs[hi];
                    for ((out, &a), &b) in values.iter_mut().zip(y0).zip(y1) {
                        let slope = (b - a) / (x1 - x0);
                        let y = a + slope * (x - x0);
                        out[row] = if !below && y.is_nan() {
                            let reverse = b + slope * (x - x1);
                            if reverse.is_nan() && a == b {
                                a
                            } else {
                                reverse
                            }
                        } else {
                            y
                        };
                    }
                }
            }
            if below {
                Reach::Extrapolated
            } else {
                Reach::Solved
            }
        };
        reach.push(status);
    }
    Ok((values, reach))
}

#[cfg(test)]
mod tests;
