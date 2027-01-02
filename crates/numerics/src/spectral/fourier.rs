//! Discrete Fourier projection and synthesis on uniform grids.

#![allow(clippy::cast_precision_loss)] // phase residues are bounded by in-memory sample counts

use std::f64::consts::TAU;
use std::fmt;

use super::chirp::chirp_bins;

/// Refusals from a Fourier transform or synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DftError {
    /// A sampled axis has length zero.
    EmptyAxis(&'static str),
    /// The provided field length differs from its declared grid size.
    Shape { expected: usize, got: usize },
    /// The caller requested an index outside a sampled axis; no implicit aliasing.
    Bin {
        axis: &'static str,
        index: usize,
        length: usize,
    },
    /// A scalar or complex component of an input sample or Fourier mode is not finite.
    NonfiniteInput { index: usize },
    /// An output coefficient or synthesized sample does not fit in the representation.
    NonfiniteOutput,
    /// The input or output shape exceeds the index or allocation range.
    ShapeOverflow,
}

impl fmt::Display for DftError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyAxis(axis) => write!(formatter, "DFT needs a nonempty {axis} axis"),
            Self::Shape { expected, got } => {
                write!(formatter, "DFT grid expects {expected} samples, got {got}")
            }
            Self::Bin {
                axis,
                index,
                length,
            } => write!(formatter, "DFT {axis} bin {index} is outside 0..{length}"),
            Self::NonfiniteInput { index } => {
                write!(formatter, "DFT input {index} is not finite")
            }
            Self::NonfiniteOutput => formatter.write_str("DFT result is not finite"),
            Self::ShapeOverflow => formatter
                .write_str("DFT grid or result shape exceeds the index or allocation range"),
        }
    }
}

impl std::error::Error for DftError {}

fn check_axis(
    axis: &'static str,
    count: usize,
    bins: impl IntoIterator<Item = usize>,
) -> Result<(), DftError> {
    if count == 0 {
        return Err(DftError::EmptyAxis(axis));
    }
    if let Some(index) = bins.into_iter().find(|&bin| bin >= count) {
        return Err(DftError::Bin {
            axis,
            index,
            length: count,
        });
    }
    Ok(())
}

fn sample_scale(samples: impl IntoIterator<Item = [f64; 2]>) -> Result<f64, DftError> {
    let mut scale = 0.0_f64;
    for (index, [real, imaginary]) in samples.into_iter().enumerate() {
        if !real.is_finite() || !imaginary.is_finite() {
            return Err(DftError::NonfiniteInput { index });
        }
        scale = scale.max(real.abs()).max(imaginary.abs());
    }
    Ok(if scale == 0.0 { 1.0 } else { scale })
}

/// The residues `j k mod N` of one bin `k`, without a growing angle or an overflowing index product.
struct Phase {
    count: usize,
    bin: usize,
    residue: usize,
}

impl Phase {
    fn new(count: usize, bin: usize) -> Self {
        Self {
            count,
            bin,
            residue: 0,
        }
    }

    fn next(&mut self) -> usize {
        let residue = self.residue;
        let wrap_at = self.count - self.bin;
        self.residue = if residue >= wrap_at {
            residue - wrap_at
        } else {
            residue + self.bin
        };
        residue
    }
}

/// `(sin, cos)` of `2 pi residue / count`.
fn root(count: usize, residue: usize) -> (f64, f64) {
    // These exact grid roots need no trigonometric approximation. A tiny stray real or
    // imaginary component is not harmless when rescaled by a large input amplitude.
    if residue == 0 {
        return (0.0, 1.0);
    }
    if count.is_multiple_of(2) && residue == count / 2 {
        return (0.0, -1.0);
    }
    if count.is_multiple_of(4) {
        let quarter = count / 4;
        if residue == quarter {
            return (1.0, 0.0);
        }
        if residue == count - quarter {
            return (-1.0, 0.0);
        }
    }
    (TAU * residue as f64 / count as f64).sin_cos()
}

/// Every root of one count, for a transform that reads most of them again in each bin.
pub(super) fn roots(count: usize) -> Vec<(f64, f64)> {
    (0..count).map(|residue| root(count, residue)).collect()
}

fn rotate([real, imaginary]: [f64; 2], (sine, cosine): (f64, f64)) -> [f64; 2] {
    [
        real * cosine - imaginary * sine,
        imaginary * cosine + real * sine,
    ]
}

/// Neumaier compensation retains a small term after larger terms cancel.
fn accumulate(sum: &mut [f64; 2], correction: &mut [f64; 2], rotated: [f64; 2]) {
    for i in 0..2 {
        crate::neumaier_add(&mut sum[i], &mut correction[i], rotated[i]);
    }
}

/// Same forward sum for real and complex samples. Callers validate `bin < count`.
pub(super) fn forward_bin(
    count: usize,
    bin: usize,
    samples: impl IntoIterator<Item = [f64; 2]>,
) -> [f64; 2] {
    projected(count, bin, samples, |residue| root(count, residue))
}

/// [`forward_bin`] with its roots read from the table [`roots`] made of the same count, bit for bit the same sum.
pub(super) fn forward_bin_by(
    table: &[(f64, f64)],
    bin: usize,
    samples: impl IntoIterator<Item = [f64; 2]>,
) -> [f64; 2] {
    projected(table.len(), bin, samples, |residue| table[residue])
}

fn projected(
    count: usize,
    bin: usize,
    samples: impl IntoIterator<Item = [f64; 2]>,
    root: impl Fn(usize) -> (f64, f64),
) -> [f64; 2] {
    let mut phase = Phase::new(count, bin);
    let mut sum = [0.0_f64; 2];
    let mut correction = [0.0; 2];
    for sample in samples {
        let (sine, cosine) = root(phase.next());
        accumulate(&mut sum, &mut correction, rotate(sample, (-sine, cosine)));
    }
    [sum[0] + correction[0], sum[1] + correction[1]]
}

/// The coefficients `bins` of `samples`, each below their count: [`chirp_bins`] where it pays, else each bin's own sum.
pub(super) fn forward_bins(samples: &[[f64; 2]], bins: &[usize]) -> Vec<[f64; 2]> {
    chirp_bins(samples, bins).unwrap_or_else(|| {
        let table = roots(samples.len());
        (bins.iter())
            .map(|&bin| forward_bin_by(&table, bin, samples.iter().copied()))
            .collect()
    })
}

fn restore_scale(coefficient: [f64; 2], scale: f64) -> Result<[f64; 2], DftError> {
    let raw = coefficient.map(|part| part * scale);
    if raw.iter().all(|part| part.is_finite()) {
        Ok(raw)
    } else {
        Err(DftError::NonfiniteOutput)
    }
}

/// Selected bins of `sum_j x_j exp(-i 2 pi j k/N)`, in caller order (including repetitions).
///
/// # Errors
/// Refuses an empty series, out-of-range bin, nonfinite sample or unrepresentable raw coefficient.
pub fn dft_bins(samples: &[[f64; 2]], bins: &[usize]) -> Result<Vec<[f64; 2]>, DftError> {
    check_axis("sample", samples.len(), bins.iter().copied())?;
    let scale = sample_scale(samples.iter().copied())?;
    // If global scaling would erase a nonzero component, prefer a finite
    // unscaled projection. Keep the scaled route when the raw sum overflows.
    let loses_sample = scale > 1.0
        && samples
            .iter()
            .flatten()
            .any(|&part| part != 0.0 && part / scale == 0.0);
    let normalized: Vec<_> = (samples.iter())
        .map(|sample| sample.map(|part| part / scale))
        .collect();
    (bins.iter().zip(forward_bins(&normalized, bins)))
        .map(|(&bin, coefficient)| {
            if loses_sample {
                let raw = forward_bin(samples.len(), bin, samples.iter().copied());
                if raw.iter().all(|part| part.is_finite()) {
                    return Ok(raw);
                }
            }
            restore_scale(coefficient, scale)
        })
        .collect()
}

/// Selected forward DFT of a row-major real `time × space` grid. The row-major result uses
/// the requested temporal and spatial bin order. Coefficients are unnormalized; peak, phase,
/// and sector policies belong to the consumer.
///
/// # Errors
/// Refuses empty axes, mismatched/overflowing shapes, invalid bins or nonfinite data/coefficient.
pub fn dft2_bins(
    field: &[f64],
    (time_count, space_count): (usize, usize),
    time_bins: &[usize],
    space_bins: &[usize],
) -> Result<Vec<[f64; 2]>, DftError> {
    check_axis("time", time_count, time_bins.iter().copied())?;
    check_axis("space", space_count, space_bins.iter().copied())?;
    let expected = time_count
        .checked_mul(space_count)
        .ok_or(DftError::ShapeOverflow)?;
    if expected != field.len() {
        return Err(DftError::Shape {
            expected,
            got: field.len(),
        });
    }
    // Scale only after both passes: a spatial intermediate may exceed f64 even though the
    // requested 2-D coefficient fits after temporal cancellation.
    let scale = sample_scale(field.iter().map(|&sample| [sample, 0.0]))?;
    let count = time_bins
        .len()
        .checked_mul(space_bins.len())
        .ok_or(DftError::ShapeOverflow)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(count)
        .map_err(|_| DftError::ShapeOverflow)?;
    coefficients.resize(count, [0.0; 2]);
    let mut spatial = Vec::new();
    spatial
        .try_reserve_exact(time_count)
        .map_err(|_| DftError::ShapeOverflow)?;
    // A repeated request is still a separate output cell, but needs neither
    // another spatial pass nor another temporal projection of the same column.
    let mut columns_by_bin = std::collections::BTreeMap::<_, Vec<_>>::new();
    for (column, &bin) in space_bins.iter().enumerate() {
        columns_by_bin.entry(bin).or_default().push(column);
    }
    let mut rows_by_bin = std::collections::BTreeMap::<_, Vec<_>>::new();
    for (row, &bin) in time_bins.iter().enumerate() {
        rows_by_bin.entry(bin).or_default().push(row);
    }
    let fill_spatial = |output: &mut Vec<[f64; 2]>, space_bin, divisor| {
        output.clear();
        output.extend(field.chunks_exact(space_count).map(|row| {
            forward_bin(
                space_count,
                space_bin,
                row.iter().map(|&sample| [sample / divisor, 0.0]),
            )
        }));
    };
    let loses_sample = scale > 1.0 && field.iter().any(|&x| x != 0.0 && x / scale == 0.0);
    let mut unscaled = Vec::new();
    if loses_sample {
        unscaled
            .try_reserve_exact(time_count)
            .map_err(|_| DftError::ShapeOverflow)?;
    }
    for (space_bin, columns) in columns_by_bin {
        let raw_available = if loses_sample {
            fill_spatial(&mut unscaled, space_bin, 1.);
            unscaled.iter().flatten().all(|x| x.is_finite())
        } else {
            false
        };
        let mut scaled_ready = !raw_available;
        if scaled_ready {
            fill_spatial(&mut spatial, space_bin, scale);
        }
        for (&time_bin, rows) in &rows_by_bin {
            let raw =
                raw_available.then(|| forward_bin(time_count, time_bin, unscaled.iter().copied()));
            let raw = if let Some(finite) = raw.filter(|value| value.iter().all(|x| x.is_finite()))
            {
                finite
            } else {
                if !scaled_ready {
                    fill_spatial(&mut spatial, space_bin, scale);
                    scaled_ready = true;
                }
                let normalized = forward_bin(time_count, time_bin, spatial.iter().copied());
                restore_scale(normalized, scale)?
            };
            for &row in rows {
                for &column in &columns {
                    coefficients[row * space_bins.len() + column] = raw;
                }
            }
        }
    }
    Ok(coefficients)
}

/// Synthesize a time-major open grid from sparse `(time_bin, space_bin, [re, im])` Fourier-series modes.
///
/// Each mode contributes its coefficient times the positive complex phase on both axes. The coefficients
/// are already normalized: divide raw forward bins by the grid sample count before passing them here.
/// This function does not infer conjugate partners, double amplitudes or wrap out-of-range bin indices.
///
/// # Errors
/// Refuses empty axes, overflowing shapes, out-of-range bins and nonfinite modes or output samples.
pub fn synthesize_fourier_2d(
    shape: (usize, usize),
    modes: &[(usize, usize, [f64; 2])],
) -> Result<Vec<[f64; 2]>, DftError> {
    let (count, scale) = synthesis_parameters(shape, modes)?;
    let mut samples = synthesize_with_scale(shape, count, modes, scale)?;
    for sample in &mut samples {
        *sample = restore_scale(*sample, scale)?;
    }
    Ok(samples)
}

/// The real part of the same time-major Fourier series as [`synthesize_fourier_2d`].
///
/// Discarded quadrature values need not fit in `f64`. This does not double
/// amplitudes or infer conjugate partners.
///
/// # Errors
/// Refuses empty axes, overflowing shapes, out-of-range bins, nonfinite modes,
/// or unrepresentable real output samples.
pub fn synthesize_real_fourier_2d(
    shape: (usize, usize),
    modes: &[(usize, usize, [f64; 2])],
) -> Result<Vec<f64>, DftError> {
    let (count, scale) = synthesis_parameters(shape, modes)?;
    // Prefer the raw real projection: scaling against a large quadrature
    // coefficient could round an otherwise representable real term to zero.
    let mut samples = synthesize_with_scale(shape, count, modes, 1.0)?;
    if samples.iter().any(|sample| !sample[0].is_finite()) {
        let scaled = synthesize_with_scale(shape, count, modes, scale)?;
        for (sample, [re, _]) in samples.iter_mut().zip(scaled) {
            if !sample[0].is_finite() {
                sample[0] = re * scale;
            }
        }
    }
    let mut real = Vec::new();
    real.try_reserve_exact(samples.len())
        .map_err(|_| DftError::ShapeOverflow)?;
    for [re, _] in samples {
        if !re.is_finite() {
            return Err(DftError::NonfiniteOutput);
        }
        real.push(re);
    }
    Ok(real)
}

fn synthesis_parameters(
    (time_count, space_count): (usize, usize),
    modes: &[(usize, usize, [f64; 2])],
) -> Result<(usize, f64), DftError> {
    check_axis("time", time_count, modes.iter().map(|mode| mode.0))?;
    check_axis("space", space_count, modes.iter().map(|mode| mode.1))?;
    let count = time_count
        .checked_mul(space_count)
        .ok_or(DftError::ShapeOverflow)?;
    let scale = sample_scale(modes.iter().map(|mode| mode.2))?;
    Ok((count, scale))
}

fn synthesize_with_scale(
    (time_count, space_count): (usize, usize),
    count: usize,
    modes: &[(usize, usize, [f64; 2])],
    scale: f64,
) -> Result<Vec<[f64; 2]>, DftError> {
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| DftError::ShapeOverflow)?;
    samples.resize(count, [0.0; 2]);
    if modes.is_empty() {
        return Ok(samples);
    }
    let mut corrections = Vec::new();
    corrections
        .try_reserve_exact(count)
        .map_err(|_| DftError::ShapeOverflow)?;
    corrections.resize(count, [0.0; 2]);
    let mut space_phases = Vec::new();
    space_phases
        .try_reserve_exact(space_count)
        .map_err(|_| DftError::ShapeOverflow)?;
    for &(time_bin, space_bin, mode) in modes {
        let mut space_phase = Phase::new(space_count, space_bin);
        space_phases.clear();
        space_phases.extend((0..space_count).map(|_| root(space_count, space_phase.next())));
        let mut time_phase = Phase::new(time_count, time_bin);
        let normalized = mode.map(|component| component / scale);
        // Reuse the spatial roots across all time samples: no sin_cos per mode per grid cell.
        for (row, corrections) in samples
            .chunks_exact_mut(space_count)
            .zip(corrections.chunks_exact_mut(space_count))
        {
            let at_time = rotate(normalized, root(time_count, time_phase.next()));
            for ((sample, correction), &phase) in row.iter_mut().zip(corrections).zip(&space_phases)
            {
                accumulate(sample, correction, rotate(at_time, phase));
            }
        }
    }
    for (sample, correction) in samples.iter_mut().zip(corrections) {
        *sample = [sample[0] + correction[0], sample[1] + correction[1]];
    }
    Ok(samples)
}
