//! Many bins of one long series in `O(N log N)`: Bluestein's chirp transform, for any count `N`.
//!
//! With `c_m = exp(-i pi m^2 / N)` and `j k = (j^2 + k^2 - (k - j)^2) / 2`, the forward sum is a convolution,
//! `X_k = c_k sum_j (x_j c_j) conj(c_(k - j))`, taken on a circle of a power of two that holds it whole. Its error
//! is that of a fast transform: about `eps log2 N` of the norm of all coefficients, shared by every bin, where the
//! compensated sum keeps each bin to its own round-off.

use super::fourier::roots;

type Complex = [f64; 2];

/// The samples up to which every bin is summed.
const SUMMED_SAMPLES: usize = 512;
/// The bins up to which each is summed, however long the series. Measured (optimized build): 5334 samples take 1.56 ms
/// by the chirp for any number of bins; the sums take 1.42 ms for 65 of them and 69.7 ms for 2667.
const SUMMED_BINS: usize = 64;
/// The magnitudes between which no product of the transform leaves the normal numbers.
const MAGNITUDES: std::ops::RangeInclusive<f64> = 1e-200..=1e200;

fn product([a, b]: Complex, [c, d]: Complex) -> Complex {
    [a * c - b * d, a * d + b * c]
}

const fn conjugate([real, imaginary]: Complex) -> Complex {
    [real, -imaginary]
}

/// The forward transform of `line`, its bins left in bit-reversed order; `turns` are `exp(-i 2 pi r / M)`.
fn forward(line: &mut [Complex], turns: &[Complex]) {
    let count = line.len();
    let mut size = count;
    while size > 1 {
        for block in line.chunks_exact_mut(size) {
            let (low, high) = block.split_at_mut(size / 2);
            let turns = turns.iter().step_by(count / size);
            for ((a, b), &turn) in low.iter_mut().zip(high).zip(turns) {
                let apart = [a[0] - b[0], a[1] - b[1]];
                *a = [a[0] + b[0], a[1] + b[1]];
                *b = product(apart, turn);
            }
        }
        size /= 2;
    }
}

/// The inverse of [`forward`] from its order, `M` times as large.
fn backward(line: &mut [Complex], turns: &[Complex]) {
    let count = line.len();
    let mut size = 2;
    while size <= count {
        for block in line.chunks_exact_mut(size) {
            let (low, high) = block.split_at_mut(size / 2);
            let turns = turns.iter().step_by(count / size);
            for ((a, b), &turn) in low.iter_mut().zip(high).zip(turns) {
                let turned = product(*b, conjugate(turn));
                *b = [a[0] - turned[0], a[1] - turned[1]];
                *a = [a[0] + turned[0], a[1] + turned[1]];
            }
        }
        size *= 2;
    }
}

/// `exp(-i 2 pi r / count)` of each residue `r`.
fn turns(count: usize) -> Vec<Complex> {
    (roots(count).into_iter())
        .map(|(sine, cosine)| [cosine, -sine])
        .collect()
}

/// The coefficients `bins` of `samples`, each below their count, in the order asked; none where the direct sum serves
/// better: a short series, few bins, or magnitudes near the ends of the range.
pub(super) fn chirp_bins(samples: &[Complex], bins: &[usize]) -> Option<Vec<Complex>> {
    let count = samples.len();
    if count <= SUMMED_SAMPLES || bins.len() <= SUMMED_BINS {
        return None;
    }
    let largest = (samples.iter().flatten()).fold(0.0_f64, |most, part| most.max(part.abs()));
    if !MAGNITUDES.contains(&largest) || samples.iter().flatten().any(|part| !part.is_finite()) {
        return None;
    }
    let circle = (2 * count - 1).checked_next_power_of_two()?;
    // m^2 mod 2 N, by (m + 1)^2 = m^2 + 2 m + 1.
    let halves = turns(2 * count);
    let chirp: Vec<Complex> = (0..count)
        .scan(0, |square, m| {
            let held = *square;
            *square = (held + 2 * m + 1) % (2 * count);
            Some(halves[held])
        })
        .collect();
    let turns = turns(circle);
    let mut line = vec![[0.0; 2]; circle];
    for ((cell, &sample), &turn) in line.iter_mut().zip(samples).zip(&chirp) {
        *cell = product(sample, turn);
    }
    let mut kernel = vec![[0.0; 2]; circle];
    for (m, &turn) in chirp.iter().enumerate() {
        kernel[m] = conjugate(turn);
        kernel[(circle - m) % circle] = conjugate(turn);
    }
    forward(&mut line, &turns);
    forward(&mut kernel, &turns);
    for (cell, &weight) in line.iter_mut().zip(&kernel) {
        *cell = product(*cell, weight);
    }
    backward(&mut line, &turns);
    let scale = 1.0 / circle as f64;
    Some(
        (bins.iter())
            .map(|&bin| product(line[bin], chirp[bin]).map(|part| part * scale))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::fourier::forward_bin_by;

    /// A series without structure: the fractional parts of a quadratic.
    fn rough(count: usize) -> Vec<Complex> {
        let part = |j: usize, rate: f64| (rate * (j * j) as f64 + 0.3 * j as f64).fract() - 0.5;
        (0..count)
            .map(|j| [part(j, 0.618_033_988_7), part(j, 0.414_213_562_3)])
            .collect()
    }

    #[test]
    fn the_chirp_gives_the_sums_within_a_fast_transforms_round_off() {
        for count in [513, 1009, 1024, 4096, 5334] {
            let samples = rough(count);
            let bins: Vec<usize> = (0..count).collect();
            let fast = chirp_bins(&samples, &bins).expect("a long series with every bin");
            let table = roots(count);
            let (mut apart, mut whole) = (0.0_f64, 0.0_f64);
            for (&bin, got) in bins.iter().zip(&fast) {
                let summed = forward_bin_by(&table, bin, samples.iter().copied());
                apart = apart.max((got[0] - summed[0]).hypot(got[1] - summed[1]));
                whole += summed[0].powi(2) + summed[1].powi(2);
            }
            let bar = f64::EPSILON * (count as f64).log2() * whole.sqrt();
            assert!(apart <= bar, "{count}: {apart:e} above {bar:e}");
        }
    }

    #[test]
    fn the_bins_come_as_they_are_asked_for() {
        let samples = rough(600);
        let every = chirp_bins(&samples, &(0..600).collect::<Vec<_>>()).unwrap();
        let asked: Vec<usize> = (0..100)
            .map(|k| (599 - 7 * k % 600) % 600)
            .chain([3, 3])
            .collect();
        let got = chirp_bins(&samples, &asked).unwrap();
        for (&bin, value) in asked.iter().zip(&got) {
            assert_eq!(value, &every[bin]);
        }
    }

    #[test]
    fn a_short_series_few_bins_and_the_ends_of_the_range_are_left_to_the_sum() {
        let every: Vec<usize> = (0..600).collect();
        assert!(chirp_bins(&rough(512), &every[..512]).is_none());
        assert!(chirp_bins(&rough(600), &every[..64]).is_none());
        for extreme in [f64::NAN, f64::INFINITY, 1e300] {
            let mut samples = rough(600);
            samples[7][0] = extreme;
            assert!(chirp_bins(&samples, &every).is_none(), "{extreme}");
        }
        assert!(chirp_bins(&vec![[1e-310, 0.0]; 600], &every).is_none());
        assert!(chirp_bins(&vec![[0.0; 2]; 600], &every).is_none());
    }
}
