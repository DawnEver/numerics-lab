//! The uniform B-spline basis on the integer knots (D79 move of the motronics geometry crate's `periodic_basis`).

/// `n` as a float (a pole count or a degree is far below 2^32).
fn real(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The nonzero basis functions of the periodic uniform degree-`degree` B-spline of a `count`-pole polygon at `u`:
/// `(pole index, N(u), N'(u))` for the `degree + 1` poles of the span holding `u`, wrapped modulo `count`, lowest
/// first. Cox-de Boor on the integer knots; the slope is `N'_(i,p) = N_(i,p-1) - N_(i+1,p-1)` (unit knot spacing).
/// The curve `sum_i N_i(u) P_(i mod count)` is periodic in `count`.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // a curve parameter is a few thousand spans at most
pub fn periodic_basis(count: usize, degree: usize, u: f64) -> Vec<(usize, f64, f64)> {
    let span = u.floor() as i64;
    let start = u - u.floor();
    let mut values = vec![1.0];
    let mut lower = Vec::new();
    for order in 1..=degree {
        lower = values;
        let width = real(order);
        values = (0..=order)
            .map(|j| {
                // the function's first knot, relative to the span start
                let first = real(j) - width;
                let left = if j >= 1 {
                    (start - first) / width * lower[j - 1]
                } else {
                    0.0
                };
                let right = if j < order {
                    (first + width + 1.0 - start) / width * lower[j]
                } else {
                    0.0
                };
                left + right
            })
            .collect();
    }
    let modulus = i64::try_from(count.max(1)).unwrap_or(i64::MAX);
    let lowest = span - i64::try_from(degree).unwrap_or(0);
    (0..=degree)
        .map(|j| {
            let slope = if degree == 0 {
                0.0
            } else {
                let left = if j >= 1 { lower[j - 1] } else { 0.0 };
                let right = if j < degree { lower[j] } else { 0.0 };
                left - right
            };
            let index = (lowest + i64::try_from(j).unwrap_or(0)).rem_euclid(modulus);
            (usize::try_from(index).unwrap_or(0), values[j], slope)
        })
        .collect()
}
