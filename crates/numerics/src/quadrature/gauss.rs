//! Gauss-Legendre rules and their tensor products.

use super::QuadratureError;

/// The reference interval of a one-dimensional rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interval {
    /// `[-1, 1]`, weights summing to 2.
    Symmetric,
    /// `[0, 1]`, weights summing to 1.
    Unit,
}

/// The `n`-point Gauss-Legendre rule on `interval`: `(node, weight)` pairs, nodes ascending, exact for polynomials
/// of degree `2 n - 1`. Nodes by Newton on `P_n` from Chebyshev-like starts.
///
/// # Errors
/// [`QuadratureError::ZeroPoints`] for `n = 0`.
pub fn gauss_legendre(n: u32, interval: Interval) -> Result<Vec<(f64, f64)>, QuadratureError> {
    if n == 0 {
        return Err(QuadratureError::ZeroPoints);
    }
    let count = f64::from(n);
    Ok((1..=n)
        .map(|i| {
            let index = f64::from(i);
            // Descending roots x_i of P_n; the unit node (1 - x_i) / 2 ascends and the symmetric
            // node is its affine image -1 + 2 t.
            let mut x = (std::f64::consts::PI * (index - 0.25) / (count + 0.5)).cos();
            let mut derivative = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let order = f64::from(k);
                    let p2 = ((2.0 * order - 1.0) * x * p1 - (order - 1.0) * p0) / order;
                    (p0, p1) = (p1, p2);
                }
                derivative = count * (x * p1 - p0) / (x * x - 1.0);
                let step = p1 / derivative;
                x -= step;
                if step.abs() < 1e-16 {
                    break;
                }
            }
            let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
            let (node, weight) = (0.5 * (1.0 - x), 0.5 * weight);
            match interval {
                Interval::Symmetric => (-1.0 + 2.0 * node, 2.0 * weight),
                Interval::Unit => (node, weight),
            }
        })
        .collect())
}

/// The tensor Gauss-Legendre rule on `interval`^2, `n` points per axis: `([x, y], weight)`, first axis fastest.
///
/// # Errors
/// As [`gauss_legendre`].
pub fn tensor_square(n: u32, interval: Interval) -> Result<Vec<([f64; 2], f64)>, QuadratureError> {
    let g = gauss_legendre(n, interval)?;
    Ok(g.iter()
        .flat_map(|&(y, wy)| g.iter().map(move |&(x, wx)| ([x, y], wx * wy)))
        .collect())
}

/// The tensor Gauss-Legendre rule on `interval`^3, `n` points per axis: `([x, y, z], weight)`, first axis fastest.
///
/// # Errors
/// As [`gauss_legendre`].
pub fn tensor_cube(n: u32, interval: Interval) -> Result<Vec<([f64; 3], f64)>, QuadratureError> {
    let g = gauss_legendre(n, interval)?;
    let mut out = Vec::with_capacity(g.len().pow(3));
    for &(z, wz) in &g {
        for &(y, wy) in &g {
            for &(x, wx) in &g {
                out.push(([x, y, z], wx * wy * wz));
            }
        }
    }
    Ok(out)
}
