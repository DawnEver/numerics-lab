//! The BFGS secant pair and the two-loop recursion: the one inverse-model body behind every BFGS
//! form here -- the residual root-finders [`super::BfgsStrategy`] / [`super::LbfgsStrategy`] and the
//! objective minimizer's [`super::lbfgs::LbfgsMemory`].
//!
//! A secant pair is `s = x_{k+1} - x_k` and `y = g_{k+1} - g_k` (`g` a gradient or a residual).
//! [`two_loop`] applies the BFGS inverse model `H q` over the pairs on top of a caller-supplied `H0`
//! action, matrix-free: no dense `H` is ever formed.

use super::newton::{axpy, dot};

/// A curvature `y . s` (BFGS) or denominator `s . H y` (Broyden) at or below this magnitude carries
/// no information; the pair is skipped, never divided through.
pub const SECANT_FLOOR: f64 = 1e-30;

/// One BFGS secant pair with `rho = 1 / (y . s)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SecantPair {
    /// The step `x_{k+1} - x_k`.
    pub s: Vec<f64>,
    /// The gradient (or residual) change `g_{k+1} - g_k`.
    pub y: Vec<f64>,
    /// `1 / (y . s)`.
    pub rho: f64,
}

/// `H q` by the L-BFGS two-loop recursion over `pairs` (oldest first), `H0` applied by `apply_h0`.
///
/// Mathematically the dense `H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T` chain from `H0`;
/// BFGS and L-BFGS differ only in how many pairs they keep, so this one body serves both.
///
/// # Errors
/// Whatever `apply_h0` refuses, unchanged.
pub fn two_loop<E>(
    q: &[f64],
    pairs: &[SecantPair],
    apply_h0: impl FnOnce(&[f64]) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    let mut q = q.to_vec();
    let mut alphas = Vec::with_capacity(pairs.len());
    for pair in pairs.iter().rev() {
        let a = pair.rho * dot(&pair.s, &q);
        q = axpy(&q, -a, &pair.y);
        alphas.push(a);
    }
    let mut z = apply_h0(&q)?;
    // `alphas` was pushed newest first, so walking it backwards pairs it with `pairs` oldest first.
    for (pair, a) in pairs.iter().zip(alphas.iter().rev()) {
        let b = pair.rho * dot(&pair.y, &z);
        z = axpy(&z, a - b, &pair.s);
    }
    Ok(z)
}
