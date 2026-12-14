//! Special functions.
//!
//! Real-argument integer-order cylinder functions: `J_n`, `Y_n`, their derivatives and the Hankel function
//! `H_n^(1) = J_n + i Y_n`, one order at a time or every order `0..=N` at one argument in one call
//! ([`bessel_orders`], [`bessel_j_orders`]).
//!
//! With the `threaded` feature (`faer::c64`): complex-argument `J_n`, plain and scaled by `e^{-|Im z|}`
//! (`bessel_j_complex_orders`, `bessel_j_complex_scaled_orders`), the ratio `bessel_j0_over_j1` of the
//! round-wire skin-effect impedance, and the Kelvin functions `ber_n`, `bei_n` and their derivatives (`kelvin`,
//! `kelvin_scaled`).

mod bessel;
#[cfg(feature = "threaded")]
mod bessel_complex;

pub use bessel::{
    bessel_j, bessel_j_orders, bessel_j_prime, bessel_orders, bessel_y, bessel_y_prime, hankel1,
    hankel1_prime, BesselError, BesselOrders,
};
#[cfg(feature = "threaded")]
pub use bessel_complex::{
    bessel_j0_over_j1, bessel_j_complex, bessel_j_complex_orders, bessel_j_complex_scaled_orders,
    kelvin, kelvin_scaled, Kelvin,
};
