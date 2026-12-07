//! Special functions of a real argument.
//!
//! [`bessel`] holds the integer-order cylinder functions: `J_n`, `Y_n`, their derivatives and the Hankel function
//! `H_n^(1) = J_n + i Y_n`, one order at a time or every order `0..=N` at one argument in one call
//! ([`bessel_orders`], [`bessel_j_orders`]).

mod bessel;

pub use bessel::{
    bessel_j, bessel_j_orders, bessel_j_prime, bessel_orders, bessel_y, bessel_y_prime, hankel1,
    hankel1_prime, BesselError, BesselOrders,
};
