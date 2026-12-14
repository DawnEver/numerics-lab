//! Linear time-invariant phasor operators and events on exact exponential trajectories.
//!
//! * [`dynamic_stiffness`]: derivative-weighted sparse phasor assembly and shared direct solves.
//! * [`guard_scan`]: armed threshold arrivals of affine guard reads, tied to an instant `tie`, with `brentq`.
//! * [`first_crossing`]: the first downward zero of affine rows, bracketed on a spectrum lattice and polished.
//!
//! Moved from a downstream consumer's `laplace_net::control` on 2026-11-19 (user ruling: all numerics in the engine).

pub mod dynamic_stiffness;
pub mod first_crossing;
pub mod guard_scan;
