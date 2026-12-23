//! Physics-free numerical runtime — the Rust mirror of `python/numerics_lab/`.
//!
//! Nonlinear iteration, linear solves and time integration. It touches
//! no physics and no mesh: everything here is "given a system, drive the iterate".
//!
//! This is where the native-engine ruling
//! (scipy may be replaced) is cashed, so the one thing to keep in view while reading is that
//! the Python's `direct` backend is documented as bit-for-bit `scipy.sparse.linalg.spsolve`,
//! with every golden unchanged — a promise the port inherits and cannot quietly renegotiate.

#![forbid(unsafe_code)]

pub mod complex;
pub mod dense;
pub mod elementary;
#[cfg(feature = "threaded")]
pub mod integrators;
pub mod interp;
#[cfg(feature = "threaded")]
pub mod linear;
pub mod lti;
#[cfg(feature = "threaded")]
pub mod marching;
#[cfg(feature = "threaded")]
pub mod modes;
pub mod nonlinear;
#[cfg(feature = "threaded")]
pub mod parallel;
pub mod quadrature;
pub mod real;
pub mod refinement;
#[cfg(feature = "threaded")]
pub mod sparse;
pub mod special;
pub mod spectral;
pub mod statistics;
pub mod structural;
#[cfg(feature = "threaded")]
pub mod weights;

pub use complex::Complex64;

/// Single Neumaier compensated-summation step retaining small terms after large cancellations.
///
/// Leaves `comp` untouched if `sum + term` overflows so callers that rely on non-finite
/// propagation still observe the non-finite sum.
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let previous = *sum;
    let next = previous + term;
    if next.is_finite() {
        *comp += if previous.abs() >= term.abs() {
            (previous - next) + term
        } else {
            (term - next) + previous
        };
    }
    *sum = next;
}
