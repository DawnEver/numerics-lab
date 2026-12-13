//! Linear time-invariant systems: state-space algebra, stability of characteristic polynomials, loop margins, modal
//! participation, identification from sampled records, and events on the exact trajectory of an LTI segment.
//!
//! * [`state_space`]: `(A, B, C, D)`, transfer-function realization, exact ZOH, interconnection, frequency response.
//! * [`stability`]: the one Routh-Hurwitz table; Schur and Kharitonov certificates reduce to it.
//! * [`margins`]: gain and phase margins of a SISO loop.
//! * [`participation`]: modal participation factors of a descriptor pencil.
//! * [`identification`]: ARX, output-error and continuous transfer-function fits.
//! * [`guard_scan`]: armed threshold arrivals of affine guard reads, tied to an instant `tie`, with `brentq`.
//! * [`first_crossing`]: the first downward zero of affine rows, bracketed on a spectrum lattice and polished.

pub mod first_crossing;
pub mod guard_scan;
pub mod identification;
pub mod margins;
pub mod participation;
pub mod stability;
pub mod state_space;

pub use identification::{
    fit_arx, fit_oe, fit_tf, nrmse, simulate, zoh_response, Arx, ArxError, ArxOrders, ContinuousFit, OutputError,
    OutputErrorError, TfFitError, TfOrders,
};
pub use margins::{margins, response, MarginError, Margins};
pub use participation::{modal_participation, participation_factors, ModalParticipation};
pub use stability::{is_hurwitz, is_kharitonov_hurwitz, is_schur, routh_hurwitz, RouthHurwitz, RouthHurwitzError};
pub use state_space::{transfer_function, zoh_flow, Bode, StateSpace, StateSpaceError};
