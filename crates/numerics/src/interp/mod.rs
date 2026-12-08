//! One-dimensional interpolation: the monotone PCHIP slope rule and the piecewise polynomial built on it.
//!
//! * [`pchip_slopes`]: scipy `PchipInterpolator`'s knot slopes (Fritsch-Carlson interior, Moler's edge rule).
//! * [`periodic_basis`]: the periodic uniform B-spline basis and its slope on the integer knots.
//! * [`RegularGrid`], [`BreakpointTable`]: N-D multilinear and 1-D jump-admitting table lookups.
//! * [`KnotVector`]: the general (open or floating, any multiplicity) B-spline basis with every derivative.
//! * [`NurbsSurface`], [`rational_basis_derivatives`]: rational bases, planar NURBS patches, knot-span quadrature.
//! * [`PiecewisePoly`]: scipy `PPoly` in the local power basis -- evaluation, derivatives, exact antiderivative.
//!
//! Both reproduce SciPy to `1e-12` (`tests/golden_interp.rs`). Moved here from motronics-studio's `core_num`
//! crate on 2026-11-19 (`bh::pchip_slopes`, `ppoly`), with no unit in the interface.

pub mod bspline;
pub mod lookup;
pub mod nurbs;
pub mod pchip;
pub mod ppoly;
pub mod uniform_bspline;

pub use bspline::{KnotError, KnotKind, KnotVector};
pub use lookup::{
    Between, BreakpointTable, LookupError, OutOfRange, RegularGrid, Side, TableOrder,
};
pub use nurbs::{
    chart, rational_basis_derivatives, NurbsError, NurbsSurface, PatchPoint, PatchQuadraturePoint,
};
pub use pchip::pchip_slopes;
pub use ppoly::PiecewisePoly;
pub use uniform_bspline::periodic_basis;
