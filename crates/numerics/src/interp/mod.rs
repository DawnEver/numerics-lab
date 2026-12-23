//! One-dimensional interpolation: the monotone PCHIP slope rule and the piecewise polynomial built on it.
//!
//! * [`pchip_slopes`]: scipy `PchipInterpolator`'s knot slopes (Fritsch-Carlson interior, Moler's edge rule).
//! * [`BSplineBasis`]: non-uniform B-spline and rational NURBS basis, arbitrary derivatives, Greville abscissae, and
//!   Boehm knot insertion.
//! * [`NurbsSurface`], [`chart`]: planar NURBS surface patches, geometric Jacobians, knot-span quadrature, and chart pullback.
//! * [`tensor_basis`], [`rational_basis`]: batched tensor-product jets over 1 to 3 directions and their quotients.
//! * [`bezier`]: planar rational Bezier pieces -- extraction, subdivision, points with tangents, ray parity.
//! * [`periodic_basis`]: the periodic uniform B-spline basis and its slope on the integer knots.
//! * [`RegularGrid`], [`BreakpointTable`]: N-D multilinear and 1-D jump-admitting table lookups.
//! * [`PiecewisePoly`]: scipy `PPoly` in the local power basis -- evaluation, derivatives, exact antiderivative.
//!
//! Both reproduce `SciPy` to `1e-12` (`tests/golden_interp.rs`), with a unit-free numeric interface.

pub mod bezier;
pub mod bspline;
pub mod lookup;
pub mod nurbs;
pub mod pchip;
pub mod ppoly;
pub mod tensor;
pub mod uniform_bspline;

pub use bspline::{field_knots, BSplineBasis, BSplineError, KnotInsertion, KnotKind};
pub use lookup::{
    Between, BreakpointTable, LookupError, OutOfRange, RegularGrid, Side, TableOrder,
};
pub use nurbs::{chart, NurbsError, NurbsSurface, PatchPoint, PatchQuadraturePoint};
pub use pchip::pchip_slopes;
pub use ppoly::PiecewisePoly;
pub use tensor::{
    greville_grid, layout_count, rational_basis, tensor_basis, RationalBasis, TensorBasis,
};
pub use uniform_bspline::periodic_basis;
