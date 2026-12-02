//! Spline bases: tensor-product B-spline jets, knot refinement, rational (NURBS) quotient jets
//! and the physical pullback of a spline chart.

pub mod basis;
pub mod map;
pub mod rational;

#[cfg(test)]
mod tests;
