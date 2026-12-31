//! Quadrature rules on reference domains and step quadrature over sampled trajectories:
//! Gauss-Legendre on an interval, its tensor products on the square and cube, symmetric rules on
//! the triangle and tetrahedron, composite trajectory integration ([`trajectory`]) over
//! arbitrary non-uniform time grids, step-ordered accumulation ([`integrate_steps`]), and the reduction of weak
//! loads over issued samples and measures ([`weak`]).
//!
//! Only the rules live here; mapping a rule onto a physical element (Jacobians, element geometry) belongs to the
//! caller. Every rule states its domain explicitly: [`Interval`] picks `[-1, 1]` or `[0, 1]`, and a
//! [`SimplexRule`] carries barycentric points with weights as fractions of the simplex measure (summing to one),
//! converted to Cartesian reference coordinates by [`SimplexRule::reference`].

mod gauss;
mod simplex;
mod step;
pub mod trajectory;
pub mod weak;

pub use gauss::{gauss_legendre, tensor_cube, tensor_square, Interval};
pub use simplex::{
    collapsed_tetrahedron, grundmann_moeller, tetrahedron_of_degree, triangle_of_degree,
    SimplexRule,
};
pub use step::integrate_steps;
pub use trajectory::{
    cumulative_trajectory, integrate_trajectory, trajectory_rms, StepQuadratureRule,
    TrajectoryQuadratureError,
};

/// A selectable rule family; the `order` passed to [`rule`] means what the variant says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleFamily {
    /// [`gauss_legendre`] on the interval; order = point count.
    GaussLegendre(Interval),
    /// [`tensor_square`] on the interval squared; order = points per axis.
    TensorSquare(Interval),
    /// [`tensor_cube`] on the interval cubed; order = points per axis.
    TensorCube(Interval),
    /// [`triangle_of_degree`]; order = degree asked.
    Triangle,
    /// [`tetrahedron_of_degree`]; order = degree asked.
    Tetrahedron,
    /// [`collapsed_tetrahedron`]; order = Gauss points per axis.
    CollapsedTetrahedron,
    /// [`grundmann_moeller`] on the triangle; order = index `s` (degree `2 s + 1`).
    GrundmannMoellerTriangle,
    /// [`grundmann_moeller`] on the tetrahedron; order = index `s` (degree `2 s + 1`).
    GrundmannMoellerTetrahedron,
}

/// A rule in its family's own convention: Cartesian points for the Gauss families, barycentric points with weights
/// as fractions of the measure for the simplex families.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    /// The degree up to which the rule is exact (per axis for the tensor rules).
    pub degree: u32,
    /// `(point, weight)`.
    pub points: Vec<(Vec<f64>, f64)>,
}

fn rows<const N: usize>(points: Vec<([f64; N], f64)>) -> Vec<(Vec<f64>, f64)> {
    points.into_iter().map(|(p, w)| (p.to_vec(), w)).collect()
}

fn from_simplex<const N: usize>(r: SimplexRule<N>) -> Rule {
    Rule {
        degree: r.degree,
        points: rows(r.points),
    }
}

/// The rule of `family` at `order`.
///
/// # Errors
/// As the family's typed constructor.
pub fn rule(family: RuleFamily, order: u32) -> Result<Rule, QuadratureError> {
    let gauss_degree = (2 * order).saturating_sub(1);
    let index = order as usize;
    Ok(match family {
        RuleFamily::GaussLegendre(i) => Rule {
            degree: gauss_degree,
            points: gauss_legendre(order, i)?
                .into_iter()
                .map(|(x, w)| (vec![x], w))
                .collect(),
        },
        RuleFamily::TensorSquare(i) => Rule {
            degree: gauss_degree,
            points: rows(tensor_square(order, i)?),
        },
        RuleFamily::TensorCube(i) => Rule {
            degree: gauss_degree,
            points: rows(tensor_cube(order, i)?),
        },
        RuleFamily::Triangle => from_simplex(triangle_of_degree(order)?),
        RuleFamily::Tetrahedron => from_simplex(tetrahedron_of_degree(order)?),
        RuleFamily::CollapsedTetrahedron => from_simplex(collapsed_tetrahedron(order)?),
        RuleFamily::GrundmannMoellerTriangle => from_simplex(grundmann_moeller::<3>(index)),
        RuleFamily::GrundmannMoellerTetrahedron => from_simplex(grundmann_moeller::<4>(index)),
    })
}

/// Why a rule could not be formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadratureError {
    /// A rule with zero points was asked for.
    ZeroPoints,
    /// Step `step` of [`integrate_steps`] carries `got` samples where the accumulator holds `expected`.
    Width {
        step: usize,
        expected: usize,
        got: usize,
    },
    /// No implemented rule on `shape` reaches `degree`; `highest` is the largest degree available.
    UnsupportedDegree {
        shape: &'static str,
        degree: u32,
        highest: u32,
    },
}

impl std::fmt::Display for QuadratureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroPoints => write!(f, "a quadrature rule needs at least one point"),
            Self::Width {
                step,
                expected,
                got,
            } => write!(
                f,
                "step {step} has {got} samples, the accumulator {expected}"
            ),
            Self::UnsupportedDegree {
                shape,
                degree,
                highest,
            } => write!(
                f,
                "no {shape} rule of degree {degree} is implemented (highest: {highest})"
            ),
        }
    }
}

impl std::error::Error for QuadratureError {}
