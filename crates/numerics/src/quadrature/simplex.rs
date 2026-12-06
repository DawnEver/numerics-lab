//! Rules on the reference triangle and tetrahedron.

use super::{gauss_legendre, Interval, QuadratureError};

/// A rule on an `N`-vertex simplex (`N = 3` triangle, `N = 4` tetrahedron) exact for polynomials up to `degree`.
///
/// Convention: points are barycentric coordinates (summing to one) and weights are fractions of the simplex
/// measure (summing to one). [`SimplexRule::reference`] gives the Cartesian form on the reference simplex.
#[derive(Debug, Clone, PartialEq)]
pub struct SimplexRule<const N: usize> {
    /// The total degree up to which the rule is exact.
    pub degree: u32,
    /// `(barycentric point, weight as a fraction of the measure)`.
    pub points: Vec<([f64; N], f64)>,
}

impl<const N: usize> SimplexRule<N> {
    /// The rule on the reference simplex with vertices the origin and the unit points `e_1 .. e_{N-1}`:
    /// Cartesian points `(l_1, .., l_{N-1})` and weights summing to its measure `1 / (N-1)!`.
    #[must_use]
    pub fn reference(&self) -> Vec<(Vec<f64>, f64)> {
        let measure = 1.0
            / (1..N)
                .map(|k| f64::from(u32::try_from(k).unwrap_or(u32::MAX)))
                .product::<f64>();
        self.points
            .iter()
            .map(|(l, w)| (l[1..].to_vec(), w * measure))
            .collect()
    }
}

/// The three cyclic permutations of `(1 - 2a, a, a)`.
fn orbit3(a: f64, w: f64) -> [([f64; 3], f64); 3] {
    let b = 1.0 - 2.0 * a;
    [([b, a, a], w), ([a, b, a], w), ([a, a, b], w)]
}

/// The six permutations of `(a, b, 1 - a - b)`.
fn orbit6(a: f64, b: f64, w: f64) -> [([f64; 3], f64); 6] {
    let c = 1.0 - a - b;
    [
        ([a, b, c], w),
        ([a, c, b], w),
        ([b, a, c], w),
        ([b, c, a], w),
        ([c, a, b], w),
        ([c, b, a], w),
    ]
}

const TRIANGLE_HIGHEST: u32 = 6;

/// The smallest implemented symmetric triangle rule exact to at least `degree`, all weights positive, all points
/// interior: degree 1 centroid (1 point), 2 (3 points at `(2/3, 1/6, 1/6)`), 4 Dunavant (6 points), 5 Radon (7
/// points), 6 Dunavant (12 points).
///
/// # Errors
/// [`QuadratureError::UnsupportedDegree`] above degree 6.
pub fn triangle_of_degree(degree: u32) -> Result<SimplexRule<3>, QuadratureError> {
    let third = 1.0 / 3.0;
    let (exact, points): (u32, Vec<([f64; 3], f64)>) = match degree {
        0 | 1 => (1, vec![([third; 3], 1.0)]),
        2 => (2, orbit3(1.0 / 6.0, third).to_vec()),
        3 | 4 => (
            4,
            [
                orbit3(0.445_948_490_915_964_9, 0.223_381_589_678_011_47),
                orbit3(0.091_576_213_509_770_74, 0.109_951_743_655_321_87),
            ]
            .concat(),
        ),
        5 => {
            let s = 15f64.sqrt();
            let mut p = vec![([third; 3], 9.0 / 40.0)];
            p.extend(orbit3((6.0 - s) / 21.0, (155.0 - s) / 1200.0));
            p.extend(orbit3((6.0 + s) / 21.0, (155.0 + s) / 1200.0));
            (5, p)
        }
        6 => {
            let mut p = orbit3(0.063_089_014_491_502_23, 0.050_844_906_370_206_82).to_vec();
            p.extend(orbit3(0.249_286_745_170_910_42, 0.116_786_275_726_379_37));
            p.extend(orbit6(
                0.053_145_049_844_816_95,
                0.310_352_451_033_784_4,
                0.082_851_075_618_373_58,
            ));
            (6, p)
        }
        _ => {
            return Err(QuadratureError::UnsupportedDegree {
                shape: "triangle",
                degree,
                highest: TRIANGLE_HIGHEST,
            })
        }
    };
    Ok(SimplexRule {
        degree: exact,
        points,
    })
}

/// The Duffy-collapsed Gauss rule on the tetrahedron, `n` Gauss points per axis (`n^3` points, all weights
/// positive), exact for total degree `2 n - 3`. Points ordered with the first collapsed axis slowest.
///
/// # Errors
/// [`QuadratureError::ZeroPoints`] for `n = 0`.
pub fn collapsed_tetrahedron(n: u32) -> Result<SimplexRule<4>, QuadratureError> {
    let g = gauss_legendre(n, Interval::Unit)?;
    let mut points = Vec::with_capacity(g.len().pow(3));
    for &(xi, wx) in &g {
        for &(eta, wy) in &g {
            for &(zeta, wz) in &g {
                let l1 = xi;
                let l2 = (1.0 - xi) * eta;
                let l3 = (1.0 - xi) * (1.0 - eta) * zeta;
                let w = 6.0 * wx * wy * wz * (1.0 - xi).powi(2) * (1.0 - eta);
                points.push(([1.0 - l1 - l2 - l3, l1, l2, l3], w));
            }
        }
    }
    Ok(SimplexRule {
        degree: (2 * n).saturating_sub(3),
        points,
    })
}

/// The smallest implemented tetrahedron rule exact to at least `degree`: degree 1 centroid, 2 the symmetric
/// 4-point rule, above that the [`collapsed_tetrahedron`] with the fewest points per axis. Every degree is reached.
///
/// # Errors
/// [`QuadratureError::UnsupportedDegree`] only where the point count would overflow.
pub fn tetrahedron_of_degree(degree: u32) -> Result<SimplexRule<4>, QuadratureError> {
    match degree {
        0 | 1 => Ok(SimplexRule {
            degree: 1,
            points: vec![([0.25; 4], 1.0)],
        }),
        2 => {
            let a = (5.0 - 5f64.sqrt()) / 20.0;
            let b = 1.0 - 3.0 * a;
            Ok(SimplexRule {
                degree: 2,
                points: vec![
                    ([b, a, a, a], 0.25),
                    ([a, b, a, a], 0.25),
                    ([a, a, b, a], 0.25),
                    ([a, a, a, b], 0.25),
                ],
            })
        }
        _ => {
            let n = degree
                .checked_add(4)
                .map(|d| d / 2)
                .filter(|&n| n <= 1024)
                .ok_or(QuadratureError::UnsupportedDegree {
                    shape: "tetrahedron",
                    degree,
                    highest: 2045,
                })?;
            collapsed_tetrahedron(n)
        }
    }
}

/// The compositions of `total` into `parts` nonnegative integers, lexicographic.
fn compositions(parts: usize, total: usize) -> Vec<Vec<usize>> {
    if parts == 1 {
        return vec![vec![total]];
    }
    (0..=total)
        .flat_map(|first| {
            compositions(parts - 1, total - first)
                .into_iter()
                .map(move |mut rest| {
                    rest.insert(0, first);
                    rest
                })
        })
        .collect()
}

/// The Grundmann-Moeller rule of `index` `s` on an `N`-vertex simplex of any dimension, exact for total degree
/// `2 s + 1`. Some weights are negative.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)] // tiny integers
pub fn grundmann_moeller<const N: usize>(index: usize) -> SimplexRule<N> {
    let n = N - 1;
    let degree = 2 * index + 1;
    let factorial = |k: usize| (1..=k).map(|x| x as f64).product::<f64>();
    let mut points = Vec::new();
    for i in 0..=index {
        let denominator = (degree + n - 2 * i) as f64;
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let weight = sign * denominator.powi(degree as i32) * factorial(n)
            / (4f64.powi(index as i32) * factorial(i) * factorial(degree + n - i));
        for beta in compositions(N, index - i) {
            let point = std::array::from_fn(|k| (2 * beta[k] + 1) as f64 / denominator);
            points.push((point, weight));
        }
    }
    SimplexRule {
        degree: degree as u32,
        points,
    }
}
