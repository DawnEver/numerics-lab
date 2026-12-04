//! Block shift-invert Rayleigh–Ritz for a sparse symmetric definite pencil.

use super::symmetric::symmetric_eigen;
use crate::linear::bordered_schur::BorderedSchur;
use crate::linear::direct::DirectFactorization;
use crate::sparse::{Coo, Csr};
use faer::sparse::{linalg::LltError, SparseColMat, Triplet};
use faer::Mat;

/// Maximum order for a deliberate near-full dense solve. The dense matrices
/// are at most 2 MiB each; larger requests retain their sparse owner.
const MAX_DENSE_ORDER: usize = 512;

/// Bound the low-rank dense work, independent of the spatial order.
pub const MAX_DEFLATION_RANK: usize = 32;

pub struct Modes {
    pub values: Vec<f64>,
    /// One contiguous vector per mode.
    pub vectors: Vec<Vec<f64>>,
}

pub struct ConstrainedModes {
    pub modes: Modes,
    /// Original constraint multipliers in input row order, one column per mode.
    pub multipliers: Vec<Vec<f64>>,
}

/// Canonical symmetric part, admitted only when the largest skew entry is
/// within assembly roundoff relative to the largest matrix entry.
pub fn roundoff_symmetric(matrix: &Csr) -> Result<Option<Csr>, String> {
    const RELATIVE_SKEW: f64 = 1e-12;
    let (n, columns) = matrix.shape();
    if n != columns || matrix.values().iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let scale = matrix
        .values()
        .iter()
        .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    if scale == 0.0 {
        return Ok(None);
    }
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    let row = |i: usize| matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize;
    for i in 0..n {
        for at in row(i) {
            let j = matrix.indices()[at] as usize;
            let a = matrix.values()[at];
            let other = row(j);
            let opposite = matrix.indices()[other.clone()]
                .binary_search(&(i as u32))
                .ok()
                .map(|offset| matrix.values()[other.start + offset]);
            if i > j && opposite.is_some() {
                continue;
            }
            let b = opposite.unwrap_or(0.0);
            if (a - b).abs() > RELATIVE_SKEW * scale {
                return Ok(None);
            }
            let average = if a == b { a } else { 0.5 * a + 0.5 * b };
            rows.push(i as u32);
            cols.push(j as u32);
            values.push(average);
            if i != j {
                rows.push(j as u32);
                cols.push(i as u32);
                values.push(average);
            }
        }
    }
    Coo::from_triplets(n, n, rows, cols, values)
        .and_then(|coo| coo.to_csr())
        .map(Some)
        .map_err(|e| e.to_string())
}

fn saddle_operator(k: &Csr, constraint: &Csr) -> Result<Csr, String> {
    let n = k.shape().0;
    let border = constraint.shape().0;
    let rows = n
        .checked_add(border)
        .filter(|&v| u32::try_from(v).is_ok())
        .ok_or("constrained pencil order exceeds sparse index storage")?;
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    for (matrix, off) in [(k, 0), (constraint, n)] {
        for i in 0..matrix.shape().0 {
            for j in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                let r = (i + off) as u32;
                let c = matrix.indices()[j];
                let value = matrix.values()[j];
                row.push(r);
                col.push(c);
                val.push(value);
                if off > 0 {
                    row.push(c);
                    col.push(r);
                    val.push(value);
                }
            }
        }
    }
    Coo::from_triplets(rows, rows, row, col, val)
        .and_then(|c| c.to_csr())
        .map_err(|e| e.to_string())
}

/// M-definite partial eigenspectrum of K x + Cᵀ y = λ M x, C x = 0.
/// The saddle is factored once; publication uses residuals of the unshifted equations.
pub fn constrained_nearest(
    k: &Csr,
    m: &Csr,
    c: &Csr,
    count: usize,
    shift: f64,
) -> Result<Option<ConstrainedModes>, String> {
    let n = k.shape().0;
    let border = c.shape().0;
    if k.shape() != (n, n)
        || m.shape() != (n, n)
        || c.shape().1 != n
        || count == 0
        || count >= n.saturating_sub(border)
        || !shift.is_finite()
        || k.values()
            .iter()
            .chain(m.values())
            .chain(c.values())
            .any(|v| !v.is_finite())
    {
        return Err("invalid constrained sparse pencil or extraction count".into());
    }
    if !k.is_symmetric(0.0)
        || !m.is_symmetric(0.0)
        || (n > 32 && (count + 2).saturating_mul(5) >= n - border)
        || !positive_definite(m)?
    {
        return Ok(None);
    }
    let saddle = saddle_operator(&shifted(k, m, shift)?, c)?;
    let mut factor = DirectFactorization::new(&saddle)
        .map_err(|e| format!("constrained modal pattern: {e:?}"))?;
    factor
        .refactor(&saddle)
        .map_err(|e| format!("constrained modal shift {shift}: {e:?}"))?;
    let unit = n + border;
    let solve = |rhs: &[f64], cols: usize| {
        let mut work = vec![0.0; unit * cols];
        for (source, target) in rhs.chunks_exact(n).zip(work.chunks_exact_mut(unit)) {
            target[..n].copy_from_slice(source);
        }
        factor
            .solve_in_place(&mut work, cols)
            .map_err(|e| format!("constrained modal action: {e:?}"))?;
        Ok::<_, String>(work)
    };
    let k_scale = row_scale(k);
    let c_scale = row_scale(c);
    let candidates = extract(
        k,
        m,
        count,
        shift,
        StartSpace::Constrained { rank: border },
        |rhs, cols| {
            let work = solve(rhs, cols)?;
            for (source, target) in work.chunks_exact(unit).zip(rhs.chunks_exact_mut(n)) {
                target.copy_from_slice(&source[..n]);
            }
            Ok(())
        },
        |modes, worst| {
            if modes.len() != count || !mass_orthogonal(modes) {
                *worst = f64::INFINITY;
                return Ok(None);
            }
            let rhs: Vec<_> = modes.iter().flat_map(|q| q.mx.iter().copied()).collect();
            let work = solve(&rhs, count)?;
            let mut ordered = Vec::with_capacity(count);
            *worst = 0.0;
            for (mode, solved) in modes.iter().zip(work.chunks_exact(unit)) {
                let kx = k.matvec(&mode.x).map_err(|e| e.to_string())?;
                let cx = c.matvec(&mode.x).map_err(|e| e.to_string())?;
                let x_norm = norm(&mode.x);
                let value = dot(&mode.x, &kx) / dot(&mode.x, &mode.mx);
                let multiplier: Vec<_> = solved[n..].iter().map(|y| y * (value - shift)).collect();
                let mut reaction = vec![0.0; n];
                for (i, &y) in multiplier.iter().enumerate() {
                    for j in c.indptr()[i] as usize..c.indptr()[i + 1] as usize {
                        reaction[c.indices()[j] as usize] += y * c.values()[j];
                    }
                }
                let mut residual = kx.clone();
                axpy(&mut residual, 1.0, &reaction);
                axpy(&mut residual, -value, &mode.mx);
                let force_bound = 2e-12
                    * (norm(&kx) + norm(&reaction) + value.abs() * norm(&mode.mx))
                    + 64.0 * f64::EPSILON * k_scale * x_norm;
                let constraint_bound = 2e-12 * c_scale * x_norm;
                *worst = (*worst)
                    .max(norm(&residual) / force_bound)
                    .max(norm(&cx) / constraint_bound);
                if !value.is_finite()
                    || !force_bound.is_finite()
                    || !constraint_bound.is_finite()
                    || multiplier.iter().any(|y| !y.is_finite())
                    || residual
                        .iter()
                        .any(|r| !r.is_finite() || r.abs() > force_bound)
                    || cx
                        .iter()
                        .any(|c| !c.is_finite() || c.abs() > constraint_bound)
                {
                    return Ok(None);
                }
                ordered.push((value, mode.x.clone(), multiplier));
            }
            ordered.sort_by(|(a, _, _), (b, _, _)| a.total_cmp(b));
            let mut values = Vec::with_capacity(count);
            let mut vectors = Vec::with_capacity(count);
            let mut multipliers = Vec::with_capacity(count);
            for (v, x, y) in ordered {
                values.push(v);
                vectors.push(x);
                multipliers.push(y);
            }
            Ok(Some(ConstrainedModes {
                modes: Modes { values, vectors },
                multipliers,
            }))
        },
    )?;
    Ok(Some(candidates))
}

struct Vector {
    x: Vec<f64>,
    mx: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(a: &mut [f64], scale: f64, b: &[f64]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += scale * y);
}

fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

impl Vector {
    fn new(x: Vec<f64>, mass: &Csr) -> Result<Self, String> {
        let mx = mass.matvec(&x).map_err(|e| e.to_string())?;
        Ok(Self { x, mx })
    }

    fn remove_locked(&mut self, locked: &[Self], mass: &Csr) -> Result<(), String> {
        if !locked.is_empty() {
            for q in locked {
                let overlap = dot(&q.mx, &self.x);
                axpy(&mut self.x, -overlap, &q.x);
            }
            self.mx = mass.matvec(&self.x).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn orthonormalize(&mut self, basis: &[Self], mass: &Csr) -> Result<bool, String> {
        let original = dot(&self.x, &self.mx);
        for _ in 0..2 {
            for q in basis {
                let overlap = dot(&q.x, &self.mx);
                axpy(&mut self.x, -overlap, &q.x);
                axpy(&mut self.mx, -overlap, &q.mx);
            }
            // Re-evaluate the physical product after cancellation: a
            // recursively updated Mx can depart from M*x under restart and
            // create ghost eigenvalues in an apparently orthogonal basis.
            self.mx = mass.matvec(&self.x).map_err(|e| e.to_string())?;
        }
        let squared = dot(&self.x, &self.mx);
        if !squared.is_finite() || squared <= (1e-10_f64).powi(2) * original {
            return Ok(false);
        }
        let scale = squared.sqrt().recip();
        self.x
            .iter_mut()
            .chain(&mut self.mx)
            .for_each(|v| *v *= scale);
        Ok(true)
    }
}

fn shifted(k: &Csr, m: &Csr, shift: f64) -> Result<Csr, String> {
    let n = k.shape().0;
    if shift == 0.0 {
        return Ok(k.clone());
    }
    let mut row = Vec::new();
    let mut col = Vec::new();
    let mut val = Vec::new();
    for (matrix, scale) in [(k, 1.0), (m, -shift)] {
        for i in 0..n {
            for j in matrix.indptr()[i] as usize..matrix.indptr()[i + 1] as usize {
                row.push(i as u32);
                col.push(matrix.indices()[j]);
                val.push(scale * matrix.values()[j]);
            }
        }
    }
    Coo::from_triplets(n, n, row, col, val)
        .and_then(|a| a.to_csr())
        .map_err(|e| e.to_string())
}

fn positive_definite(m: &Csr) -> Result<bool, String> {
    // The shifted solve may use a bordered factor; the mass admission
    // deliberately tests the whole matrix, including any Schur border.
    let n = m.shape().0;
    let lower: Vec<_> = (0..n)
        .flat_map(|r| {
            (m.indptr()[r] as usize..m.indptr()[r + 1] as usize).filter_map(move |i| {
                let c = m.indices()[i] as usize;
                (c <= r).then(|| Triplet::new(r, c, m.values()[i]))
            })
        })
        .collect();
    let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &lower)
        .map_err(|e| format!("positive-definite check pattern: {e:?}"))?;
    match matrix.sp_cholesky(faer::Side::Lower) {
        Ok(_) => Ok(true),
        Err(LltError::Numeric(_)) => Ok(false),
        Err(error) => Err(format!("positive-definite check Cholesky: {error}")),
    }
}

fn probe(seed: &mut u64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64) - 0.5
        })
        .collect()
}

fn combination(basis: &[Vector], coefficients: &[f64], j: usize) -> Vector {
    let width = basis.len();
    let mut x = vec![0.0; basis[0].x.len()];
    let mut mx = x.clone();
    for (i, q) in basis.iter().enumerate() {
        let c = coefficients[i * width + j];
        axpy(&mut x, c, &q.x);
        axpy(&mut mx, c, &q.mx);
    }
    Vector { x, mx }
}

fn row_scale(k: &Csr) -> f64 {
    k.indptr()
        .windows(2)
        .map(|r| {
            k.values()[r[0] as usize..r[1] as usize]
                .iter()
                .map(|v| v.abs())
                .sum()
        })
        .fold(0.0, f64::max)
}

fn physical_ritz(
    k: &Csr,
    m: &Csr,
    candidates: &[Vector],
    count: usize,
    shift: f64,
) -> Result<Vec<Vector>, String> {
    let mut normalized: Vec<Vector> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let mut mode = Vector::new(candidate.x.clone(), m)?;
        if mode.orthonormalize(&normalized, m)? {
            normalized.push(mode);
        }
    }
    let width = normalized.len();
    if width < count {
        return Ok(Vec::new());
    }
    let mut projected = vec![0.0; width * width];
    for (j, q) in normalized.iter().enumerate() {
        let kq = k.matvec(&q.x).map_err(|e| e.to_string())?;
        for i in j..width {
            projected[i * width + j] = dot(&normalized[i].x, &kq);
        }
    }
    let (values, directions) = symmetric_eigen(&projected, width)?;
    let mut rank: Vec<_> = (0..width).collect();
    rank.sort_by(|&i, &j| {
        (values[i] - shift)
            .abs()
            .total_cmp(&(values[j] - shift).abs())
    });
    rank.into_iter()
        .take(count)
        .map(|j| Vector::new(combination(&normalized, &directions, j).x, m))
        .collect()
}

fn certify(
    k: &Csr,
    row_scale: f64,
    candidates: &[Vector],
    count: usize,
    worst: &mut f64,
) -> Result<Option<Modes>, String> {
    if candidates.len() != count || !mass_orthogonal(candidates) {
        *worst = f64::INFINITY;
        return Ok(None);
    }
    *worst = 0.0;
    let mut pairs = Vec::with_capacity(count);
    for mode in candidates {
        let kx = k.matvec(&mode.x).map_err(|e| e.to_string())?;
        let value = dot(&mode.x, &kx) / dot(&mode.x, &mode.mx);
        let mut residual = kx.clone();
        axpy(&mut residual, -value, &mode.mx);
        // Original pencil, not transformed residual. The roundoff term allows
        // null modes without imposing an arbitrary absolute unit-dependent floor.
        let allowance = 2e-12 * (norm(&kx) + value.abs() * norm(&mode.mx))
            + 64.0 * f64::EPSILON * row_scale * norm(&mode.x);
        *worst = (*worst).max(norm(&residual) / allowance);
        if !value.is_finite()
            || !allowance.is_finite()
            || residual
                .iter()
                .any(|r| !r.is_finite() || r.abs() > allowance)
        {
            return Ok(None);
        }
        pairs.push((value, mode.x.clone()));
    }
    pairs.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    let (values, vectors) = pairs.into_iter().unzip();
    Ok(Some(Modes { values, vectors }))
}

fn mass_orthogonal(candidates: &[Vector]) -> bool {
    candidates.iter().enumerate().all(|(i, mode)| {
        candidates[..=i].iter().enumerate().all(|(j, other)| {
            (dot(&other.x, &mode.mx) - if i == j { 1.0 } else { 0.0 }).abs() <= 1e-12
        })
    })
}

/// Nearest modes by absolute distance to the finite shift. Returns `None`
/// for a non-definite mass or a near-full request above the dense size bound.
/// After admission, a singular shift or failure to certify the modes is an error.
pub fn nearest(k: &Csr, m: &Csr, count: usize, shift: f64) -> Result<Option<Modes>, String> {
    check_pencil(k, m, count, shift)?;
    let n = k.shape().0;
    let block = (count + 2).min(n);
    // Do not allocate the full-order basis of a sparse extractor. Near-full
    // requests within the bounded dense class use direct generalized reduction.
    if n > 32 && block.saturating_mul(5) >= n {
        return if n <= MAX_DENSE_ORDER {
            dense_nearest(k, m, count, shift, false)
        } else {
            Ok(None)
        };
    }
    if !positive_definite(m)? {
        return Ok(None);
    }
    let shift_matrix = shifted(k, m, shift)?;
    let mut inverse = DirectFactorization::new(&shift_matrix)
        .map_err(|e| format!("modal shift {shift}: {e:?}"))?;
    inverse
        .refactor(&shift_matrix)
        .map_err(|e| format!("modal shift {shift}: {e:?}"))?;
    let scale = row_scale(k);
    extract(
        k,
        m,
        count,
        shift,
        StartSpace::Full,
        |rhs, cols| {
            inverse
                .solve_in_place(rhs, cols)
                .map_err(|e| format!("modal shift {shift}: {e:?}"))
        },
        |q, worst| certify(k, scale, q, count, worst),
    )
    .map(Some)
}

/// Finite modes of a pencil with definite stiffness and semidefinite mass.
/// The mass nullspace represents infinite eigenvalues, not free decay modes.
pub fn nearest_finite(k: &Csr, m: &Csr, count: usize, shift: f64) -> Result<Option<Modes>, String> {
    check_pencil(k, m, count, shift)?;
    if m.values().iter().all(|&value| value == 0.0) {
        return Err("mass is zero; the pencil has no finite modes".into());
    }
    let n = k.shape().0;
    if n <= MAX_DENSE_ORDER {
        return dense_nearest(k, m, count, shift, true);
    }
    if (count + 2).saturating_mul(5) >= n || !positive_definite(k)? {
        return Ok(None);
    }
    let scale = row_scale(m);
    // A tolerance-sized diagonal is used only to check semidefiniteness,
    // never in the dynamic operator, the mass norm or the certificate.
    let ids: Vec<_> = (0..n as u32).collect();
    let eye = Coo::from_triplets(n, n, ids.clone(), ids, vec![1.0; n])
        .and_then(|matrix| matrix.to_csr())
        .map_err(|e| e.to_string())?;
    let check = shifted(m, &eye, -64.0 * f64::EPSILON * scale)?;
    if !positive_definite(&check)? {
        return Ok(None);
    }
    let shift_matrix = shifted(k, m, shift)?;
    let mut inverse = DirectFactorization::new(&shift_matrix)
        .map_err(|e| format!("finite modal shift {shift}: {e:?}"))?;
    inverse
        .refactor(&shift_matrix)
        .map_err(|e| format!("finite modal shift {shift}: {e:?}"))?;
    let scale = row_scale(k);
    extract(
        k,
        m,
        count,
        shift,
        StartSpace::FiniteMass,
        |rhs, cols| {
            inverse
                .solve_in_place(rhs, cols)
                .map_err(|e| format!("finite modal shift {shift}: {e:?}"))
        },
        |q, worst| certify(k, scale, q, count, worst),
    )
    .map(Some)
}

/// Dispatch a decay pencil by the definiteness of its physical mass.
pub fn nearest_decay(k: &Csr, m: &Csr, count: usize, shift: f64) -> Result<Option<Modes>, String> {
    match nearest(k, m, count, shift)? {
        Some(modes) => Ok(Some(modes)),
        None => nearest_finite(k, m, count, shift),
    }
}

/// Remove prescribed homogeneous coordinates, then lift finite modes back
/// onto the original coordinates with exact zeros at the prescribed rows.
pub fn pinned_decay(
    k: &Csr,
    m: &Csr,
    pins: &[usize],
    count: usize,
    shift: f64,
) -> Result<Option<Modes>, String> {
    let n = k.shape().0;
    if k.shape() != (n, n) || m.shape() != (n, n) || pins.iter().any(|&i| i >= n) {
        return Err("invalid decay pencil or prescribed coordinate".into());
    }
    // Assembly can differ by roundoff between the two triangles of a folded
    // matrix. Certify only physical rows; eliminated equations are not energy.
    fn symmetric(a: &Csr) -> Result<std::borrow::Cow<'_, Csr>, String> {
        if a.is_symmetric(0.0) {
            return Ok(std::borrow::Cow::Borrowed(a));
        }
        roundoff_symmetric(a)?
            .map(std::borrow::Cow::Owned)
            .ok_or_else(|| "physical decay pencil is not symmetric to assembly roundoff".into())
    }
    if pins.is_empty() {
        let (k, m) = (symmetric(k)?, symmetric(m)?);
        return nearest_decay(&k, &m, count, shift);
    }
    let mut fixed = vec![false; n];
    for &i in pins {
        fixed[i] = true;
    }
    let free: Vec<_> = (0..n).filter(|&i| !fixed[i]).collect();
    let (kr, mr) = (restrict(k, &free)?, restrict(m, &free)?);
    let (kr, mr) = (symmetric(&kr)?, symmetric(&mr)?);
    Ok(nearest_decay(&kr, &mr, count, shift)?.map(|modes| Modes {
        values: modes.values,
        vectors: modes
            .vectors
            .into_iter()
            .map(|mode| {
                let mut lifted = vec![0.0; n];
                for (&i, value) in free.iter().zip(mode) {
                    lifted[i] = value;
                }
                lifted
            })
            .collect(),
    }))
}

fn check_pencil(k: &Csr, m: &Csr, count: usize, shift: f64) -> Result<(), String> {
    let n = k.shape().0;
    if k.shape() != (n, n)
        || m.shape() != (n, n)
        || count == 0
        || count >= n
        || !shift.is_finite()
        || k.values().iter().chain(m.values()).any(|v| !v.is_finite())
        || !k.is_symmetric(0.0)
        || !m.is_symmetric(0.0)
    {
        return Err(
            "expected matching finite symmetric pencil, 0 < count < order, and finite shift".into(),
        );
    }
    Ok(())
}

fn dense_from_csr(matrix: &Csr) -> Mat<f64> {
    let (nr, nc) = matrix.shape();
    let mut dense = Mat::zeros(nr, nc);
    for r in 0..nr {
        for i in matrix.indptr()[r] as usize..matrix.indptr()[r + 1] as usize {
            dense[(r, matrix.indices()[i] as usize)] = matrix.values()[i];
        }
    }
    dense
}

fn dense_nearest(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    reciprocal: bool,
) -> Result<Option<Modes>, String> {
    let n = k.shape().0;
    let (operator, metric) = if reciprocal { (m, k) } else { (k, m) };
    let metric = dense_from_csr(metric);
    // Whiten by the definite half. In the reciprocal case this is K, so
    // the mass nullspace stays at zero and nonzero eigenvalues are 1/lambda.
    let factor = match metric.llt(faer::Side::Lower) {
        Ok(factor) => factor,
        Err(_) => return Ok(None),
    };
    let l = factor.L();
    let mut whitened = dense_from_csr(operator);
    l.solve_lower_triangular_in_place(&mut whitened);
    l.solve_lower_triangular_in_place(whitened.transpose_mut());
    let symmetric = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| 0.5 * whitened[(i, j)] + 0.5 * whitened[(j, i)])
        .collect::<Vec<_>>();
    let (values, vectors) = symmetric_eigen(&symmetric, n)?;
    let mut rank: Vec<_> = (0..n).collect();
    if reciprocal {
        let scale = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let cutoff = 8.0 * n as f64 * f64::EPSILON * scale;
        if values.iter().any(|&v| v < -cutoff) {
            return Ok(None);
        }
        rank.retain(|&i| values[i] > cutoff);
        if rank.len() < count {
            return Err(format!(
                "requested {count} finite modes; only {} resolved above the mass nullspace",
                rank.len()
            ));
        }
    }
    let value = |i: usize| {
        if reciprocal {
            values[i].recip()
        } else {
            values[i]
        }
    };
    rank.sort_by(|&i, &j| {
        (value(i) - shift)
            .abs()
            .total_cmp(&(value(j) - shift).abs())
    });
    let mut modes = Mat::from_fn(n, count, |i, j| vectors[i * n + rank[j]]);
    l.transpose().solve_upper_triangular_in_place(&mut modes);
    if reciprocal {
        for j in 0..count {
            let scale = values[rank[j]].sqrt().recip();
            for i in 0..n {
                modes[(i, j)] *= scale;
            }
        }
    }
    let modes = (0..count)
        .map(|j| Vector::new((0..n).map(|i| modes[(i, j)]).collect(), m))
        .collect::<Result<Vec<_>, _>>()?;
    let mut worst = f64::INFINITY;
    certify(k, row_scale(k), &modes, count, &mut worst)?
        .ok_or_else(|| {
            format!("dense modal certificate failed at shift {shift}; residual/bound = {worst}")
        })
        .map(Some)
}

/// Choose independent rows of the declared kernel, pivoting on residual row norm.
/// Removing those coordinates specifies a section, not physical constraints.
fn section(locked: &[Vector], n: usize) -> Result<Vec<usize>, String> {
    let mut rows: Vec<Vec<_>> = (0..n)
        .map(|i| locked.iter().map(|q| q.x[i]).collect())
        .collect();
    let mut pivots = Vec::with_capacity(locked.len());
    for _ in locked {
        let (pivot, square) = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (i, dot(r, r)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("nonempty pencil");
        if !square.is_finite() || square <= 0.0 {
            return Err("declared kernel has no independent coordinate section".into());
        }
        let mut axis = rows[pivot].clone();
        for x in &mut axis {
            *x /= square.sqrt();
        }
        pivots.push(pivot);
        for row in &mut rows {
            let overlap = dot(row, &axis);
            axpy(row, -overlap, &axis);
        }
        rows[pivot].fill(0.0);
    }
    Ok((0..n).filter(|i| !pivots.contains(i)).collect())
}

fn restrict(matrix: &Csr, free: &[usize]) -> Result<Csr, String> {
    let mut index = vec![None; matrix.shape().0];
    for (local, &global) in free.iter().enumerate() {
        index[global] = Some(local as u32);
    }
    let (mut row, mut col, mut value) = (Vec::new(), Vec::new(), Vec::new());
    for (local, &global) in free.iter().enumerate() {
        for j in matrix.indptr()[global] as usize..matrix.indptr()[global + 1] as usize {
            if let Some(c) = index[matrix.indices()[j] as usize] {
                row.push(local as u32);
                col.push(c);
                value.push(matrix.values()[j]);
            }
        }
    }
    Coo::from_triplets(free.len(), free.len(), row, col, value)
        .and_then(|a| a.to_csr())
        .map_err(|e| e.to_string())
}

/// Extract the low end of a positive elastic spectrum with a producer-declared
/// null space. A negative shift orders the null and elastic spectra the same
/// as the untransformed pencil; positive shifts use the general route instead.
pub fn nearest_with_kernel(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    kernel: Vec<Vec<f64>>,
) -> Result<Option<Modes>, String> {
    let n = k.shape().0;
    let rank = kernel.len();
    if !shift.is_finite()
        || shift >= 0.0
        || rank == 0
        || rank >= n
        || count == 0
        || count >= n
        || k.shape() != (n, n)
        || m.shape() != (n, n)
        || !k.is_symmetric(0.)
        || !m.is_symmetric(0.)
        || k.values().iter().chain(m.values()).any(|v| !v.is_finite())
        || kernel
            .iter()
            .any(|r| r.len() != n || r.iter().any(|x| !x.is_finite()))
    {
        return Err(
            "expected a symmetric pencil with a finite declared kernel and negative shift".into(),
        );
    }
    if rank > MAX_DEFLATION_RANK || !positive_definite(m)? {
        return Ok(None);
    }
    let mut locked = Vec::with_capacity(rank);
    let scale = row_scale(k);
    for candidate in kernel {
        let mut q = Vector::new(candidate, m)?;
        if !q.orthonormalize(&locked, m)? {
            return Err("declared kernel vectors are dependent in the mass metric".into());
        }
        let kq = k.matvec(&q.x).map_err(|e| e.to_string())?;
        let bound = 64.0 * f64::EPSILON * scale * norm(&q.x);
        if !bound.is_finite() || kq.iter().any(|v| !v.is_finite() || v.abs() > bound) {
            return Ok(None);
        }
        locked.push(q);
    }
    let elastic_count = count.saturating_sub(rank);
    let free = section(&locked, n)?;
    let f = free.len();
    if f > 32 && (elastic_count + 2).saturating_mul(5) >= f {
        return Ok(None);
    }
    let kf = restrict(k, &free)?;
    // This also refuses undeclared disconnected rigid components or mechanisms.
    if !positive_definite(&kf)? {
        return Ok(None);
    }
    let mut selected = physical_ritz(k, m, &locked, count.min(rank), shift)?;
    if elastic_count != 0 {
        let mf = restrict(m, &free)?;
        let shifted = shifted(&kf, &mf, shift)?;
        let mut inverse = DirectFactorization::new(&shifted)
            .map_err(|e| format!("deflated modal shift {shift}: {e:?}"))?;
        inverse
            .refactor(&shifted)
            .map_err(|e| format!("deflated modal shift {shift}: {e:?}"))?;
        // U selects the section. With P = I − R Rᵀ M, the projected
        // operator is Uᵀ Pᵀ (K − σM) P U = A + σ B Bᵀ, B = Uᵀ M R.
        let b: Vec<_> = locked
            .iter()
            .flat_map(|q| free.iter().map(|&i| q.mx[i]))
            .collect();
        let mut response = b.clone();
        inverse
            .solve_in_place(&mut response, rank)
            .map_err(|e| format!("deflated modal shift {shift}: {e:?}"))?;
        let response: Vec<_> = (0..f)
            .flat_map(|i| (0..rank).map(move |j| (i, j)))
            .map(|(i, j)| response[j * f + i])
            .collect();
        let mut lower_right = vec![0.0; rank * rank];
        for i in 0..rank {
            lower_right[i * rank + i] = -shift.recip();
        }
        let schur = BorderedSchur::new(f, rank, response, b, lower_right).map_err(str::to_owned)?;
        let zeros = vec![0.0; rank];
        let elastic = extract(
            k,
            m,
            elastic_count,
            shift,
            StartSpace::OrthogonalTo(&locked),
            |rhs, cols| {
                let mut reduced = Vec::with_capacity(f * cols);
                for load in rhs.chunks_exact(n) {
                    let mut projected = load.to_vec();
                    for q in &locked {
                        axpy(&mut projected, -dot(&q.x, load), &q.mx);
                    }
                    reduced.extend(free.iter().map(|&i| projected[i]));
                }
                inverse
                    .solve_in_place(&mut reduced, cols)
                    .map_err(|e| format!("deflated modal shift {shift}: {e:?}"))?;
                for (section, output) in reduced.chunks_exact(f).zip(rhs.chunks_exact_mut(n)) {
                    let recovered = schur.recover(section, &zeros).map_err(str::to_owned)?;
                    output.fill(0.0);
                    for (i, &global) in free.iter().enumerate() {
                        output[global] = recovered[i];
                    }
                    for q in &locked {
                        let a = dot(&q.mx, output);
                        axpy(output, -a, &q.x);
                    }
                }
                Ok(())
            },
            |q, worst| certify(k, scale, q, elastic_count, worst),
        )?;
        for q in elastic.vectors {
            selected.push(Vector::new(q, m)?);
        }
    }
    let mut worst = f64::INFINITY;
    certify(k, scale, &selected, count, &mut worst)?
        .ok_or_else(|| {
            format!(
                "deflated modes failed the original pencil certificate; residual/bound = {worst}"
            )
        })
        .map(Some)
}

enum StartSpace<'a> {
    Full,
    FiniteMass,
    OrthogonalTo(&'a [Vector]),
    Constrained { rank: usize },
}

fn extract<R>(
    k: &Csr,
    m: &Csr,
    count: usize,
    shift: f64,
    start_space: StartSpace<'_>,
    inverse: impl Fn(&mut [f64], usize) -> Result<(), String>,
    publish: impl Fn(&[Vector], &mut f64) -> Result<Option<R>, String>,
) -> Result<R, String> {
    let n = k.shape().0;
    let dimension = n - match start_space {
        StartSpace::Full | StartSpace::FiniteMass => 0,
        StartSpace::OrthogonalTo(locked) => locked.len(),
        StartSpace::Constrained { rank } => rank,
    };
    let block = (count + 2).min(dimension);
    let capacity = dimension.min(32usize.max(5 * block));
    let retain = capacity.min(2 * block);
    let mut seed = 0x4c41504c414345;
    let mut basis = Vec::with_capacity(capacity);
    let mut worst = f64::INFINITY;
    let mut start_vector = || {
        let mut q = Vector::new(probe(&mut seed, n), m)?;
        match start_space {
            StartSpace::Full => {}
            StartSpace::OrthogonalTo(locked) => q.remove_locked(locked, m)?,
            StartSpace::Constrained { .. } | StartSpace::FiniteMass => {
                inverse(&mut q.mx, 1)?;
                q = Vector::new(q.mx, m)?;
            }
        }
        Ok::<_, String>(q)
    };
    for _ in 0..block {
        let mut q = start_vector()?;
        if q.orthonormalize(&basis, m)? {
            basis.push(q);
        }
    }
    for _ in 0..32 {
        // TQ = (K - shift M)^-1 MQ. Use each action both for the Krylov
        // expansion and the projected operator; no n-by-n dense matrix.
        let mut applied: Vec<Vec<f64>> = Vec::with_capacity(capacity);
        while applied.len() < basis.len() {
            let start = applied.len();
            let stop = basis.len();
            let mut rhs: Vec<f64> = basis[start..stop]
                .iter()
                .flat_map(|q| q.mx.iter().copied())
                .collect();
            inverse(&mut rhs, stop - start)?;
            for v in rhs.chunks_exact(n) {
                if v.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite shift-invert action".into());
                }
                applied.push(v.to_vec());
                if basis.len() < capacity {
                    let mut q = Vector::new(v.to_vec(), m)?;
                    if q.orthonormalize(&basis, m)? {
                        basis.push(q);
                    }
                }
            }
        }
        let width = basis.len();
        if width < count {
            break;
        }
        let mut projected = vec![0.0; width * width];
        for i in 0..width {
            for j in 0..=i {
                projected[i * width + j] =
                    0.5 * (dot(&basis[i].mx, &applied[j]) + dot(&basis[j].mx, &applied[i]));
            }
        }
        let (values, coefficients) = symmetric_eigen(&projected, width)?;
        let mut ranking: Vec<_> = (0..width).collect();
        ranking.sort_by(|&i, &j| values[j].abs().total_cmp(&values[i].abs()));
        let candidates: Vec<_> = ranking
            .iter()
            .take(retain)
            .map(|&j| combination(&basis, &coefficients, j))
            .collect();
        let physical = physical_ritz(k, m, &candidates, count, shift)?;
        if let Some(modes) = publish(&physical, &mut worst)? {
            return Ok(modes);
        }
        // A converged transformed Ritz vector can still carry tiny
        // high-frequency components amplified by K in the physical residual.
        // One inverse action filters them without changing the target subspace.
        let mut polish: Vec<_> = candidates
            .iter()
            .flat_map(|q| q.mx.iter().copied())
            .collect();
        inverse(&mut polish, candidates.len())?;
        let polished = polish
            .chunks_exact(n)
            .map(|v| Vector::new(v.to_vec(), m))
            .collect::<Result<Vec<_>, _>>()?;
        let physical = physical_ritz(k, m, &polished, count, shift)?;
        if let Some(modes) = publish(&physical, &mut worst)? {
            return Ok(modes);
        }
        let mut restarted = Vec::with_capacity(capacity);
        for mut q in candidates {
            if q.orthonormalize(&restarted, m)? {
                restarted.push(q);
            }
        }
        // Reinject at least one independent direction when a Ritz block has
        // stagnated or excluded part of a multiple eigenspace.
        let mut q = start_vector()?;
        if restarted.len() < capacity && q.orthonormalize(&restarted, m)? {
            restarted.push(q);
        }
        basis = restarted;
    }
    Err(format!(
        "could not certify {count} sparse modes nearest shift {shift}; residual/bound = {worst}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagonal(values: Vec<f64>) -> Csr {
        let n = values.len();
        let indices: Vec<_> = (0..n as u32).collect();
        Coo::from_triplets(n, n, indices.clone(), indices, values)
            .unwrap()
            .to_csr()
            .unwrap()
    }

    #[test]
    fn interior_target_preserves_a_repeated_mode_and_an_unequal_mass() {
        let n = 300;
        let mass: Vec<_> = (0..n).map(|i| 1.0 + i as f64 / n as f64).collect();
        let mut eigen: Vec<_> = (0..n).map(|i| i as f64).collect();
        eigen[101] = 102.0;
        let k = diagonal(mass.iter().zip(eigen).map(|(m, x)| m * x).collect());
        let m = diagonal(mass);
        let modes = nearest(&k, &m, 3, 101.4).unwrap().unwrap();
        for (actual, expected) in modes.values.into_iter().zip([100.0, 102.0, 102.0]) {
            assert!((actual - expected).abs() < 1e-10);
        }
        for (i, x) in modes.vectors.iter().enumerate() {
            let mx = m.matvec(x).unwrap();
            for (j, y) in modes.vectors.iter().enumerate() {
                assert!((dot(y, &mx) - f64::from(i == j)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_large_finite_spectrum_stays_sparse_and_excludes_massless_directions() {
        let k = diagonal((1..=600).map(f64::from).collect());
        let m = diagonal(
            (1..=600)
                .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
                .collect(),
        );
        let modes = nearest_finite(&k, &m, 3, 17.2).unwrap().unwrap();
        for (actual, exact) in modes.values.into_iter().zip([16.0, 18.0, 20.0]) {
            assert!((actual - exact).abs() < 1e-10);
        }
        for vector in modes.vectors {
            assert!(vector.iter().step_by(2).all(|v| v.abs() < 1e-14));
        }
    }

    #[test]
    fn zero_mass_has_no_finite_decay_modes_at_any_order() {
        for (order, count) in [(3, 2), (513, 512)] {
            let k = diagonal(vec![1.0; order]);
            let m = diagonal(vec![0.0; order]);
            let error = nearest_decay(&k, &m, count, 0.0).err().unwrap();
            assert_eq!(error, "mass is zero; the pencil has no finite modes");
        }
    }

    #[test]
    fn finite_pencil_modes_recover_the_coupled_massless_coordinate() {
        let k = Coo::from_triplets(
            3,
            3,
            vec![0, 0, 1, 1, 2],
            vec![0, 1, 0, 1, 2],
            vec![4.0, 1.0, 1.0, 2.0, 9.0],
        )
        .unwrap()
        .to_csr()
        .unwrap();
        let m = diagonal(vec![1.0, 0.0, 3.0]);
        let modes = nearest_finite(&k, &m, 2, 0.0).unwrap().unwrap();
        assert!((modes.values[0] - 3.0).abs() < 1e-13);
        assert!((modes.values[1] - 3.5).abs() < 1e-13);
        let x = &modes.vectors[1];
        assert!((x[1] + 0.5 * x[0]).abs() < 1e-13);
        assert!((x[0].abs() - 1.0).abs() < 1e-13);
        let nearest = nearest_finite(&k, &m, 1, 3.45).unwrap().unwrap();
        assert!((nearest.values[0] - 3.5).abs() < 1e-13);
        assert!(nearest_finite(&k, &diagonal(vec![1.0, -1.0, 3.0]), 1, 0.0)
            .unwrap()
            .is_none());
    }

    #[test]
    fn decay_certifies_the_free_pencil_but_not_eliminated_stationary_rows() {
        let mass = diagonal(vec![1.0; 3]);
        let stiffness = |off_diagonal| {
            Coo::from_triplets(
                3,
                3,
                vec![0, 0, 1, 1, 1, 2],
                vec![0, 1, 0, 1, 2, 2],
                vec![2.0, -1.0, off_diagonal, 2.0, 8.0, 1.0],
            )
            .unwrap()
            .to_csr()
            .unwrap()
        };
        let modes = pinned_decay(&stiffness(-1.0 + f64::EPSILON), &mass, &[2], 1, 0.0)
            .unwrap()
            .unwrap();
        assert!((modes.values[0] - 1.0).abs() < 1e-13);
        assert_eq!(modes.vectors[0][2], 0.0);
        let error = pinned_decay(&stiffness(-0.9), &mass, &[2], 1, 0.0)
            .err()
            .unwrap();
        assert!(error.contains("not symmetric"));
    }

    #[test]
    fn semidefinite_mass_is_not_admitted_and_a_singular_shift_is_not_retried() {
        let k = diagonal(vec![1.0, 2.0, 3.0]);
        assert!(nearest(&k, &diagonal(vec![1.0, 0.0, 1.0]), 2, 0.0)
            .unwrap()
            .is_none());
        assert!(nearest(&k, &diagonal(vec![1.0; 3]), 2, 2.0).is_err());
    }

    #[test]
    fn a_nearly_full_spectrum_does_not_allocate_a_dense_sparse_workspace() {
        let k = diagonal((1..=513).map(f64::from).collect());
        let m = diagonal(vec![1.0; 513]);
        assert!(nearest(&k, &m, 512, 0.0).unwrap().is_none());
    }

    #[test]
    fn constrained_modes_recover_the_nonzero_original_multiplier() {
        let n = 48;
        let mut value: Vec<_> = (10..(10 + n as u32)).map(f64::from).collect();
        value[..2].copy_from_slice(&[2., 6.]);
        let k = diagonal(value);
        let mut masses = vec![1.; n];
        masses[1] = 2.;
        let m = diagonal(masses);
        let c = Coo::from_triplets(1, n, vec![0, 0], vec![0, 1], vec![1., -1.])
            .unwrap()
            .to_csr()
            .unwrap();
        let result = constrained_nearest(&k, &m, &c, 1, 0.25).unwrap().unwrap();
        let x = &result.modes.vectors[0];
        assert!((result.modes.values[0] - 8. / 3.).abs() < 1e-12);
        assert!((x[0].abs() - 1. / 3.0_f64.sqrt()).abs() < 1e-12);
        assert!((x[0] - x[1]).abs() < 1e-12);
        assert!((result.multipliers[0][0] / x[0] - 2. / 3.).abs() < 1e-12);
    }

    #[test]
    fn bounded_near_full_modes_keep_a_repeated_target_even_at_an_exact_shift() {
        let n = 40;
        let mut truth: Vec<_> = (1..=n as u32).map(f64::from).collect();
        truth[17] = 17.0;
        // An independent block congruence L diag(a,b) Lᵀ, with M=L Lᵀ.
        // Each L = [[1,0],[1/4,2]], so M is neither diagonal nor uniform.
        let pencil = |weights: &[f64]| {
            let mut row = Vec::new();
            let mut col = Vec::new();
            let mut val = Vec::new();
            for (block, ab) in weights.chunks_exact(2).enumerate() {
                let j = (2 * block) as u32;
                row.extend([j, j, j + 1, j + 1]);
                col.extend([j, j + 1, j, j + 1]);
                val.extend([ab[0], ab[0] / 4.0, ab[0] / 4.0, ab[0] / 16.0 + 4.0 * ab[1]]);
            }
            Coo::from_triplets(n, n, row, col, val)
                .unwrap()
                .to_csr()
                .unwrap()
        };
        let k = pencil(&truth);
        let m = pencil(&vec![1.; n]);
        let result = nearest(&k, &m, 39, 17.).unwrap().unwrap();
        for (a, b) in result.values.into_iter().zip(&truth[..39]) {
            assert!((a - b).abs() < 1e-12);
        }
        let mut singular = vec![1.; n];
        singular[0] = 0.;
        assert!(nearest(&k, &pencil(&singular), 39, 17.).unwrap().is_none());
    }

    #[test]
    fn deflation_preserves_the_free_chain_and_refuses_a_false_kernel() {
        let n = 80;
        let scale = 1e10;
        let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n as u32 {
            for j in i.saturating_sub(1)..=(i + 1).min(n as u32 - 1) {
                row.push(i);
                col.push(j);
                val.push(if i != j {
                    -scale
                } else if i == 0 || i == n as u32 - 1 {
                    scale
                } else {
                    2. * scale
                });
            }
        }
        let k = Coo::from_triplets(n, n, row, col, val)
            .unwrap()
            .to_csr()
            .unwrap();
        let m = diagonal(vec![1.; n]);
        let result = nearest_with_kernel(&k, &m, 4, -1., vec![vec![1.; n]])
            .unwrap()
            .unwrap();
        assert!(result.values[0].abs() < 1e-8);
        for (j, value) in result.values.iter().enumerate().take(4).skip(1) {
            let theta = std::f64::consts::PI * j as f64 / (2 * n) as f64;
            let want = 4.0 * scale * theta.sin().powi(2);
            assert!((value / want - 1.).abs() < 1e-11);
        }
        let mut false_kernel = vec![1.; n];
        false_kernel[0] += 0.01;
        assert!(nearest_with_kernel(&k, &m, 4, -1., vec![false_kernel])
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_scaled_dirichlet_chain_has_the_closed_form() {
        let n = 199;
        let mut row = Vec::new();
        let mut col = Vec::new();
        let mut val = Vec::new();
        for i in 0..n as u32 {
            for j in i.saturating_sub(1)..=(i + 1).min(n as u32 - 1) {
                row.push(i);
                col.push(j);
                val.push(if i == j { 2e10 } else { -1e10 });
            }
        }
        let k = Coo::from_triplets(n, n, row, col, val)
            .unwrap()
            .to_csr()
            .unwrap();
        let m = diagonal(vec![1.0; n]);
        let modes = nearest(&k, &m, 4, 0.0).unwrap().unwrap();
        for (j, actual) in modes.values.into_iter().enumerate() {
            let theta = std::f64::consts::PI * (j + 1) as f64 / (2 * (n + 1)) as f64;
            let expected = 4e10 * theta.sin().powi(2);
            assert!((actual / expected - 1.).abs() < 1e-10);
        }
    }
}
