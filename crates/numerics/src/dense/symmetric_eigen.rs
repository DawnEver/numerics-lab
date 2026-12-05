//! Real symmetric dense eigenpairs.

/// The numerical method used for symmetric eigenpairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymmetricEigenMethod {
    /// Sweep every off-diagonal pair in index order.
    CyclicJacobi { max_sweeps: usize },
}

/// Return ascending eigenvalues and their orthonormal eigenvectors as columns of a
/// row-major matrix. Input is a nonempty, exactly symmetric row-major square matrix.
/// Signs and the basis of a repeated eigenvalue are not part of the contract.
/// Jacobi stops when each off-diagonal entry is within eight machine epsilons
/// of the input's largest absolute entry. This is a matrix-scale criterion,
/// not a relative-accuracy guarantee for individual small eigenvalues.
///
/// # Errors
/// Refuses invalid inputs, scaling outside binary64 range, and exhausted sweeps.
pub fn symmetric_eigen(
    matrix: &[f64],
    n: usize,
    method: SymmetricEigenMethod,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n == 0 || n.checked_mul(n) != Some(matrix.len()) {
        return Err(format!(
            "symmetric eigenpairs: expected nonempty square shape {n}x{n}, got {} entries",
            matrix.len()
        ));
    }
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err("symmetric eigenpairs: supply only finite entries".into());
    }
    let SymmetricEigenMethod::CyclicJacobi { max_sweeps } = method;
    if max_sweeps == 0 {
        return Err("symmetric eigenpairs: set at least one Jacobi sweep".into());
    }
    let mut diagonal = true;
    for p in 0..n {
        for q in p + 1..n {
            let entry = matrix[p * n + q];
            if entry != matrix[q * n + p] {
                return Err(format!(
                    "symmetric eigenpairs: entries ({p}, {q}) and ({q}, {p}) must be symmetric"
                ));
            }
            diagonal &= entry == 0.0;
        }
    }
    let mut vectors = vec![0.0; matrix.len()];
    for i in 0..n {
        vectors[i * n + i] = 1.0;
    }
    if diagonal {
        return ordered(matrix, &vectors, n, 1.0);
    }
    let scale = matrix.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let mut work: Vec<_> = matrix.iter().map(|x| x / scale).collect();
    if work.iter().zip(matrix).any(|(&v, &x)| v == 0.0 && x != 0.0) {
        return Err("symmetric eigenpairs: input dynamic range loses entries under scaling".into());
    }
    let tolerance = 8.0 * f64::EPSILON;
    for sweep in 0..=max_sweeps {
        if (0..n).all(|p| (p + 1..n).all(|q| work[p * n + q].abs() <= tolerance)) {
            return ordered(&work, &vectors, n, scale);
        }
        if sweep == max_sweeps {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if work[p * n + q].abs() > tolerance {
                    rotate(&mut work, &mut vectors, n, p, q);
                }
            }
        }
    }
    Err(format!(
        "symmetric eigenpairs: Jacobi did not converge in {max_sweeps} sweeps"
    ))
}

fn rotate(work: &mut [f64], vectors: &mut [f64], n: usize, p: usize, q: usize) {
    let (pp, qq, pq) = (p * n + p, q * n + q, p * n + q);
    let off = work[pq];
    let half_gap = 0.5 * (work[qq] - work[pp]);
    let t = if half_gap == 0.0 {
        1.0
    } else {
        half_gap.signum() * (off / (half_gap.abs() + half_gap.hypot(off)))
    };
    let c = 1.0 / t.hypot(1.0);
    let s = c * t;
    work[pp] -= t * off;
    work[qq] += t * off;
    work[pq] = 0.0;
    work[q * n + p] = 0.0;
    for k in 0..n {
        let (kp, kq) = (k * n + p, k * n + q);
        if k != p && k != q {
            let (x, y) = (work[kp], work[kq]);
            work[kp] = c * x - s * y;
            work[kq] = s * x + c * y;
            work[p * n + k] = work[kp];
            work[q * n + k] = work[kq];
        }
        let (x, y) = (vectors[kp], vectors[kq]);
        vectors[kp] = c * x - s * y;
        vectors[kq] = s * x + c * y;
    }
}

fn ordered(
    work: &[f64],
    vectors: &[f64],
    n: usize,
    scale: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| work[i * n + i].total_cmp(&work[j * n + j]));
    let values: Vec<_> = order.iter().map(|&i| scale * work[i * n + i]).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("symmetric eigenpairs: an eigenvalue is outside the finite range".into());
    }
    let columns = vectors
        .chunks_exact(n)
        .flat_map(|row| order.iter().map(move |&i| row[i]))
        .collect();
    Ok((values, columns))
}
