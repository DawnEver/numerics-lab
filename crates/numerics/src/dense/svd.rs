//! A thin dense SVD by one-sided (Hestenes) Jacobi, std only: singular values, the rank at a relative tolerance, a
//! null-space basis, and the damped least-squares step over the spectrum (the minimum-norm Gauss-Newton step at zero
//! damping). Moved from the motronics sketch solver (D79 line of the geometry moves).
//!
//! The matrix is given by its COLUMNS (`columns[j]` is column `j`, every column the same length), the convention of
//! [`crate::nonlinear::levenberg_marquardt`]. Each sweep rotates every column pair `(p, q)` by the Jacobi rotation of
//! their 2 x 2 Gram matrix ([`super::symmetric_eigen::jacobi_rotation`], the same rotation the eigen solver uses), so
//! `A V = B` with `B`'s columns mutually orthogonal: `sigma_i = |b_i|`, `b_i = sigma_i u_i`.

use super::symmetric_eigen::jacobi_rotation;

/// The stopping choices of [`Svd::one_sided_jacobi`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvdOptions {
    /// The sweep ceiling; the factors are returned as they stand when it is reached.
    pub max_sweeps: usize,
    /// A pair counts as orthogonal when `|b_p . b_q| <= orthogonality * |b_p| |b_q|`.
    pub orthogonality: f64,
}

impl Default for SvdOptions {
    /// The sketch solver's values: 80 sweeps, `1e-15`.
    fn default() -> Self {
        Self {
            max_sweeps: 80,
            orthogonality: 1e-15,
        }
    }
}

/// A thin SVD `A V = B`, sorted by `sigma` descending (ties by column index).
#[derive(Debug, Clone, PartialEq)]
pub struct Svd {
    /// The singular values, one per column of `A`, descending.
    pub sigma: Vec<f64>,
    /// `right[i]`: the i-th right singular vector `v_i` (length = columns of `A`).
    pub right: Vec<Vec<f64>>,
    /// `image[i] = A v_i = sigma_i u_i` (length = rows of `A`).
    pub image: Vec<Vec<f64>>,
    /// The sweeps spent; `max_sweeps` when the ceiling stopped the rotations.
    pub sweeps: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rotate_pair(columns: &mut [Vec<f64>], p: usize, q: usize, cosine: f64, sine: f64) {
    let (head, tail) = columns.split_at_mut(q);
    for (at_p, at_q) in head[p].iter_mut().zip(tail[0].iter_mut()) {
        let (x, y) = (*at_p, *at_q);
        *at_p = cosine * x - sine * y;
        *at_q = sine * x + cosine * y;
    }
}

impl Svd {
    /// The one-sided Jacobi SVD of the matrix whose columns are `columns`.
    ///
    /// # Panics
    /// When the columns differ in length.
    #[must_use]
    pub fn one_sided_jacobi(columns: &[Vec<f64>], options: &SvdOptions) -> Self {
        let n = columns.len();
        let m = columns.first().map_or(0, Vec::len);
        assert!(
            columns.iter().all(|c| c.len() == m),
            "every column must have the same length"
        );
        let mut image = columns.to_vec();
        let mut right: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..n).map(|i| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        let mut sweeps = 0;
        while sweeps < options.max_sweeps {
            sweeps += 1;
            let mut rotated = false;
            for p in 0..n {
                for q in p + 1..n {
                    let alpha = dot(&image[p], &image[p]);
                    let beta = dot(&image[q], &image[q]);
                    let gamma = dot(&image[p], &image[q]);
                    if gamma == 0.0 || gamma.abs() <= options.orthogonality * (alpha * beta).sqrt()
                    {
                        continue;
                    }
                    rotated = true;
                    let (cosine, sine) = jacobi_rotation(alpha, beta, gamma);
                    rotate_pair(&mut image, p, q, cosine, sine);
                    rotate_pair(&mut right, p, q, cosine, sine);
                }
            }
            if !rotated {
                break;
            }
        }
        let sigma: Vec<f64> = image.iter().map(|c| dot(c, c).sqrt()).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| sigma[j].total_cmp(&sigma[i]).then(i.cmp(&j)));
        Self {
            sigma: order.iter().map(|&i| sigma[i]).collect(),
            right: order.iter().map(|&i| right[i].clone()).collect(),
            image: order.iter().map(|&i| image[i].clone()).collect(),
            sweeps,
        }
    }

    /// The largest singular value (0 for an empty matrix).
    #[must_use]
    pub fn largest(&self) -> f64 {
        self.sigma.first().copied().unwrap_or(0.0)
    }

    /// The absolute cut `relative_tolerance * sigma_max`: a singular value at most this counts as zero.
    #[must_use]
    pub fn cut(&self, relative_tolerance: f64) -> f64 {
        relative_tolerance * self.largest()
    }

    /// The numerical rank: the singular values above [`Self::cut`] (and above zero).
    #[must_use]
    pub fn rank(&self, relative_tolerance: f64) -> usize {
        let cut = self.cut(relative_tolerance);
        self.sigma.iter().filter(|&&s| s > cut && s > 0.0).count()
    }

    /// An orthonormal null-space basis: the right singular vectors past [`Self::rank`].
    #[must_use]
    pub fn null_space(&self, relative_tolerance: f64) -> Vec<Vec<f64>> {
        self.right[self.rank(relative_tolerance)..].to_vec()
    }

    /// `-sum_i v_i (b_i . r) / (sigma_i^2 + damping)` over the singular values above `cut`: the minimum-norm
    /// Gauss-Newton step of `min |r + A h|` at `damping = 0`, Levenberg's damped step above it.
    #[must_use]
    pub fn damped_step(&self, residuals: &[f64], damping: f64, cut: f64) -> Vec<f64> {
        let mut step = vec![0.0; self.right.len()];
        for ((s, v), b) in self.sigma.iter().zip(&self.right).zip(&self.image) {
            if *s <= cut || *s == 0.0 {
                continue;
            }
            let coefficient = -dot(b, residuals) / (s * s + damping);
            for (h, vi) in step.iter_mut().zip(v) {
                *h += coefficient * vi;
            }
        }
        step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(rows: &[&[f64]]) -> Vec<Vec<f64>> {
        (0..rows[0].len())
            .map(|j| rows.iter().map(|r| r[j]).collect())
            .collect()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * (1.0 + b.abs())
    }

    #[test]
    fn diagonal_matrix_sorts_its_entries() {
        let svd = Svd::one_sided_jacobi(
            &columns(&[&[2.0, 0.0, 0.0], &[0.0, -5.0, 0.0], &[0.0, 0.0, 3.0]]),
            &SvdOptions::default(),
        );
        assert_eq!(svd.sigma, vec![5.0, 3.0, 2.0]);
        assert_eq!(svd.rank(1e-12), 3);
        assert_eq!(svd.null_space(1e-12), Vec::<Vec<f64>>::new());
    }

    #[test]
    fn two_by_two_matches_the_closed_form() {
        // [[3, 0], [4, 5]]: sigma = sqrt(45), sqrt(5).
        let svd = Svd::one_sided_jacobi(
            &columns(&[&[3.0, 0.0], &[4.0, 5.0]]),
            &SvdOptions::default(),
        );
        assert!(close(svd.sigma[0], 45.0_f64.sqrt()) && close(svd.sigma[1], 5.0_f64.sqrt()));
        // A v_i = b_i, and V orthonormal.
        let a = columns(&[&[3.0, 0.0], &[4.0, 5.0]]);
        for (v, b) in svd.right.iter().zip(&svd.image) {
            for (row, bi) in b.iter().enumerate() {
                assert!(close(a[0][row] * v[0] + a[1][row] * v[1], *bi));
            }
        }
        assert!(dot(&svd.right[0], &svd.right[1]).abs() < 1e-14);
    }

    #[test]
    fn rank_deficient_matrix_names_its_null_space() {
        // Rank 2: the third column is the sum of the first two, so (1, 1, -1)/sqrt(3) spans the null space.
        let a = columns(&[
            &[1.0, 2.0, 3.0],
            &[4.0, 5.0, 9.0],
            &[7.0, 8.0, 15.0],
            &[1.0, 0.0, 1.0],
        ]);
        let svd = Svd::one_sided_jacobi(&a, &SvdOptions::default());
        assert_eq!(svd.rank(1e-10), 2);
        let null = svd.null_space(1e-10);
        assert_eq!(null.len(), 1);
        let scale = null[0][0];
        let expected = 1.0 / 3.0_f64.sqrt();
        assert!(close(scale.abs(), expected));
        assert!(close(null[0][1], scale) && close(null[0][2], -scale));
    }

    #[test]
    fn wide_matrix_has_the_complementary_null_space() {
        // 1 x 3: rank 1, a two-dimensional null space orthogonal to (1, 2, 2).
        let svd = Svd::one_sided_jacobi(&columns(&[&[1.0, 2.0, 2.0]]), &SvdOptions::default());
        assert!(close(svd.sigma[0], 3.0));
        let null = svd.null_space(1e-12);
        assert_eq!(null.len(), 2);
        for v in &null {
            assert!(dot(v, &[1.0, 2.0, 2.0]).abs() < 1e-12);
            assert!(close(dot(v, v), 1.0));
        }
        assert!(dot(&null[0], &null[1]).abs() < 1e-12);
    }

    #[test]
    fn undamped_step_is_the_minimum_norm_least_squares_solution() {
        // min |A h + r| with A = [[1, 1], [1, 1]] (rank 1), r = (-2, -4): h = (1.5, 1.5).
        let svd = Svd::one_sided_jacobi(
            &columns(&[&[1.0, 1.0], &[1.0, 1.0]]),
            &SvdOptions::default(),
        );
        let step = svd.damped_step(&[-2.0, -4.0], 0.0, svd.cut(1e-12));
        assert!(close(step[0], 1.5) && close(step[1], 1.5));
    }
}
