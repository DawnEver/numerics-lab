//! Schur condensation over a small border, with field back-substitution reused for corrections.

/// The algebraic border left after applying the caller's chosen field solver to `J12`.
pub struct BorderedSchur {
    fields: usize,
    border: usize,
    response: Vec<f64>,
    lower_left: Vec<f64>,
    schur: Vec<f64>,
}

impl BorderedSchur {
    /// Form `S = J22 - J21 Y` with `Y = J11^-1 J12`, never assembling the field block.
    ///
    /// # Errors
    /// Block sizes that disagree, or a non-finite block or Schur complement.
    pub fn new(
        fields: usize,
        border: usize,
        response: Vec<f64>,
        lower_left: Vec<f64>,
        lower_right: Vec<f64>,
    ) -> Result<Self, &'static str> {
        if fields.checked_mul(border) != Some(response.len())
            || response.len() != lower_left.len()
            || border.checked_mul(border) != Some(lower_right.len())
        {
            return Err("bordered Schur block dimensions disagree");
        }
        if response
            .iter()
            .chain(&lower_left)
            .chain(&lower_right)
            .any(|x| !x.is_finite())
        {
            return Err("bordered Schur requires finite solved field and circuit block values");
        }
        let mut schur = lower_right;
        for i in 0..border {
            for j in 0..border {
                let dot = (0..fields)
                    .map(|r| lower_left[i * fields + r] * response[r * border + j])
                    .sum::<f64>();
                schur[i * border + j] -= dot;
            }
        }
        if schur.iter().any(|x| !x.is_finite()) {
            return Err("bordered tangent circuit Schur complement is non-finite");
        }
        Ok(Self {
            fields,
            border,
            response,
            lower_left,
            schur,
        })
    }

    /// Recover a full solution or defect correction from `w = J11^-1 b1` and `b2`.
    ///
    /// # Errors
    /// Mismatched or non-finite right-hand sides, or a singular Schur complement.
    pub fn recover(&self, field: &[f64], border_rhs: &[f64]) -> Result<Vec<f64>, &'static str> {
        if field.len() != self.fields || border_rhs.len() != self.border {
            return Err("bordered Schur right-hand side sizes disagree");
        }
        if field.iter().chain(border_rhs).any(|x| !x.is_finite()) {
            return Err("bordered Schur requires finite right-hand sides");
        }
        if self.border == 0 {
            return Ok(field.to_vec());
        }
        let reduced: Vec<_> = border_rhs
            .iter()
            .enumerate()
            .map(|(i, b)| {
                *b - dot(
                    &self.lower_left[i * self.fields..(i + 1) * self.fields],
                    field,
                )
            })
            .collect();
        if reduced.iter().any(|x| !x.is_finite()) {
            return Err("bordered Schur reduced a non-finite right-hand side");
        }
        let tail = crate::dense::lapack::solve(&self.schur, self.border, &reduced)
            .ok_or("bordered tangent circuit Schur complement is singular or non-finite")?;
        let mut full: Vec<_> = self
            .response
            .chunks_exact(self.border)
            .zip(field)
            .map(|(row, w)| w - dot(row, &tail))
            .collect();
        full.extend(tail);
        if full.iter().any(|x| !x.is_finite()) {
            return Err("bordered Schur recovered a non-finite solution");
        }
        Ok(full)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::BorderedSchur;

    #[test]
    fn a_nonsymmetric_border_recovers_a_manufactured_mixed_state() {
        // J11 = diag(2, 5), J12 = [[2, 4], [15, 20]], J21 = [[1, 5], [-4, 1]], J22 = [[3, 0], [1, 4]]; the solution
        // [3, -1, 2, -2] gives the field back-solve [1, -3] and the border load [4, -19].
        let schur = BorderedSchur::new(
            2,
            2,
            vec![1., 2., 3., 4.],
            vec![1., 5., -4., 1.],
            vec![3., 0., 1., 4.],
        )
        .unwrap();
        let result = schur.recover(&[1., -3.], &[4., -19.]).unwrap();
        for (x, want) in result.iter().zip([3., -1., 2., -2.]) {
            assert!((x - want).abs() < 1e-12);
        }
    }
}
