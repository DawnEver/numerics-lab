//! Coarse full-period correction from accepted first-order tangents.

use std::collections::BTreeMap;

use crate::linear::solve_linear_system;
use crate::sparse::{Coo, Csr};

/// Weighted sparse entries, ordered canonically for checkpoint interchange.
pub type IntegratedTangent = BTreeMap<(u32, u32), f64>;

pub fn accumulate(sum: &mut IntegratedTangent, tangent: &Csr, dt: f64) {
    for (row, offsets) in tangent.indptr().windows(2).enumerate() {
        let row = u32::try_from(row).expect("a tangent row below 2^32");
        for k in offsets[0] as usize..offsets[1] as usize {
            *sum.entry((row, tangent.indices()[k])).or_default() += dt * tangent.values()[k];
        }
    }
}

/// Solve `(sum dt J_i) delta = M (end - start)` without modifying accepted states.
pub fn shift(
    tangent: &IntegratedTangent,
    mass: &Csr,
    end: &[f64],
    start: &[f64],
) -> Result<Vec<f64>, String> {
    let n = end.len();
    if start.len() != n || mass.shape() != (n, n) {
        return Err("cycle correction needs aligned boundary moments and mass".into());
    }
    let difference: Vec<_> = end
        .iter()
        .zip(start)
        .map(|(&end, &start)| end - start)
        .collect();
    let rhs = mass.matvec(&difference).map_err(|e| e.to_string())?;
    let coarse = Coo::from_triplets(
        n,
        n,
        tangent.keys().map(|&(row, _)| row).collect(),
        tangent.keys().map(|&(_, col)| col).collect(),
        tangent.values().copied().collect(),
    )
    .and_then(|coo| coo.to_csr())
    .map_err(|e| e.to_string())?;
    solve_linear_system(&coarse, &rhs, Some("direct"), None, None).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_shift_reads_both_accepted_tangents_and_the_signed_mismatch() {
        let matrix = |value| {
            Coo::from_triplets(1, 1, vec![0], vec![0], vec![value])
                .unwrap()
                .to_csr()
                .unwrap()
        };
        let mut integrated = IntegratedTangent::new();
        accumulate(&mut integrated, &matrix(2.0), 0.25);
        accumulate(&mut integrated, &matrix(6.0), 0.75);
        let correction = shift(&integrated, &matrix(3.0), &[1.0], &[3.0]).unwrap();
        assert!((correction[0] + 1.2).abs() < 1e-14);
    }

    #[test]
    fn a_diagonal_coarse_tangent_shifts_each_row_independently() {
        let diag = |a: f64, b: f64| {
            Coo::from_triplets(2, 2, vec![0, 1], vec![0, 1], vec![a, b])
                .unwrap()
                .to_csr()
                .unwrap()
        };
        let mut integrated = IntegratedTangent::new();
        accumulate(&mut integrated, &diag(2.0, 4.0), 0.5);
        let correction = shift(&integrated, &diag(1.0, 1.0), &[3.0, 2.0], &[1.0, 6.0]).unwrap();
        assert_eq!(correction, [2.0, -2.0]);
    }
}
