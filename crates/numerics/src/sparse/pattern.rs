//! Reusable canonical CSR structure for repeated COO value assembly.

use crate::sparse::Coo;

/// The canonical CSR structure of one COO coordinate list, with the slot each entry adds into.
pub struct CsrPattern {
    indices: Vec<u32>,
    indptr: Vec<u32>,
    destination: Vec<u32>,
}

impl CsrPattern {
    /// Derive the canonical pattern once with the solver engine's COO conversion.
    ///
    /// # Errors
    /// Misaligned or too many coordinates, or one outside `shape`.
    #[allow(clippy::cast_possible_truncation)] // the entry count is checked against u32 first
    pub fn new(shape: (usize, usize), rows: &[u32], cols: &[u32]) -> Result<Self, String> {
        if rows.len() != cols.len() || u32::try_from(rows.len()).is_err() {
            return Err(
                "fixed CSR pattern requires aligned COO rows and columns within u32 storage".into(),
            );
        }
        let canonical = Coo::from_triplets(
            shape.0,
            shape.1,
            rows.to_vec(),
            cols.to_vec(),
            vec![0.0; rows.len()],
        )
        .and_then(|coo| coo.to_csr())
        .map_err(|error| error.to_string())?;
        let indices = canonical.indices();
        let indptr = canonical.indptr();
        let destination: Result<Vec<_>, _> = rows
            .iter()
            .zip(cols)
            .map(|(&r, c)| {
                let r = r as usize;
                let start = indptr[r] as usize;
                indices[start..indptr[r + 1] as usize]
                    .binary_search(c)
                    .map(|offset| (start + offset) as u32)
                    .map_err(|_| "canonical CSR pattern lost an issued COO coordinate")
            })
            .collect();
        Ok(Self {
            indices: indices.to_vec(),
            indptr: indptr.to_vec(),
            destination: destination?,
        })
    }

    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    #[must_use]
    pub fn indptr(&self) -> &[u32] {
        &self.indptr
    }

    /// Linear scatter in encounter order; zeros do not change the cached structure.
    ///
    /// # Errors
    /// A value count other than the coordinate count.
    pub fn accumulate(&self, values: &[f64]) -> Result<Vec<f64>, &'static str> {
        if values.len() != self.destination.len() {
            return Err("fixed CSR values must match the original COO entry count");
        }
        let mut output = vec![0.0; self.indices.len()];
        for (&slot, &value) in self.destination.iter().zip(values) {
            output[slot as usize] += value;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::CsrPattern;

    #[test]
    fn one_map_retains_order_and_zero_structure_for_all_value_sets() {
        let pattern = CsrPattern::new((2, 3), &[0, 1, 0, 0, 1], &[2, 0, 2, 2, 1]).unwrap();
        assert_eq!(pattern.indices(), &[2, 0, 1]);
        assert_eq!(pattern.indptr(), &[0, 1, 3]);
        assert_eq!(
            pattern.accumulate(&[1e16, 7., 1., -1e16, 0.]).unwrap(),
            [0., 7., 0.]
        );
        assert_eq!(
            pattern.accumulate(&[1e16, 7., -1e16, 1., 0.]).unwrap(),
            [1., 7., 0.]
        );
        assert!(pattern.accumulate(&[1.]).is_err());
    }

    #[test]
    fn empty_and_rectangular_patterns_preserve_their_row_offsets() {
        let pattern = CsrPattern::new((3, 2), &[], &[]).unwrap();
        assert_eq!(pattern.indptr(), &[0, 0, 0, 0]);
        assert!(pattern.accumulate(&[]).unwrap().is_empty());
        assert!(CsrPattern::new((3, 2), &[2], &[2]).is_err());
    }
}
