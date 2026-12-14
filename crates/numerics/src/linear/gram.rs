//! Local weighted Gram blocks over issued samples and an optional diagonal metric.

use std::{collections::BTreeMap, ops::Range};

pub type GramTriplets = Vec<(isize, isize, f64)>;

/// Reuse the same ordered quadrature support for several forms on one cell.
pub struct SupportedLayout {
    width: usize,
    groups: Vec<Vec<usize>>,
    bounds: Vec<usize>,
    ordered: Vec<usize>,
}

impl SupportedLayout {
    /// Group the quadrature points by their support tuple.
    ///
    /// # Errors
    /// A support column outside the basis.
    pub fn new(
        points: usize,
        width: usize,
        basis: usize,
        support: impl Fn(usize, usize) -> usize,
    ) -> Result<Self, &'static str> {
        let mut groups = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        for q in 0..points {
            let ids: Vec<_> = (0..width).map(|a| support(q, a)).collect();
            if ids.iter().any(|&id| id >= basis) {
                return Err("Gram support column lies outside the basis");
            }
            groups.entry(ids).or_default().push(q);
        }
        let mut bounds = vec![0];
        let mut ordered = Vec::with_capacity(points);
        let mut columns = Vec::with_capacity(groups.len());
        for (ids, group) in groups {
            ordered.extend_from_slice(&group);
            bounds.push(ordered.len());
            columns.push(ids);
        }
        Ok(Self {
            width,
            groups: columns,
            bounds,
            ordered,
        })
    }

    pub fn groups(&self) -> impl Iterator<Item = (&[usize], &[usize])> {
        self.groups.iter().enumerate().map(|(g, ids)| {
            (
                ids.as_slice(),
                &self.ordered[self.bounds[g]..self.bounds[g + 1]],
            )
        })
    }

    /// One Gram block per support group, emitted as global COO on `dofs`.
    ///
    /// # Errors
    /// Empty samples or a non-finite block.
    pub fn triplets(
        &self,
        axes: usize,
        dofs: &[isize],
        sample: impl Fn(usize, usize, usize) -> f64,
        weight: impl Fn(usize) -> f64,
        coefficient: impl Fn(usize) -> f64,
    ) -> Result<GramTriplets, &'static str> {
        if self.groups.is_empty() {
            return Ok(Vec::new());
        }
        let values = blocks(
            [self.groups.len(), self.width, axes],
            1,
            false,
            |g| self.bounds[g]..self.bounds[g + 1],
            |_, i, a, d| sample(self.ordered[i], a, d),
            |_, i| weight(self.ordered[i]),
            |_, d| coefficient(d),
        )?;
        let pairs = self.groups.iter().flat_map(|ids| {
            ids.iter()
                .flat_map(|&a| ids.iter().map(move |&b| (dofs[a], dofs[b])))
        });
        Ok(pairs
            .zip(values)
            .map(|((a, b), value)| (a, b, value))
            .collect())
    }
}

/// Physical gradient of one scalar field on an issued support-local rule.
pub struct GradientVolume {
    shape: [usize; 3],
    field: Vec<f64>,
    magnitude: Vec<f64>,
}

impl GradientVolume {
    /// Sample the field gradient and its magnitude at every point.
    ///
    /// # Errors
    /// Empty gradients, a support outside the basis or field, or a non-finite gradient.
    pub fn sample(
        shape: [usize; 3],
        dofs: &[isize],
        support: impl Fn(usize, usize) -> usize,
        gradient: impl Fn(usize, usize, usize) -> f64,
        coefficients: impl Fn(usize) -> Option<f64>,
    ) -> Result<Self, &'static str> {
        let [points, width, axes] = shape;
        if width == 0 || axes == 0 {
            return Err("gradient volume needs nonempty basis gradients");
        }
        let mut field = vec![
            0.0;
            points
                .checked_mul(axes)
                .ok_or("gradient volume shape overflow")?
        ];
        let mut magnitude = Vec::with_capacity(points);
        for (q, values) in field.chunks_exact_mut(axes).enumerate() {
            for a in 0..width {
                let dof = *dofs
                    .get(support(q, a))
                    .ok_or("gradient volume support outside the basis")?;
                let value = usize::try_from(dof)
                    .ok()
                    .and_then(&coefficients)
                    .ok_or("gradient volume support outside the field")?;
                for (d, component) in values.iter_mut().enumerate() {
                    *component += gradient(q, a, d) * value;
                }
            }
            let norm = values.iter().map(|g| g * g).sum::<f64>().sqrt();
            if !norm.is_finite() {
                return Err("gradient volume field is non-finite");
            }
            magnitude.push(norm);
        }
        Ok(Self {
            shape,
            field,
            magnitude,
        })
    }

    #[must_use]
    pub fn magnitude(&self) -> &[f64] {
        &self.magnitude
    }

    /// Assemble the frozen-coefficient form and observed quadratic energy,
    /// or its differential correction for the supplied derivative in |g|².
    ///
    /// # Errors
    /// A missing or non-finite coefficient, a non-finite energy, or a failed block.
    pub fn assemble(
        &self,
        dofs: &[isize],
        support: impl Fn(usize, usize) -> usize,
        gradient: impl Fn(usize, usize, usize) -> f64,
        weight: impl Fn(usize) -> f64,
        coefficient: &[f64],
        differential: bool,
    ) -> Result<(GramTriplets, f64), &'static str> {
        let [points, width, axes] = self.shape;
        if coefficient.len() != points || coefficient.iter().any(|value| !value.is_finite()) {
            return Err("gradient volume requires one finite coefficient per point");
        }
        if differential {
            if coefficient.iter().all(|&value| value == 0.0) {
                return Ok((Vec::new(), 0.0));
            }
            let mut projected = vec![
                0.0;
                points
                    .checked_mul(width)
                    .ok_or("gradient volume shape overflow")?
            ];
            for (q, row) in projected.chunks_exact_mut(width).enumerate() {
                for (a, value) in row.iter_mut().enumerate() {
                    *value = (0..axes)
                        .map(|d| gradient(q, a, d) * self.field[q * axes + d])
                        .sum();
                }
            }
            let triplets = supported_triplets(
                [points, width, 1],
                dofs,
                support,
                |q, a, _| projected[q * width + a],
                |q| (2.0 * coefficient[q]) * weight(q),
                |_| 1.0,
            )?;
            return Ok((triplets, 0.0));
        }
        let energy = 0.5
            * (0..points)
                .map(|q| coefficient[q] * self.magnitude[q].powi(2) * weight(q))
                .sum::<f64>();
        if !energy.is_finite() {
            return Err("gradient volume energy is non-finite");
        }
        let triplets = supported_triplets(
            self.shape,
            dofs,
            support,
            gradient,
            |q| coefficient[q] * weight(q),
            |_| 1.0,
        )?;
        Ok((triplets, energy))
    }
}

/// One support-local Gram block per distinct support tuple, emitted as global COO.
///
/// # Errors
/// A support column outside the basis, empty samples or a non-finite block.
pub fn supported_triplets(
    shape: [usize; 3],
    dofs: &[isize],
    support: impl Fn(usize, usize) -> usize,
    sample: impl Fn(usize, usize, usize) -> f64,
    weight: impl Fn(usize) -> f64,
    coefficient: impl Fn(usize) -> f64,
) -> Result<Vec<(isize, isize, f64)>, &'static str> {
    let [points, width, axes] = shape;
    SupportedLayout::new(points, width, dofs.len(), support)?.triplets(
        axes,
        dofs,
        sample,
        weight,
        coefficient,
    )
}

/// Assemble weighted sample products over each support's selected quadrature points.
///
/// Vector components are node-major. Lumping means the row sum of the assembled
/// scalar Gram, not an assumed partition of unity in the supplied stencil.
///
/// # Errors
/// Empty samples, a size overflow, or a non-finite block.
pub fn blocks(
    shape: [usize; 3],
    components: usize,
    lumped: bool,
    points: impl Fn(usize) -> Range<usize>,
    sample: impl Fn(usize, usize, usize, usize) -> f64,
    weight: impl Fn(usize, usize) -> f64,
    coefficient: impl Fn(usize, usize) -> f64,
) -> Result<Vec<f64>, &'static str> {
    let [cells, basis, axes] = shape;
    if basis == 0 || axes == 0 || components == 0 {
        return Err("Gram assembly needs nonempty samples and at least one component");
    }
    let width = basis.checked_mul(components).ok_or("Gram width overflow")?;
    let cell_size = width.checked_mul(width).ok_or("Gram block size overflow")?;
    let count = cells.checked_mul(cell_size).ok_or("Gram size overflow")?;
    let mut out = vec![0.0; count];
    let mut scalar = vec![0.0; basis * basis];
    for (e, block) in out.chunks_exact_mut(cell_size).enumerate() {
        scalar.fill(0.0);
        for q in points(e) {
            let w = weight(e, q);
            for a in 0..basis {
                for b in a..basis {
                    let entry: f64 = (0..axes)
                        .map(|d| (sample(e, q, a, d) * coefficient(e, d)) * sample(e, q, b, d))
                        .sum();
                    scalar[a * basis + b] += entry * w;
                }
            }
        }
        for a in 0..basis {
            for b in 0..a {
                scalar[a * basis + b] = scalar[b * basis + a];
            }
        }
        for (a, row) in scalar.chunks_exact(basis).enumerate() {
            if lumped {
                let sum = row.iter().sum();
                for c in 0..components {
                    let i = a * components + c;
                    block[i * width + i] = sum;
                }
            } else {
                for (b, &m) in row.iter().enumerate() {
                    for c in 0..components {
                        block[(a * components + c) * width + b * components + c] = m;
                    }
                }
            }
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("Gram block is non-finite");
    }
    Ok(out)
}
