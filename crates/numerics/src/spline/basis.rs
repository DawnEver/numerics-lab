//! Local tensor-product polynomial spline jets. The first direction varies fastest.

/// Boehm insertion on an arbitrary-width homogeneous or polynomial control polygon.
pub fn insert_knot(
    knots: &[f64],
    degree: usize,
    poles: &[f64],
    width: usize,
    value: f64,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let n = axis_count(knots.len(), degree)?;
    if n == 0
        || width.checked_mul(n) != Some(poles.len())
        || !value.is_finite()
        || knots.iter().any(|x| !x.is_finite())
        || knots.windows(2).any(|w| w[0] > w[1])
    {
        return Err("knot insertion requires a finite ordered vector and one pole per basis row");
    }
    let span = knots.partition_point(|k| *k <= value).saturating_sub(1);
    if value < knots[degree] || value >= knots[n] || span < degree || span >= n {
        return Err("knot insertion requires a parameter inside an active span");
    }
    let mut new_knots = knots.to_vec();
    new_knots.insert(span + 1, value);
    let mut refined = Vec::with_capacity(
        poles
            .len()
            .checked_add(width)
            .ok_or("too many spline poles")?,
    );
    let row = |i: usize| &poles[i * width..(i + 1) * width];
    for i in 0..=n {
        if i <= span - degree {
            refined.extend_from_slice(row(i));
        } else if i > span {
            refined.extend_from_slice(row(i - 1));
        } else {
            let alpha = (value - knots[i]) / (knots[i + degree] - knots[i]);
            refined.extend(
                row(i)
                    .iter()
                    .zip(row(i - 1))
                    .map(|(&a, &b)| alpha * a + (1.0 - alpha) * b),
            );
        }
    }
    Ok((new_knots, refined))
}

pub fn field_knots(
    source: &[f64],
    source_degree: usize,
    degree: usize,
) -> Result<Vec<f64>, &'static str> {
    let (&lo, &hi) = source
        .first()
        .zip(source.last())
        .ok_or("field knots need a source interval")?;
    if lo >= hi || source.iter().any(|x| !x.is_finite()) || source.windows(2).any(|w| w[0] > w[1]) {
        return Err("field knots need a finite ordered source interval");
    }
    let end = degree.checked_add(1).ok_or("field degree is too large")?;
    let mut out = vec![lo; end];
    for run in source.chunk_by(|a, b| a == b) {
        if run[0] > lo && run[0] < hi {
            let count = if degree >= source_degree {
                run.len().saturating_add(degree - source_degree)
            } else {
                run.len().saturating_sub(source_degree - degree)
            };
            out.extend(std::iter::repeat_n(run[0], count.max(1).min(degree)));
        }
    }
    out.extend(std::iter::repeat_n(hi, end));
    Ok(out)
}

/// Planar homogeneous Bézier spans of a clamped rational curve, in knot order.
pub fn rational_bezier_spans(
    knots: &[f64],
    degree: usize,
    points: &[f64],
    width: usize,
    weights: &[f64],
) -> Result<(usize, Vec<f64>), &'static str> {
    let n = axis_count(knots.len(), degree)?;
    let (&start, &end) = knots
        .first()
        .zip(knots.last())
        .ok_or("Bézier spans need an active domain")?;
    if degree == 0
        || n <= degree
        || width < 2
        || width.checked_mul(n) != Some(points.len())
        || n != weights.len()
        || start >= end
        || knots.iter().any(|k| !k.is_finite())
        || knots.windows(2).any(|w| w[0] > w[1])
        || knots[degree] != start
        || knots[n] != end
    {
        return Err("Bézier spans need a clamped knot vector and aligned rational poles");
    }
    let mut coefficients: Vec<_> = points
        .chunks_exact(width)
        .zip(weights)
        .flat_map(|(p, &w)| [p[0] * w, p[1] * w, w])
        .collect();
    let mut refined_knots = knots.to_vec();
    for run in knots.chunk_by(|a, b| a == b) {
        if run[0] > start && run[0] < end {
            for _ in run.len()..degree {
                (refined_knots, coefficients) =
                    insert_knot(&refined_knots, degree, &coefficients, 3, run[0])?;
            }
        }
    }
    let count = (coefficients.len() / 3 - 1) / degree;
    let mut pieces = Vec::with_capacity(count * (degree + 1) * 3);
    for span in 0..count {
        let first = 3 * span * degree;
        pieces.extend_from_slice(&coefficients[first..first + 3 * (degree + 1)]);
    }
    Ok((count, pieces))
}

fn casteljau_level(level: &mut [f64], rows: usize, width: usize, t: f64) {
    for i in 0..rows * width {
        level[i] = (1.0 - t) * level[i] + t * level[i + width];
    }
}

fn homogeneous_bezier_at(poles: &[f64], level: &mut [f64], t: f64) -> [f64; 3] {
    level.copy_from_slice(poles);
    for rows in (1..poles.len() / 3).rev() {
        casteljau_level(level, rows, 3, t);
    }
    [level[0], level[1], level[2]]
}

/// De Casteljau subdivision at ordered local parameters, retaining homogeneous rows.
pub fn subdivide_bezier(
    poles: &[f64],
    count: usize,
    width: usize,
    parameters: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if count == 0
        || width == 0
        || count.checked_mul(width) != Some(poles.len())
        || parameters
            .iter()
            .any(|&t| !t.is_finite() || t <= 0.0 || t >= 1.0)
        || parameters.windows(2).any(|w| w[0] > w[1])
    {
        return Err("Bézier subdivision needs aligned poles and ordered interior parameters");
    }
    let mut out = Vec::with_capacity(
        (parameters.len() + 1)
            .checked_mul(poles.len())
            .ok_or("too many Bézier pieces")?,
    );
    let mut rest = poles.to_vec();
    let mut level = rest.clone();
    let mut previous = 0.0;
    for &parameter in parameters {
        let t = (parameter - previous) / (1.0 - previous);
        level.copy_from_slice(&rest);
        out.extend_from_slice(&level[..width]);
        for k in (1..count).rev() {
            casteljau_level(&mut level, k, width, t);
            out.extend_from_slice(&level[..width]);
            rest[(k - 1) * width..k * width].copy_from_slice(&level[(k - 1) * width..k * width]);
        }
        previous = parameter;
    }
    out.extend(rest);
    Ok(out)
}

/// Read selected planar rational pieces at their own local parameters.
/// Use the same triangle for each homogeneous hodograph, whose control
/// differences are formed before blending to retain small tangents far from the origin.
pub fn rational_bezier_points(
    poles: &[f64],
    pieces: usize,
    count: usize,
    ids: Option<&[usize]>,
    parameters: &[f64],
    derivative: bool,
) -> Result<(Vec<[f64; 2]>, Option<Vec<[f64; 2]>>), &'static str> {
    let stride = count.checked_mul(3).ok_or("too many Bézier poles")?;
    if count == 0
        || pieces.checked_mul(stride) != Some(poles.len())
        || ids.map_or(pieces != 1, |ids| {
            ids.len() != parameters.len() || ids.iter().any(|&i| i >= pieces)
        })
    {
        return Err("Bézier readback needs aligned homogeneous XYW pieces, IDs and parameters");
    }
    let mut points = Vec::with_capacity(parameters.len());
    let mut tangents = derivative.then(|| Vec::with_capacity(parameters.len()));
    let mut level = vec![0.0; stride];
    let degree = count - 1;
    let mut slope_level = if derivative {
        vec![0.0; degree * 3]
    } else {
        Vec::new()
    };
    for (sample, &t) in parameters.iter().enumerate() {
        let piece = ids.map_or(0, |ids| ids[sample]);
        let pole = &poles[piece * stride..(piece + 1) * stride];
        let point = homogeneous_bezier_at(pole, &mut level, t);
        let w = point[2];
        points.push([point[0] / w, point[1] / w]);
        if let Some(tangents) = &mut tangents {
            let d = if degree > 0 {
                for (i, slope) in slope_level.iter_mut().enumerate() {
                    *slope = pole[i + 3] - pole[i];
                }
                for k in (1..degree).rev() {
                    casteljau_level(&mut slope_level, k, 3, t);
                }
                std::array::from_fn(|j| degree as f64 * slope_level[j])
            } else {
                [0.0; 3]
            };
            tangents.push(std::array::from_fn(|j| {
                (d[j] * w - point[j] * d[2]) / (w * w)
            }));
        }
    }
    Ok((points, tangents))
}

/// Floating parity of rightward horizontal rays against a closed list of
/// already y-monotone planar rational Bézier pieces. This is not a certificate.
pub fn monotone_bezier_parity(
    pieces: &[&[f64]],
    points: &[[f64; 2]],
) -> Result<Vec<bool>, &'static str> {
    let mut order: Vec<_> = (0..points.len())
        .filter(|&i| !points[i][1].is_nan())
        .collect();
    order.sort_by(|&i, &j| points[i][1].partial_cmp(&points[j][1]).unwrap());
    let mut parity = vec![false; points.len()];
    let mut level = Vec::new();
    for &piece in pieces {
        if piece.is_empty() || !piece.len().is_multiple_of(3) {
            return Err("rational parity needs nonempty homogeneous XYW pieces");
        }
        let last = piece.len() - 3;
        let (y0, y1) = (piece[1] / piece[2], piece[last + 1] / piece[last + 2]);
        if y0 == y1 || y0.is_nan() || y1.is_nan() {
            continue;
        }
        let (low, high) = (y0.min(y1), y0.max(y1));
        let first = order.partition_point(|&i| points[i][1] < low);
        // Half-open: a vertex at the upper end never belongs to this crossing.
        let end = order.partition_point(|&i| points[i][1] < high);
        if first == end {
            continue;
        }
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        for pole in piece.chunks_exact(3) {
            let x = pole[0] / pole[2];
            if x.is_nan() {
                x_min = f64::NAN;
                x_max = f64::NAN;
                break;
            }
            x_min = x_min.min(x);
            x_max = x_max.max(x);
        }
        level.resize(piece.len(), 0.0);
        let rising = y1 > y0;
        for &i in &order[first..end] {
            let [x, y] = points[i];
            if x < x_min {
                parity[i] ^= true;
            } else if x >= x_min && x <= x_max {
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..56 {
                    let mid = 0.5 * (lo + hi);
                    let [_, hy, w] = homogeneous_bezier_at(piece, &mut level, mid);
                    if (hy / w <= y) == rising {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let [hx, _, w] = homogeneous_bezier_at(piece, &mut level, 0.5 * (lo + hi));
                parity[i] ^= hx / w > x;
            }
        }
    }
    Ok(parity)
}

fn axis_count(length: usize, degree: usize) -> Result<usize, &'static str> {
    degree
        .checked_add(1)
        .and_then(|p| length.checked_sub(p))
        .ok_or("spline knot vector too short for the degree")
}

pub fn layout_count(axes: &[(usize, usize)]) -> Result<usize, &'static str> {
    axes.iter().try_fold(1usize, |n, &(length, degree)| {
        n.checked_mul(axis_count(length, degree)?)
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or("too many spline basis functions")
    })
}

pub fn greville_grid(axes: &[(&[f64], usize)]) -> Result<Vec<f64>, &'static str> {
    let mut nodes = Vec::with_capacity(axes.len());
    let mut count = 1usize;
    for &(knots, degree) in axes {
        let n = axis_count(knots.len(), degree)?;
        count = count.checked_mul(n).ok_or("too many Greville points")?;
        nodes.push(
            (0..n)
                .map(|i| knots[i + 1..i + 1 + degree].iter().sum::<f64>() / degree as f64)
                .collect::<Vec<_>>(),
        );
    }
    let mut out = Vec::with_capacity(
        count
            .checked_mul(axes.len())
            .ok_or("too many Greville coordinates")?,
    );
    for i in 0..count {
        let mut ordinal = i;
        for axis in &nodes {
            out.push(axis[ordinal % axis.len()]);
            ordinal /= axis.len();
        }
    }
    Ok(out)
}

pub struct TensorBasis {
    pub values: Vec<f64>,
    pub gradients: Option<Vec<f64>>,
    pub hessians: Option<Vec<f64>>,
    pub columns: Vec<isize>,
    pub support: usize,
    pub basis_count: usize,
}

struct AxisJet {
    width: usize,
    first: usize,
    ndu: Vec<f64>,
    left: Vec<f64>,
    right: Vec<f64>,
    differences: Vec<f64>,
    jet: Vec<[f64; 3]>,
}

impl AxisJet {
    fn new(width: usize) -> Result<Self, String> {
        let square = width.checked_mul(width).ok_or("spline degree too large")?;
        Ok(Self {
            width,
            first: 0,
            ndu: vec![0.0; square],
            left: vec![0.0; width],
            right: vec![0.0; width],
            differences: vec![0.0; 2 * width],
            jet: vec![[0.0; 3]; width],
        })
    }

    /// Piegl and Tiller A2.3 (DersBasisFuns) on the one nonempty span.
    fn evaluate(&mut self, knot: &[f64], count: usize, x: f64, order: usize) -> Result<(), String> {
        let width = self.width;
        let p = width - 1;
        if !x.is_finite() || x < knot[p] || x > knot[count] {
            return Err(format!("spline parameter {x} lies outside its knot domain"));
        }
        // Interior repeated knots take their right trace; the final endpoint takes the last span.
        let span = (knot.partition_point(|&u| u <= x) - 1).clamp(p, count - 1);
        if knot[span] == knot[span + 1] {
            return Err("spline parameter resolves to a zero-width knot span".into());
        }
        self.first = span - p;
        let ndu = &mut self.ndu;
        ndu[0] = 1.0;
        for j in 1..=p {
            self.left[j] = x - knot[span + 1 - j];
            self.right[j] = knot[span + j] - x;
            let mut saved = 0.0;
            for r in 0..j {
                let denom = self.right[r + 1] + self.left[j - r];
                ndu[j * width + r] = denom;
                let term = ndu[r * width + j - 1] / denom;
                ndu[r * width + j] = saved + self.right[r + 1] * term;
                saved = self.left[j - r] * term;
            }
            ndu[j * width + j] = saved;
        }
        for (r, value) in self.jet.iter_mut().enumerate() {
            *value = [ndu[r * width + p], 0.0, 0.0];
            let a = &mut self.differences;
            a.fill(0.0);
            a[0] = 1.0;
            let (mut old, mut next) = (0, width);
            let mut factor = p as f64;
            for k in 1..=order.min(p) {
                let pk = p - k;
                let denom = (pk + 1) * width;
                let mut derivative = 0.0;
                if r >= k {
                    let rk = r - k;
                    a[next] = a[old] / ndu[denom + rk];
                    derivative = a[next] * ndu[rk * width + pk];
                }
                let first = k.saturating_sub(r).max(1);
                let last = if r <= pk + 1 { k - 1 } else { p - r };
                for j in first..=last {
                    let rkj = (r + j) - k;
                    a[next + j] = (a[old + j] - a[old + j - 1]) / ndu[denom + rkj];
                    derivative += a[next + j] * ndu[rkj * width + pk];
                }
                if r <= pk {
                    a[next + k] = -a[old + k - 1] / ndu[denom + r];
                    derivative += a[next + k] * ndu[r * width + pk];
                }
                value[k] = derivative * factor;
                factor *= (p - k) as f64;
                std::mem::swap(&mut old, &mut next);
            }
        }
        Ok(())
    }
}

/// One to three directions, mixed degrees, and orders zero through two. Points
/// are row-major `(query, direction)`; derivative axes follow the support axis.
pub fn tensor_basis(
    knots: &[&[f64]],
    degrees: &[usize],
    points: &[f64],
    order: usize,
) -> Result<TensorBasis, String> {
    let dim = degrees.len();
    if !(1..=3).contains(&dim) || knots.len() != dim || points.len() % dim != 0 || order > 2 {
        return Err("invalid spline tensor dimension or derivative order".into());
    }
    let mut axes = Vec::with_capacity(dim);
    let mut counts = Vec::with_capacity(dim);
    let mut strides = Vec::with_capacity(dim);
    let (mut support, mut basis_count) = (1usize, 1usize);
    for (&degree, &knot) in degrees.iter().zip(knots) {
        let width = degree.checked_add(1).ok_or("spline degree too large")?;
        let count = axis_count(knot.len(), degree)?;
        if count < width
            || knot.iter().any(|x| !x.is_finite())
            || knot.windows(2).any(|w| w[0] > w[1])
            || knot[degree] >= knot[count]
        {
            return Err("invalid spline knot vector".into());
        }
        strides.push(basis_count);
        basis_count = basis_count
            .checked_mul(count)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("too many spline basis functions")?;
        support = support
            .checked_mul(width)
            .ok_or("too many spline support functions")?;
        counts.push(count);
        axes.push(AxisJet::new(width)?);
    }
    let len = (points.len() / dim)
        .checked_mul(support)
        .ok_or("too many spline queries")?;
    let n_grad = len.checked_mul(dim).ok_or("too many spline derivatives")?;
    let n_hess = n_grad
        .checked_mul(dim)
        .ok_or("too many spline derivatives")?;
    let mut out = TensorBasis {
        values: Vec::with_capacity(len),
        columns: Vec::with_capacity(len),
        gradients: (order >= 1).then(|| Vec::with_capacity(n_grad)),
        hessians: (order >= 2).then(|| Vec::with_capacity(n_hess)),
        support,
        basis_count,
    };
    for point in points.chunks_exact(dim) {
        for d in 0..dim {
            axes[d].evaluate(knots[d], counts[d], point[d], order)?;
        }
        for slot in 0..support {
            let (mut tail, mut column) = (slot, 0usize);
            let mut jets = [[0.0; 3]; 3];
            for (d, axis) in axes.iter().enumerate() {
                let local = tail % axis.width;
                tail /= axis.width;
                column += (axis.first + local) * strides[d];
                jets[d] = axis.jet[local];
            }
            let product = |a: usize, b: usize| {
                jets[..dim]
                    .iter()
                    .enumerate()
                    .map(|(d, j)| j[usize::from(d == a) + usize::from(d == b)])
                    .product()
            };
            out.columns.push(column as isize);
            out.values.push(product(dim, dim));
            if let Some(g) = &mut out.gradients {
                g.extend((0..dim).map(|d| product(d, dim)));
            }
            if let Some(h) = &mut out.hessians {
                h.extend((0..dim).flat_map(|d| (0..dim).map(move |e| product(d, e))));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn rightward_parity_is_half_open_at_vertices_and_closed_at_the_left_ray_origin_only() {
        let sides: [&[f64]; 4] = [
            &[0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &[1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            &[0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        ];
        let points = [
            [0.5, 1.0],
            [-0.1, 0.0],
            [1.0, 0.5],
            [0.5, 0.0],
            [0.0, 0.5],
            [0.5, f64::NAN],
        ];
        assert_eq!(
            super::monotone_bezier_parity(&sides, &points).unwrap(),
            [false, false, false, true, true, false]
        );
    }

    #[test]
    fn indexed_rational_bezier_reads_keep_the_signed_local_tangent() {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let source = [
            1.0, 0.0, 1.0, w, w, w, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, w, w, w, 1.0, 0.0, 1.0,
        ];
        let (point, tangent) =
            super::rational_bezier_points(&source, 2, 3, Some(&[1, 0]), &[0.5, 0.5], true).unwrap();
        let tangent = tangent.unwrap();
        let scale = 2.0 / (1.0 + w);
        for ([x, y], [dx, dy], direction) in point
            .into_iter()
            .zip(tangent)
            .zip([1.0, -1.0])
            .map(|((p, t), direction)| (p, t, direction))
        {
            assert!((x - w).abs() < 3e-16 && (y - w).abs() < 3e-16);
            assert!(
                (dx - direction * scale).abs() < 3e-16 && (dy + direction * scale).abs() < 3e-16
            );
        }
    }

    #[test]
    fn homogeneous_subdivision_preserves_the_circle_and_shared_joins() {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let source = [1.0, 0.0, 1.0, w, w, w, 0.0, 1.0, 1.0];
        let result = super::subdivide_bezier(&source, 3, 3, &[0.25, 0.5]).unwrap();
        assert_eq!(result.len(), 27);
        for (piece, t) in [0.25_f64, 0.5].into_iter().enumerate() {
            let end = (piece + 1) * 9;
            let join = &result[end - 3..end];
            assert_eq!(join, &result[end..end + 3]);
            let expected_x = (1.0 - t).powi(2) + 2.0 * (1.0 - t) * t * w;
            assert!((join[0] - expected_x).abs() < 2e-16);
            let radius = join[0].hypot(join[1]) / join[2];
            assert!((radius - 1.0).abs() < 3e-16);
        }
    }

    use super::*;

    #[test]
    fn a_crease_uses_right_trace_and_the_terminal_knot_uses_left_trace() {
        let knots: &[f64] = &[0.0, 0.0, 0.25, 1.0, 1.0];
        let jet = tensor_basis(&[knots], &[1], &[0.0, 0.25, 1.0], 2).unwrap();
        assert_eq!(jet.columns, [0, 1, 1, 2, 1, 2]);
        assert_eq!(jet.values, [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            jet.gradients.unwrap(),
            [-4.0, 4.0, -4.0 / 3.0, 4.0 / 3.0, -4.0 / 3.0, 4.0 / 3.0]
        );
        assert_eq!(jet.hessians.unwrap(), [0.0; 6]);
        assert!(tensor_basis(&[knots], &[1], &[1.1], 1).is_err());
    }
}
