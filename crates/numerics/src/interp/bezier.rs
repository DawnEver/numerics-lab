//! Planar rational Bezier pieces in homogeneous rows `(x w, y w, w)`: the spans of a clamped rational curve,
//! subdivision, points with tangents, and the parity of rays against closed monotone pieces.

use super::bspline::{BSplineBasis, BSplineError};

/// Planar homogeneous Bezier spans of the clamped rational curve on `basis`, in knot order: the number of non-empty
/// knot spans and, per span, `degree + 1` rows `(x w, y w, w)`. `points` holds `width >= 2` coordinates per control
/// point, of which the first two are read. Interior knots are raised to multiplicity `degree` by
/// [`BSplineBasis::insert_knot`]; a break of multiplicity `degree + 1` stays a jump between two spans.
///
/// # Errors
/// [`BSplineError::Invalid`] for a zero degree, an unclamped end, or poles and weights that do not match the basis.
#[allow(clippy::float_cmp)] // knot multiplicity is exact knot equality
pub fn rational_bezier_spans(
    basis: &BSplineBasis,
    points: &[f64],
    width: usize,
    weights: &[f64],
) -> Result<(usize, Vec<f64>), BSplineError> {
    let (degree, n) = (basis.degree(), basis.count());
    if degree == 0
        || width < 2
        || width.checked_mul(n) != Some(points.len())
        || n != weights.len()
        || !basis.is_clamped(false)
        || !basis.is_clamped(true)
    {
        return Err(BSplineError::Invalid(
            "Bezier spans need a clamped basis of positive degree and aligned rational poles"
                .into(),
        ));
    }
    let mut poles: Vec<[f64; 3]> = points
        .chunks_exact(width)
        .zip(weights)
        .map(|(p, &w)| [p[0] * w, p[1] * w, w])
        .collect();
    let mut refined = basis.clone();
    let [start, end] = basis.domain();
    for run in basis.knots().chunk_by(|a, b| a == b) {
        if run[0] > start && run[0] < end {
            for _ in run.len()..degree {
                let (next, insertion) = refined.insert_knot(run[0])?;
                poles = insertion.apply_points(&poles)?;
                refined = next;
            }
        }
    }
    let knots = refined.knots();
    let mut count = 0;
    let mut pieces = Vec::new();
    for span in (degree..refined.count()).filter(|&i| knots[i] < knots[i + 1]) {
        count += 1;
        pieces.extend(poles[span - degree..=span].iter().flatten());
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
///
/// # Errors
/// Poles that do not tile, or parameters that are not ordered inside `(0, 1)`.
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
///
/// # Errors
/// Poles, piece ids and parameters that do not align.
#[allow(clippy::cast_precision_loss, clippy::type_complexity)] // a degree; points with their optional tangents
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
///
/// # Errors
/// An empty piece or one that is not rows of three.
///
/// # Panics
/// Never: a point with a NaN ordinate is left out before the sort.
#[allow(clippy::float_cmp)] // a flat piece is exactly flat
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

    #[test]
    fn the_poles_of_zero_support_functions_enter_no_piece() {
        use crate::interp::BSplineBasis;
        let far = [99.0, -99.0];
        let live = [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [4.0, -1.0]];
        let plain = BSplineBasis::new(2, vec![0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0]).unwrap();
        let padded =
            BSplineBasis::new(2, vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0]).unwrap();
        let with_dead = [far, live[0], live[1], live[2], live[3], far].concat();
        let want =
            super::rational_bezier_spans(&plain, &live.concat(), 2, &[1.0, 0.5, 2.0, 1.5]).unwrap();
        let got =
            super::rational_bezier_spans(&padded, &with_dead, 2, &[7.0, 1.0, 0.5, 2.0, 1.5, 7.0])
                .unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn the_spans_of_a_rational_curve_keep_its_points_across_simple_and_full_breaks() {
        use crate::interp::BSplineBasis;
        for knots in [
            vec![0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0],
        ] {
            let basis = BSplineBasis::new(2, knots).unwrap();
            let all = [0.0, 0.0, 1.0, 2.0, 3.0, 1.0, 4.0, -1.0, 5.0, 0.5, 6.0, 2.0];
            let weights = &[1.0, 0.5, 2.0, 1.5, 1.0, 3.0][..basis.count()];
            let points = &all[..2 * basis.count()];
            let (count, pieces) = super::rational_bezier_spans(&basis, points, 2, weights).unwrap();
            assert_eq!((count, pieces.len()), (2, 18));
            for (piece, t, u) in [(0, 0.5, 0.2), (1, 0.25, 0.55)] {
                let (got, _) =
                    super::rational_bezier_points(&pieces, 2, 3, Some(&[piece]), &[t], false)
                        .unwrap();
                let (first, r) = basis.eval_rational_derivatives(u, weights, 0).unwrap();
                for (d, value) in got[0].iter().enumerate() {
                    let want: f64 = (0..3).map(|j| r[0][j] * points[2 * (first + j) + d]).sum();
                    assert!((value - want).abs() < 1e-14, "{value} {want}");
                }
            }
        }
    }
}
