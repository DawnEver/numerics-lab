//! Lexicographic root selection on a degree-two Fourier waveform
//! `c0 + c1 cos(phi) + s1 sin(phi) + c2 cos(2 phi) + s2 sin(2 phi)`: the half-angle substitution turns it into a
//! quartic whose real roots are isolated by derivative-root bisection, never by angular sampling.

fn value(coefficients: &[f64], x: f64) -> f64 {
    coefficients
        .iter()
        .rev()
        .fold(0.0, |value, c| value * x + c)
}

#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
// bisection stops on exact float exhaustion; degree <= 4
// `f64::midpoint` rounds differently near overflow; the written form keeps the numerics.
#[allow(clippy::manual_midpoint)]
fn real_roots(coefficients: &[f64]) -> Vec<f64> {
    let Some(degree) = coefficients.iter().rposition(|&x| x != 0.0) else {
        return Vec::new();
    };
    if degree == 0 {
        return Vec::new();
    }
    let p = &coefficients[..=degree];
    let mut edges = vec![-1.0];
    if degree > 1 {
        let derivative: Vec<_> = p
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, c)| i as f64 * c)
            .collect();
        edges.extend(
            real_roots(&derivative)
                .into_iter()
                .filter(|&x| -1.0 < x && x < 1.0),
        );
    }
    edges.push(1.0);
    let mut roots: Vec<_> = edges
        .iter()
        .copied()
        .filter(|&x| value(p, x) == 0.0)
        .collect();
    for interval in edges.windows(2) {
        let (mut a, mut b) = (interval[0], interval[1]);
        let (mut fa, fb) = (value(p, a), value(p, b));
        if fa == 0.0 || fb == 0.0 || (fa < 0.0) == (fb < 0.0) {
            continue;
        }
        for _ in 0..80 {
            let mid = 0.5 * (a + b);
            let fm = value(p, mid);
            if fm == 0.0 || mid == a || mid == b {
                a = mid;
                b = mid;
                break;
            }
            if (fa < 0.0) == (fm < 0.0) {
                a = mid;
                fa = fm;
            } else {
                b = mid;
            }
        }
        roots.push(0.5 * (a + b));
    }
    roots.sort_unstable_by(f64::total_cmp);
    roots.dedup();
    roots
}

fn angles([c0, c1, s1, c2, s2]: [f64; 5]) -> Vec<f64> {
    use std::f64::consts::{PI, TAU};
    let mut angles = Vec::new();
    for (offset, sign) in [(0.0, 1.0), (PI, -1.0)] {
        let (a, b) = (sign * c1, sign * s1);
        let p = [
            c0 + a + c2,
            2.0 * b + 4.0 * s2,
            2.0 * c0 - 6.0 * c2,
            2.0 * b - 4.0 * s2,
            c0 - a + c2,
        ];
        angles.extend(real_roots(&p).into_iter().map(|root| {
            let phi = offset + 2.0 * root.atan();
            if phi > PI {
                phi - TAU
            } else {
                phi
            }
        }));
    }
    angles
}

/// The root of the waveform `coefficients = [c0, c1, s1, c2, s2]` whose direction best faces `preferred`; a
/// rootless waveform yields its least-residual stationary angle, a constant one the preferred angle.
///
/// # Errors
/// A non-finite coefficient or preferred direction.
///
/// # Panics
/// Never: the normalized waveform is finite, so every comparison is ordered.
pub fn choose(coefficients: [f64; 5], preferred: [f64; 2]) -> Result<f64, &'static str> {
    if !coefficients.iter().chain(&preferred).all(|x| x.is_finite()) {
        return Err(
            "circle roots require finite waveform coefficients and a finite preferred direction",
        );
    }
    if coefficients[1..].iter().all(|&c| c == 0.0) {
        return Ok(preferred[1].atan2(preferred[0]));
    }
    let scale = coefficients.iter().map(|c| c.abs()).fold(0.0, f64::max);
    let coefficients = coefficients.map(|c| c / scale);
    let scale = preferred[0].abs().max(preferred[1].abs());
    let [px, py] = if scale == 0.0 {
        preferred
    } else {
        preferred.map(|p| p / scale)
    };
    let direction = |phi: f64| -px * phi.cos() - py * phi.sin();
    let roots = angles(coefficients);
    let cmp = |a: f64, b: f64| a.partial_cmp(&b).expect("finite normalized waveform");
    if let Some(root) = roots
        .into_iter()
        .min_by(|&a, &b| cmp(direction(a), direction(b)).then(cmp(a, b)))
    {
        return Ok(root);
    }
    let [c0, c1, s1, c2, s2] = coefficients;
    let error = |phi: f64| {
        (c0 + c1 * phi.cos() + s1 * phi.sin() + c2 * (2.0 * phi).cos() + s2 * (2.0 * phi).sin())
            .abs()
    };
    angles([0.0, s1, -c1, 2.0 * s2, -2.0 * c2])
        .into_iter()
        .chain([0.0, std::f64::consts::PI])
        .min_by(|&a, &b| {
            cmp(error(a), error(b))
                .then(cmp(direction(a), direction(b)))
                .then(cmp(a, b))
        })
        .ok_or("a circular waveform has no candidate")
}
