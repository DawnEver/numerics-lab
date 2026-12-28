use faer::c64;
use numerics::dense::pencil::{generalized_eigenvalues, generalized_modes, PencilMode};

fn complex([re, im]: [f64; 2]) -> c64 {
    c64::new(re, im)
}

/// Both residuals of one mode, relative to `|beta| |A| + |alpha| |E|` (max-entry norms).
fn check_residuals(mode: &PencilMode, a: &[f64], e: &[f64]) {
    let n = mode.right.len();
    let alpha = complex(mode.alpha);
    let beta = complex(mode.beta);
    let largest = |m: &[f64]| m.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    let scale = beta.norm() * largest(a) + alpha.norm() * largest(e);
    for i in 0..n {
        let mut left = c64::new(0.0, 0.0);
        let mut right = left;
        for j in 0..n {
            let row = i * n + j;
            let column = j * n + i;
            right += (beta * a[row] - alpha * e[row]) * complex(mode.right[j]);
            left += complex(mode.left[j]).conj() * (beta * a[column] - alpha * e[column]);
        }
        assert!(left.norm() <= 1e-12 * scale, "left mode residual: {left:?}");
        assert!(
            right.norm() <= 1e-12 * scale,
            "right mode residual: {right:?}"
        );
    }
}

/// `|uᴴ v|` of two unit vectors: 1 when parallel, 0 when orthogonal.
fn overlap(u: &[[f64; 2]], v: &[[f64; 2]]) -> f64 {
    u.iter()
        .zip(v)
        .map(|(&u, &v)| complex(u).conj() * complex(v))
        .sum::<c64>()
        .norm()
}

#[test]
fn a_regular_pencil_with_singular_mass_keeps_the_infinite_mode() {
    let a = [2.0, 3.0, 0.0, 1.0];
    let e = [1.0, 0.0, 0.0, 0.0];
    let modes = generalized_modes(&a, &e, 2).unwrap();
    assert_eq!(modes.len(), 2);
    let finite = modes
        .iter()
        .find(|mode| complex(mode.beta) != c64::new(0.0, 0.0))
        .unwrap();
    assert!((complex(finite.alpha) / complex(finite.beta) - c64::new(2.0, 0.0)).norm() < 1e-12);
    assert_eq!(
        modes
            .iter()
            .filter(|mode| complex(mode.beta) == c64::new(0.0, 0.0))
            .count(),
        1
    );
    for mode in &modes {
        check_residuals(mode, &a, &e);
    }
}

#[test]
fn a_nonsymmetric_ordinary_matrix_keeps_both_complex_left_and_right_modes() {
    let a = [0.0, -2.0, 8.0, 0.0];
    let e = [1.0, 0.0, 0.0, 1.0];
    let modes = generalized_modes(&a, &e, 2).unwrap();
    let mut imaginary: Vec<_> = modes
        .iter()
        .map(|mode| {
            let eigenvalue = complex(mode.alpha) / complex(mode.beta);
            assert!(eigenvalue.re.abs() < 1e-12);
            eigenvalue.im
        })
        .collect();
    imaginary.sort_by(f64::total_cmp);
    assert_eq!(imaginary.len(), 2);
    assert!((imaginary[0] + 4.0).abs() < 1e-12);
    assert!((imaginary[1] - 4.0).abs() < 1e-12);
    for mode in &modes {
        check_residuals(mode, &a, &e);
    }
}

#[test]
fn malformed_inputs_and_indeterminate_modes_are_refused() {
    assert!(generalized_modes(&[1.0], &[], 1).is_err());
    assert!(generalized_modes(&[f64::NAN], &[1.0], 1).is_err());
    assert!(generalized_modes(&[0.0], &[0.0], 1).is_err());
}

#[test]
fn small_pencils_from_1x1_through_8x8_solve_without_scratch_underflow() {
    // The QZ workspace must cover every dimension down to 1x1 (faer 0.24.4 under-sized its own eigenvector pass).
    let scalar = generalized_modes(&[6.0], &[2.0], 1).unwrap();
    assert_eq!(scalar.len(), 1);
    let lam = complex(scalar[0].alpha) / complex(scalar[0].beta);
    assert!((lam.re - 3.0).abs() < 1e-12 && lam.im.abs() < 1e-12);

    // 1x1 infinite mode (singular E with nonzero A) must also work without panicking.
    let inf = generalized_modes(&[5.0], &[0.0], 1).unwrap();
    assert_eq!(inf.len(), 1);
    assert!(complex(inf[0].beta).norm() < 1e-12);
    assert!(complex(inf[0].alpha).norm() > 0.0);

    // Non-trivial real pencils with distinct eigenvalues 2..=n+1 across n = 1..=8.
    for n in 1..=8 {
        let mut a = vec![0.0; n * n];
        let mut e = vec![0.0; n * n];
        for i in 0..n {
            let idx = f64::from(u32::try_from(i).unwrap());
            let mass = idx + 1.0;
            let eig = idx + 2.0;
            a[i * n + i] = eig * mass;
            e[i * n + i] = mass;
            if i + 1 < n {
                a[i * n + (i + 1)] = 0.25;
            }
        }
        let modes = generalized_modes(&a, &e, n).unwrap();
        assert_eq!(modes.len(), n);
        let mut eigs: Vec<f64> = modes
            .iter()
            .map(|mode| {
                let lam = complex(mode.alpha) / complex(mode.beta);
                assert!(lam.im.abs() < 1e-10, "n={n}: unexpected imag {lam}");
                lam.re
            })
            .collect();
        eigs.sort_by(f64::total_cmp);
        for (i, &got) in eigs.iter().enumerate() {
            let want = f64::from(u32::try_from(i).unwrap()) + 2.0;
            assert!((got - want).abs() < 1e-10, "n={n}: got {got}, want {want}");
        }
    }
}

#[test]
fn a_one_by_one_zero_pencil_is_refused_as_indeterminate() {
    let why = generalized_modes(&[0.0], &[0.0], 1).unwrap_err();
    assert!(why.contains("indeterminate"), "{why}");
}

#[test]
fn an_rc_descriptor_pencil_keeps_its_finite_pole_and_two_infinite_modes() {
    // Source node, output node, source branch current: E is singular in two algebraic rows, det(sE - A) = sC + G.
    let (g, c) = (1.0e-3, 1.0e-6);
    let a = [-g, g, -1.0, g, -g, 0.0, 1.0, 0.0, 0.0];
    let e = [0.0, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, 0.0];
    let modes = generalized_modes(&a, &e, 3).unwrap();
    let zero = c64::new(0.0, 0.0);
    let (infinite, finite): (Vec<_>, Vec<_>) =
        modes.iter().partition(|mode| complex(mode.beta) == zero);
    assert_eq!((finite.len(), infinite.len()), (1, 2));
    let pole = complex(finite[0].alpha) / complex(finite[0].beta);
    assert!(
        (pole - c64::new(-g / c, 0.0)).norm() <= 1e-12 * g / c,
        "pole {pole}"
    );
    for mode in &infinite {
        assert!(
            complex(mode.alpha) != zero,
            "an infinite mode keeps a nonzero alpha"
        );
    }
    // The algebraic eigenspace is two-dimensional (ker E): both infinite modes carry independent vectors.
    assert!(overlap(&infinite[0].right, &infinite[1].right) < 1.0 - 1e-6);
    assert!(overlap(&infinite[0].left, &infinite[1].left) < 1.0 - 1e-6);
    for mode in &modes {
        check_residuals(mode, &a, &e);
    }
}

#[test]
fn a_repeated_semisimple_eigenvalue_keeps_independent_finite_vectors() {
    // A = 2I, E = I: the shifted diagonal vanishes exactly, which a division without a floor turns into NaN.
    let a = [2.0, 0.0, 0.0, 2.0];
    let e = [1.0, 0.0, 0.0, 1.0];
    let modes = generalized_modes(&a, &e, 2).unwrap();
    for mode in &modes {
        let eigenvalue = complex(mode.alpha) / complex(mode.beta);
        assert!((eigenvalue - c64::new(2.0, 0.0)).norm() < 1e-14);
        check_residuals(mode, &a, &e);
    }
    assert!(overlap(&modes[0].right, &modes[1].right) < 1e-12);
}

#[test]
fn a_singular_pencil_is_refused_by_name() {
    // det(sE - A) = det((s - 1) E) = 0 for every s: no eigenvalue is determined.
    let a = [1.0, 2.0, 2.0, 4.0];
    let why = generalized_modes(&a, &a, 2).unwrap_err();
    assert!(why.contains("singular"), "{why}");
    // A shared null vector in a larger pencil: x = e3 solves (sE - A) x = 0 for every s.
    let a = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0];
    let e = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let why = generalized_modes(&a, &e, 3).unwrap_err();
    assert!(why.contains("singular"), "{why}");
}

/// Two identical decoupled oscillators (an isotropic rotor's whirl pair): every eigenvalue is exactly double, which
/// faer's triangular back-solve turns into nonfinite vectors; each double pair gets independent null vectors.
#[test]
fn an_exactly_repeated_eigenvalue_gets_independent_finite_vectors() {
    let n = 4;
    let (k, m) = (4.0e4, 4.0);
    let mut a = vec![0.0; n * n];
    let mut e = vec![0.0; n * n];
    for i in 0..2 {
        a[i * n + 2 + i] = 1.0;
        a[(2 + i) * n + i] = -k;
        e[i * n + i] = 1.0;
        e[(2 + i) * n + 2 + i] = m;
    }
    let modes = generalized_modes(&a, &e, n).unwrap();
    assert_eq!(modes.len(), 4);
    let exact = (k / m).sqrt();
    for mode in &modes {
        let (alpha, beta) = (complex(mode.alpha), complex(mode.beta));
        let s = alpha / beta;
        assert!(
            s.re.abs() <= 1e-9 * exact && (s.im.abs() - exact).abs() <= 1e-12 * exact,
            "{s:?}"
        );
        for i in 0..n {
            let (mut right, mut left) = (c64::new(0.0, 0.0), c64::new(0.0, 0.0));
            for j in 0..n {
                right += (beta * a[i * n + j] - alpha * e[i * n + j]) * complex(mode.right[j]);
                left += complex(mode.left[j]).conj() * (beta * a[j * n + i] - alpha * e[j * n + i]);
            }
            assert!(
                right.norm() < 1e-10 && left.norm() < 1e-10,
                "residuals {right:?} {left:?}"
            );
        }
    }
    // The two modes at +j omega span a two-dimensional right eigenspace.
    let upper: Vec<&PencilMode> = modes
        .iter()
        .filter(|mode| (complex(mode.alpha) / complex(mode.beta)).im > 0.0)
        .collect();
    assert_eq!(upper.len(), 2);
    let overlap: c64 = (0..n)
        .map(|i| complex(upper[0].right[i]).conj() * complex(upper[1].right[i]))
        .sum();
    let norms: f64 = upper
        .iter()
        .map(|mode| {
            mode.right
                .iter()
                .map(|&v| complex(v).norm_sqr())
                .sum::<f64>()
                .sqrt()
        })
        .product();
    assert!(
        overlap.norm() <= 1e-10 * norms,
        "dependent vectors: {overlap:?}"
    );

    // The spectrum alone is the same QZ reduction's.
    let mut spectrum: Vec<f64> = generalized_eigenvalues(&a, &e, n)
        .unwrap()
        .into_iter()
        .map(|(alpha, beta)| (complex(alpha) / complex(beta)).im)
        .collect();
    spectrum.sort_by(f64::total_cmp);
    for (value, expected) in spectrum.iter().zip([-exact, -exact, exact, exact]) {
        assert!((value - expected).abs() <= 1e-12 * exact, "{spectrum:?}");
    }
}

/// A 5-inertia free-free torsional chain (stiffness `k`), each inertia tied to a carrier (`kc`), with one algebraic
/// output `y = x_0` making `E` singular: one infinite mode (`beta = 0`) beside the five finite
/// `omega^2 = 4 sin^2(m pi / 10) k / J + kc / J`, which the spectrum-only sweep reports without refusing.
#[test]
fn eigenvalues_report_an_infinite_mode_beside_the_exact_chain_spectrum() {
    let (k, kc, inertia, n) = (3.0e4, 5.0e2, 0.2, 6);
    let mut a = vec![0.0; n * n];
    let mut e = vec![0.0; n * n];
    for i in 0..5 {
        let links = if i == 0 || i == 4 { 1.0 } else { 2.0 };
        a[i * n + i] = links * k + kc;
        if i + 1 < 5 {
            a[i * n + i + 1] = -k;
            a[(i + 1) * n + i] = -k;
        }
        e[i * n + i] = inertia;
    }
    a[5 * n + 5] = 1.0;
    a[5 * n] = -1.0;
    let pairs = generalized_eigenvalues(&a, &e, n).unwrap();
    let infinite = pairs.iter().filter(|(_, beta)| beta == &[0.0, 0.0]).count();
    assert_eq!(infinite, 1, "{pairs:?}");
    let mut finite: Vec<f64> = pairs
        .iter()
        .filter(|(_, beta)| beta != &[0.0, 0.0])
        .map(|&(alpha, beta)| {
            let value = complex(alpha) / complex(beta);
            assert!(value.im.abs() <= 1e-9 * value.norm(), "{value:?}");
            value.re
        })
        .collect();
    finite.sort_by(f64::total_cmp);
    let exact: Vec<f64> = (0..5)
        .map(|m| {
            4.0 * (m as f64 * std::f64::consts::PI / 10.0).sin().powi(2) * k / inertia
                + kc / inertia
        })
        .collect();
    assert_eq!(finite.len(), 5);
    for (value, expected) in finite.iter().zip(&exact) {
        assert!(
            (value - expected).abs() <= 1e-10 * exact[4],
            "{finite:?} vs {exact:?}"
        );
    }
}

/// The first-order pencil of an isotropic Euler-Bernoulli rotor beam: `elements` equal elements in two identical
/// lateral planes on end springs `k_bearing`, so every eigenvalue is exactly double. States `(q, q')`, row-major.
fn rotor_beam(elements: usize, k_bearing: f64) -> (Vec<f64>, Vec<f64>, usize) {
    let dofs = 2 * (elements + 1);
    let (l, ei, rho_a) = (0.1_f64, 2.0e4, 15.0);
    let k = [
        [12.0, 6.0 * l, -12.0, 6.0 * l],
        [6.0 * l, 4.0 * l * l, -6.0 * l, 2.0 * l * l],
        [-12.0, -6.0 * l, 12.0, -6.0 * l],
        [6.0 * l, 2.0 * l * l, -6.0 * l, 4.0 * l * l],
    ];
    let m = [
        [156.0, 22.0 * l, 54.0, -13.0 * l],
        [22.0 * l, 4.0 * l * l, 13.0 * l, -3.0 * l * l],
        [54.0, 13.0 * l, 156.0, -22.0 * l],
        [-13.0 * l, -3.0 * l * l, -22.0 * l, 4.0 * l * l],
    ];
    let half = 2 * dofs;
    let n = 2 * half;
    let (mut a, mut e) = (vec![0.0; n * n], vec![0.0; n * n]);
    for i in 0..half {
        a[i * n + half + i] = 1.0;
        e[i * n + i] = 1.0;
    }
    for plane in 0..2 {
        let at = plane * dofs;
        for element in 0..elements {
            for r in 0..4 {
                for c in 0..4 {
                    let (i, j) = (at + 2 * element + r, at + 2 * element + c);
                    a[(half + i) * n + j] -= k[r][c] * ei / l.powi(3);
                    e[(half + i) * n + half + j] += m[r][c] * rho_a * l / 420.0;
                }
            }
        }
        for end in [at, at + dofs - 2] {
            a[(half + end) * n + end] -= k_bearing;
        }
    }
    (a, e, n)
}

/// From n = 75 faer's default QZ runs multishift sweeps with aggressive early deflation, which do not return on such a
/// pencil; the reduction holds them off.
#[test]
fn a_large_pencil_of_exactly_double_eigenvalues_converges() {
    let (a, e, n) = rotor_beam(12, 1.0e6);
    assert_eq!(n, 104);
    let pairs = generalized_eigenvalues(&a, &e, n).unwrap();
    let mut whirl: Vec<f64> = pairs
        .iter()
        .map(|&(alpha, beta)| (complex(alpha) / complex(beta)).im)
        .filter(|w| *w > 0.0)
        .collect();
    whirl.sort_by(f64::total_cmp);
    assert_eq!(whirl.len(), n / 2);
    let largest = whirl[whirl.len() - 1];
    for pair in whirl.chunks_exact(2) {
        assert!((pair[1] - pair[0]).abs() <= 1e-9 * largest, "{pair:?}");
    }
    for mode in &generalized_modes(&a, &e, n).unwrap() {
        check_residuals(mode, &a, &e);
    }
}

/// A steel shaft of 50 mm and 1 m between two pins, as `N` cubic beam elements with their consistent mass: the row-major
/// stiffness and mass on its free unknowns, first the deflections of the inner nodes, then every node's slope. Its modes
/// are `w = W sin(j phi)`, `slope = S cos(j phi)` with `phi = pi k / N`, so mode `k` solves a 2x2 pencil in `W` and `S`.
#[allow(clippy::cast_precision_loss)] // node and mode numbers
fn pinned_beam<const N: usize>() -> (Vec<f64>, Vec<f64>, usize, impl Fn(usize) -> f64) {
    let (bending, line_mass, l) = (6.4427e4, 15.41, 1.0 / N as f64);
    let (ks, ms) = (bending / l.powi(3), line_mass * l / 420.0);
    let ke = [
        [12.0, 6.0 * l, -12.0, 6.0 * l],
        [6.0 * l, 4.0 * l * l, -6.0 * l, 2.0 * l * l],
        [-12.0, -6.0 * l, 12.0, -6.0 * l],
        [6.0 * l, 2.0 * l * l, -6.0 * l, 4.0 * l * l],
    ];
    let me = [
        [156.0, 22.0 * l, 54.0, -13.0 * l],
        [22.0 * l, 4.0 * l * l, 13.0 * l, -3.0 * l * l],
        [54.0, 13.0 * l, 156.0, -22.0 * l],
        [-13.0 * l, -3.0 * l * l, -22.0 * l, 4.0 * l * l],
    ];
    let n = 2 * N;
    let deflection = |node: usize| (1..N).contains(&node).then(|| node - 1);
    let (mut k, mut m) = (vec![0.0; n * n], vec![0.0; n * n]);
    for element in 0..N {
        let free = [
            deflection(element),
            Some(N - 1 + element),
            deflection(element + 1),
            Some(N + element),
        ];
        for (p, row) in free.iter().enumerate() {
            for (q, column) in free.iter().enumerate() {
                if let (Some(row), Some(column)) = (row, column) {
                    k[row * n + column] += ks * ke[p][q];
                    m[row * n + column] += ms * me[p][q];
                }
            }
        }
    }
    let slowest = move |mode: usize| {
        let (sin, cos) = (std::f64::consts::PI * mode as f64 / N as f64).sin_cos();
        // 1 - cos, and below det K = 48 l^2 (1 - cos)^2 and the smaller root, free of cancellation.
        let versine = sin * sin / (1.0 + cos);
        let k = [24.0 * versine, -12.0 * l * sin, l * l * (8.0 + 4.0 * cos)];
        let m = [
            312.0 + 108.0 * cos,
            26.0 * l * sin,
            l * l * (8.0 - 6.0 * cos),
        ];
        let determinant = |x: [f64; 3]| x[0] * x[2] - x[1] * x[1];
        let stiff = 48.0 * l * l * versine * versine;
        let half = 0.5 * (k[0] * m[2] + k[2] * m[0] - 2.0 * k[1] * m[1]);
        let root = (half * half - stiff * determinant(m)).sqrt();
        (stiff / (half + root) * ks / ms).sqrt()
    };
    (k, m, n, slowest)
}

/// The first-order pencil of that shaft in SI: identity rows beside stiffnesses of 1e10 N/m, deflections beside slopes.
/// The reduction rounds against the largest entry, so unbalanced it moves the slowest mode in its eighth digit.
#[test]
fn a_pencil_in_mixed_units_keeps_its_slow_modes() {
    let (k, m, n, frequency) = pinned_beam::<40>();
    let s = 2 * n;
    let (mut a, mut e) = (vec![0.0; s * s], vec![0.0; s * s]);
    for i in 0..n {
        a[i * s + n + i] = 1.0;
        e[i * s + i] = 1.0;
        for j in 0..n {
            a[(n + i) * s + j] = -k[i * n + j];
            e[(n + i) * s + n + j] = m[i * n + j];
        }
    }
    let modes = generalized_modes(&a, &e, s).unwrap();
    let value = |mode: &PencilMode| complex(mode.alpha) / complex(mode.beta);
    let mut found: Vec<f64> = modes
        .iter()
        .map(|mode| value(mode).im)
        .filter(|w| *w > 0.0)
        .collect();
    found.sort_by(f64::total_cmp);
    assert_eq!(found.len(), n);
    for (at, w) in found.iter().take(4).enumerate() {
        let exact = frequency(at + 1);
        eprintln!("mode {}: {w} for {exact}, {:e}", at + 1, w / exact - 1.0);
        assert!((w / exact - 1.0).abs() < 1e-9);
    }
    // The vectors come back in the units given: the lower half of a right vector is the rate of its upper half.
    for mode in &modes {
        let shape = |i: usize| complex(mode.right[i]);
        let largest = (n..s).map(|i| shape(i).norm()).fold(0.0, f64::max);
        for i in 0..n {
            assert!((value(mode) * shape(i) - shape(n + i)).norm() < 1e-9 * largest);
        }
    }
}

/// The stiffness (over the density) and consistent mass (over the bulk modulus) of a 1 m air duct with rigid walls: one
/// column of `layers` square cells, two linear triangles each.
fn rigid_duct(layers: usize, density: f64) -> (Vec<f64>, Vec<f64>, usize) {
    let n = 2 * (layers + 1);
    let sound_speed = 343.0;
    let width = 1.0 / layers as f64;
    let point = |node: usize| [(node % 2) as f64 * width, (node / 2) as f64 / layers as f64];
    let (mut k, mut m) = (vec![0.0; n * n], vec![0.0; n * n]);
    for i in 0..layers {
        let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
        for cell in [[a, b, d], [a, d, c]] {
            let p = cell.map(point);
            let edge = [0, 1, 2].map(|v| {
                let (q, r) = (p[(v + 1) % 3], p[(v + 2) % 3]);
                [q[1] - r[1], r[0] - q[0]]
            });
            let twice = edge[0][0] * edge[1][1] - edge[0][1] * edge[1][0];
            for r in 0..3 {
                for s in 0..3 {
                    let stiff = (edge[r][0] * edge[s][0] + edge[r][1] * edge[s][1]) / (2.0 * twice);
                    let mass = twice / 24.0 * if r == s { 2.0 } else { 1.0 };
                    k[cell[r] * n + cell[s]] += stiff / density;
                    m[cell[r] * n + cell[s]] += mass / (density * sound_speed * sound_speed);
                }
            }
        }
    }
    (k, m, n)
}

/// Whether faer's sweeps run out on this pencil hangs on its last digit, so four roundings of it are reduced. The first
/// was refused as singular before the remaining coupling was judged by the norm of the pencil.
#[test]
fn a_long_regular_pencil_is_not_taken_for_a_singular_one() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut rounded = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        1.0 + ((seed % 5) as f64 - 2.0) * f64::EPSILON
    };
    let layers = 200;
    for _ in 0..4 {
        let (mut k, mut m, n) = rigid_duct(layers, 1.2);
        for value in k.iter_mut().chain(m.iter_mut()) {
            *value *= rounded();
        }
        let mut squares: Vec<f64> = generalized_eigenvalues(&k, &m, n)
            .unwrap()
            .iter()
            .map(|(alpha, beta)| (complex(*alpha) / complex(*beta)).re)
            .collect();
        squares.sort_by(f64::total_cmp);
        // The rigid mode, then the axial ones of a chain of linear elements to second order in the cell.
        assert!(squares[0].abs() < 1e-9 * squares[1]);
        for (at, square) in squares[1..4].iter().enumerate() {
            let exact = (std::f64::consts::PI * (at + 1) as f64 * 343.0).powi(2);
            assert!((square / exact - 1.0).abs() < 1e-3, "{at}: {square}");
        }
    }
}

/// Four states whose rates are algebraic unknowns, and four outputs no equation reads. No scaling gives such a pencil
/// rows and columns of equal norm: a balancing that sought one ran to 1e-14 and 1e14, and the roots were 0.2 % off
/// without a refusal.
#[test]
fn outputs_no_equation_reads_leave_the_finite_modes_exact() {
    // Decay rates 20, 100, 150 and 3000, mixed by a matrix of determinant one.
    let mixed = [
        [7960.0, -5190.0, -2720.0, 2690.0],
        [25060.0, -16640.0, -8420.0, 8440.0],
        [41420.0, -27680.0, -13840.0, 13980.0],
        [76660.0, -51390.0, -25520.0, 25790.0],
    ];
    let n = 12;
    let (mut a, mut e) = (vec![0.0; n * n], vec![0.0; n * n]);
    for i in 0..4 {
        e[i * n + i] = 1.0;
        a[i * n + 4 + i] = 1.0;
        a[(4 + i) * n + 4 + i] = 1.0;
        a[(4 + i) * n..][..4].copy_from_slice(&mixed[i]);
        a[(8 + i) * n + 8 + i] = 1.0;
        a[(8 + i) * n + i] = -2.0;
    }
    let check = |mut rates: Vec<f64>| {
        rates.sort_by(f64::total_cmp);
        assert_eq!(rates.len(), 4, "{rates:?}");
        for (rate, exact) in rates.iter().zip([20.0, 100.0, 150.0, 3000.0]) {
            assert!((rate / exact - 1.0).abs() < 1e-10, "{rate}: {exact}");
        }
    };
    let finite = |alpha: [f64; 2], beta: [f64; 2]| {
        (complex(beta).norm() > 1e-12 * complex(alpha).norm())
            .then(|| -(complex(alpha) / complex(beta)).re)
    };
    check(
        generalized_eigenvalues(&a, &e, n)
            .unwrap()
            .into_iter()
            .filter_map(|(alpha, beta)| finite(alpha, beta))
            .collect(),
    );
    check(
        generalized_modes(&a, &e, n)
            .unwrap()
            .iter()
            .filter_map(|mode| finite(mode.alpha, mode.beta))
            .collect(),
    );
}

/// A steel shaft of 20 mm and 1 m between two pins with a disk of 10 kg at midspan, `N` elements in two like planes
/// coupled by the disk's gyroscopic moment alone, at the spin `omega`: `[[0, I], [-K, -omega G]]` beside `diag(I, M)`.
fn spinning_disk<const N: usize>(omega: f64) -> (Vec<f64>, Vec<f64>, usize) {
    let (mut k, mut m, n, _) = pinned_beam::<N>();
    // From the 50 mm shaft's to this one's: the bending goes with the fourth power of the side, the mass with the second.
    k.iter_mut().for_each(|value| *value *= 0.0256);
    m.iter_mut().for_each(|value| *value *= 0.16);
    let (deflection, slope) = (N / 2 - 1, N - 1 + N / 2);
    m[deflection * n + deflection] += 10.0;
    m[slope * n + slope] += 0.05625;
    let (half, s) = (2 * n, 4 * n);
    let (mut a, mut e) = (vec![0.0; s * s], vec![0.0; s * s]);
    for i in 0..half {
        a[i * s + half + i] = 1.0;
        e[i * s + i] = 1.0;
    }
    for plane in [0, n] {
        for i in 0..n {
            for j in 0..n {
                a[(half + plane + i) * s + plane + j] = -k[i * n + j];
                e[(half + plane + i) * s + half + plane + j] = m[i * n + j];
            }
        }
    }
    let polar = 0.1125 * omega;
    a[(half + slope) * s + half + n + slope] = -polar;
    a[(half + n + slope) * s + half + slope] = polar;
    (a, e, s)
}

/// The planes are alike and the disk couples them weakly, so every mode has a near twin. A shift whose root cancels there
/// is good to half the digits and leaves the last subdiagonal standing above rounding: two spins in three did not end.
#[test]
fn a_spinning_disk_s_shaft_converges_at_every_spin() {
    for step in 0..=80 {
        let omega = 25.0 * f64::from(step);
        let (a, e, s) = spinning_disk::<20>(omega);
        let pairs =
            generalized_eigenvalues(&a, &e, s).unwrap_or_else(|why| panic!("{omega}: {why}"));
        let values: Vec<c64> = pairs
            .iter()
            .map(|&(alpha, beta)| complex(alpha) / complex(beta))
            .collect();
        // Nothing damps the shaft: every whirl is undamped, and turns either way.
        let fastest = values.iter().map(|value| value.im).fold(0.0, f64::max);
        assert_eq!(values.iter().filter(|value| value.im > 0.0).count(), s / 2);
        assert!(
            values.iter().all(|value| value.re.abs() < 1e-9 * fastest),
            "{omega}"
        );
        if step % 20 == 1 {
            for mode in &generalized_modes(&a, &e, s).unwrap() {
                check_residuals(mode, &a, &e);
            }
        }
    }
}
