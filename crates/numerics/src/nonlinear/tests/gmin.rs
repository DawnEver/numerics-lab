//! Gmin stepping (numerics-lab#120): it leaves a seed whose tangent is singular, where plain
//! Newton refuses and source stepping cannot help, and it refuses by name when its schedule
//! stalls.

use super::*;

/// Whether the last solve ended by its own judgment. It starts at the root of the smallest shunt, so its reference, the
/// residual there, is rounding already and the bar lies below what the arithmetic gives: these tests admit a stagnated
/// end, and the root they compare with is the verdict.
fn ended(res: &ResultOf<Dense>) -> bool {
    res.ending.settled()
}

type Residual = Box<dyn Fn(&[f64]) -> Vec<f64>>;
/// `x -> J(x)`, row-major.
type Jacobian = Box<dyn Fn(&[f64]) -> Vec<f64>>;

/// A small dense system: closures for `r` and `J`, a Gaussian-elimination solve that refuses an
/// exactly singular tangent by name, and the two gmin capabilities switchable.
struct Dense {
    n: usize,
    residual: Residual,
    jacobian: Jacobian,
    shifts: bool,
    reports_diagonal: bool,
}

impl Dense {
    fn new(
        n: usize,
        residual: impl Fn(&[f64]) -> Vec<f64> + 'static,
        jacobian: impl Fn(&[f64]) -> Vec<f64> + 'static,
    ) -> Self {
        Self {
            n,
            residual: Box::new(residual),
            jacobian: Box::new(jacobian),
            shifts: true,
            reports_diagonal: true,
        }
    }
}

/// Gaussian elimination with partial pivoting; an exactly zero pivot is a singular tangent.
fn dense_solve(n: usize, matrix: &[f64], rhs: &[f64]) -> Result<Vec<f64>, NonlinearError> {
    let mut lu = matrix.to_vec();
    let mut rhs = rhs.to_vec();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&r1, &r2| lu[r1 * n + col].abs().total_cmp(&lu[r2 * n + col].abs()))
            .expect("col < n");
        if lu[pivot * n + col] == 0.0 {
            return Err(NonlinearError::Equation(format!(
                "singular tangent (no pivot in column {col})"
            )));
        }
        for c in 0..n {
            lu.swap(col * n + c, pivot * n + c);
        }
        rhs.swap(col, pivot);
        for row in col + 1..n {
            let factor = lu[row * n + col] / lu[col * n + col];
            for c in col..n {
                lu[row * n + c] -= factor * lu[col * n + c];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut out = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|c| lu[row * n + c] * out[c]).sum();
        out[row] = (rhs[row] - tail) / lu[row * n + row];
    }
    Ok(out)
}

impl NonlinearSystem for Dense {
    type Matrix = Vec<f64>;
    type Payload = ();

    fn initial_guess(&self) -> Vec<f64> {
        vec![0.0; self.n]
    }

    fn assemble(&mut self, _x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        Ok(AssembledState {
            system_matrix: None,
            total_energy: 0.0,
            state_change: 0.0,
            payload: None,
        })
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Err(NonlinearError::Equation("a Newton fixture".to_owned()))
    }

    fn residual(&mut self, x: &[f64], _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let r = (self.residual)(x);
        if r.iter().all(|v| v.is_finite()) {
            Ok(r)
        } else {
            Err(NonlinearError::TrialNotEvaluable(format!("x = {x:?}")))
        }
    }

    fn tangent(
        &mut self,
        x: &[f64],
        _state: &StateOf<Self>,
    ) -> Result<Option<Self::Matrix>, NonlinearError> {
        Ok(Some((self.jacobian)(x)))
    }

    fn solve_system(
        &mut self,
        matrix: &Self::Matrix,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        dense_solve(self.n, matrix, rhs)
    }

    fn shift_tangent_diagonal(
        &mut self,
        mut matrix: Self::Matrix,
        unknowns: &[usize],
        g: f64,
    ) -> Result<Self::Matrix, NonlinearError> {
        if !self.shifts {
            return Err(NonlinearError::UnsupportedSystem {
                strategy: "gmin-stepping",
                need: "a diagonal shift".to_owned(),
            });
        }
        for &i in unknowns {
            matrix[i * self.n + i] += g;
        }
        Ok(matrix)
    }

    fn tangent_diagonal(
        &mut self,
        matrix: &Self::Matrix,
    ) -> Result<Option<Vec<f64>>, NonlinearError> {
        Ok(self
            .reports_diagonal
            .then(|| (0..self.n).map(|i| matrix[i * self.n + i]).collect()))
    }
}

const BUS: f64 = 400.0;
const POLE: f64 = 230.0;

/// An averaged inverter's DC point: the bus `v` settles to `BUS`, the pole voltage `d v` to
/// `POLE`. At the zero seed the pole row's tangent `[d, v] = [0, 0]` -- the duty has no pivot.
fn averaged_inverter() -> Dense {
    Dense::new(
        2,
        |x| vec![x[0] - BUS, x[1] * x[0] - POLE],
        |x| vec![1.0, 0.0, x[1], x[0]],
    )
}

const IS: f64 = 1e-14;
const VT: f64 = 0.025_852;
const I_SOURCE: f64 = 1e-3;

/// A current source into a diode clamp: `Is (exp(v / Vt) - 1) = I`. Its seed tangent `Is / Vt`
/// is ~4e-13, so Newton's first step from 0 V lands at ~2.6e9 V.
fn diode_clamp() -> Dense {
    Dense::new(
        1,
        |x| vec![IS * ((x[0] / VT).exp() - 1.0) - I_SOURCE],
        |x| vec![IS / VT * (x[0] / VT).exp()],
    )
}

fn tight(max_iter: usize) -> SolveOptions {
    SolveOptions {
        rtol_energy_pct: 1e-8,
        ..SolveOptions::new(max_iter)
    }
}

#[test]
fn plain_newton_refuses_the_singular_seed_and_gmin_stepping_reaches_the_root() {
    let plain = NewtonStrategy::default().solve(&mut averaged_inverter(), &tight(50));
    assert!(
        matches!(&plain, Err(NonlinearError::Equation(m)) if m.contains("singular")),
        "{plain:?}"
    );
    for anchor in [GminAnchor::Ground, GminAnchor::PreviousStep] {
        let strategy = GminSteppingStrategy {
            anchor,
            ..GminSteppingStrategy::default()
        };
        let res = strategy
            .solve(&mut averaged_inverter(), &tight(50))
            .unwrap();
        assert!(ended(&res), "{anchor:?}: {}", res.outcome());
        assert!(
            (res.x[0] - BUS).abs() < 1e-9 * BUS,
            "{anchor:?}: {:?}",
            res.x
        );
        assert!(
            (res.x[1] - POLE / BUS).abs() < 1e-9,
            "{anchor:?}: {:?}",
            res.x
        );
    }
}

#[test]
fn the_registry_name_resolves_to_gmin_stepping_on_its_defaults() {
    let strategy = get_strategy::<Dense>(Some("gmin-stepping")).unwrap();
    assert_eq!(strategy.name(), "gmin-stepping");
    assert_eq!(strategy.stop_rule(), StopRule::Residual);
    let res = strategy
        .solve(&mut averaged_inverter(), &tight(50))
        .unwrap();
    assert!((res.x[1] - POLE / BUS).abs() < 1e-9, "{:?}", res.x);
}

#[test]
fn a_shunt_on_the_duty_alone_suffices_and_an_absolute_scale_clamps_the_diode() {
    // Only the pivotless row needs the shunt: the caller marks it, numerics knows no circuit.
    let strategy = GminSteppingStrategy {
        unknowns: ShuntedUnknowns::Only(vec![1]),
        ..GminSteppingStrategy::default()
    };
    let res = strategy
        .solve(&mut averaged_inverter(), &tight(50))
        .unwrap();
    assert!((res.x[1] - POLE / BUS).abs() < 1e-9, "{:?}", res.x);

    // The diode's seed diagonal (~4e-13 S) would scale every conductance to nothing, so the
    // schedule is declared in siemens.
    let root = VT * (I_SOURCE / IS + 1.0).ln();
    let plain = NewtonStrategy::default().solve(&mut diode_clamp(), &tight(50));
    assert!(
        !matches!(&plain, Ok(r) if r.converged() && (r.x[0] - root).abs() < 1e-9),
        "the planted control: plain Newton must not reach the clamp from 0 V, got {plain:?}"
    );
    let strategy = GminSteppingStrategy {
        scale: GminScale::Absolute,
        start: 1.0,
        floor: 1e-12,
        ..GminSteppingStrategy::default()
    };
    let res = strategy.solve(&mut diode_clamp(), &tight(50)).unwrap();
    assert!(ended(&res), "{}", res.outcome());
    assert!((res.x[0] - root).abs() < 1e-9, "{} vs {root}", res.x[0]);
}

#[test]
fn a_schedule_that_cannot_reach_zero_refuses_naming_the_conductance_it_reached() {
    // x^2 + 1 has no real root; x^2 + g x + 1 has one exactly while g >= 2. The schedule must
    // stall just above g = 2 and say so.
    let mut sys = Dense::new(1, |x| vec![x[0] * x[0] + 1.0], |x| vec![2.0 * x[0]]);
    let strategy = GminSteppingStrategy {
        scale: GminScale::Absolute,
        start: 100.0,
        floor: 1e-6,
        max_halvings: 4,
        ..GminSteppingStrategy::default()
    };
    let err = strategy.solve(&mut sys, &tight(60)).unwrap_err();
    let NonlinearError::ContinuationStalled {
        strategy: name,
        reached: Some(reached),
        attempted,
        halvings,
        ..
    } = &err
    else {
        panic!("expected a stalled continuation, got {err:?}");
    };
    assert_eq!(*name, "gmin-stepping");
    assert_eq!(*halvings, 4);
    assert!(*reached >= 2.0 && *reached < 3.0, "reached {reached}");
    assert!(
        *attempted < 2.0 && *attempted < *reached,
        "attempted {attempted}"
    );
    let message = err.to_string();
    assert!(message.contains("gmin-stepping") && message.contains("converged down to"));
}

#[test]
fn a_missing_capability_or_option_refuses_by_name() {
    let mut no_shift = averaged_inverter();
    no_shift.shifts = false;
    let err = GminSteppingStrategy::default()
        .solve(&mut no_shift, &tight(50))
        .unwrap_err();
    assert!(
        matches!(
            &err,
            NonlinearError::UnsupportedSystem {
                strategy: "gmin-stepping",
                ..
            }
        ),
        "{err:?}"
    );

    let mut no_diagonal = averaged_inverter();
    no_diagonal.reports_diagonal = false;
    let err = GminSteppingStrategy::default()
        .solve(&mut no_diagonal, &tight(50))
        .unwrap_err();
    assert!(err.to_string().contains("GminScale::Absolute"), "{err}");

    for (strategy, option) in [
        (
            GminSteppingStrategy {
                reduction: 1.0,
                ..GminSteppingStrategy::default()
            },
            "reduction",
        ),
        (
            GminSteppingStrategy {
                floor: 1.0,
                ..GminSteppingStrategy::default()
            },
            "floor",
        ),
        (
            GminSteppingStrategy {
                unknowns: ShuntedUnknowns::Only(vec![2]),
                ..GminSteppingStrategy::default()
            },
            "unknowns",
        ),
    ] {
        let err = strategy
            .solve(&mut averaged_inverter(), &tight(50))
            .unwrap_err();
        assert!(
            matches!(&err, NonlinearError::InvalidOption { option: o, .. } if *o == option),
            "{err:?}"
        );
    }
}
