//! The multi-secant / quasi-Newton iteration strategies' Python surface: `run_quasi_strategy` drives a
//! PYTHON `NonlinearSystem` with the Rust strategy of the same registry name ([`AndersonStrategy`],
//! [`BroydenStrategy`], [`BfgsStrategy`], [`LbfgsStrategy`]).
//!
//! [`PySystem`] is the seam crossing: each [`NonlinearSystem`] call is the Python system's method of the
//! same name, called back under the held GIL. The Python state object rides as the assembly's payload, so
//! every callback receives exactly the object `assemble` returned. A callback's exception is held and the
//! system refuses every later call, so the strategy stops at once and the ORIGINAL exception (a budget's
//! `IterationBudgetExceeded`, a `TrialNotEvaluable`, a `KeyboardInterrupt`) reaches the caller unchanged.

use numerics::nonlinear::{
    AndersonStrategy, AssembledState, BfgsStrategy, BroydenStrategy, IterationStrategy,
    LbfgsStrategy, NonlinearError, NonlinearSystem, SolveOptions, StateOf,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray1<f64>>;

/// A Python `NonlinearSystem` seen through the Rust seam.
struct PySystem<'py> {
    system: Bound<'py, PyAny>,
    linear: bool,
    seed: Vec<f64>,
    /// The first exception a callback raised; once set, every call refuses.
    raised: Option<PyErr>,
}

impl<'py> PySystem<'py> {
    /// Call into the Python system, holding its exception if it raises.
    fn call<T>(
        &mut self,
        f: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
    ) -> Result<T, NonlinearError> {
        if self.raised.is_some() {
            return Err(NonlinearError::Equation(
                "an earlier Python callback raised".to_owned(),
            ));
        }
        f(&self.system).map_err(|error| {
            let said = error.to_string();
            self.raised = Some(error);
            NonlinearError::Equation(said)
        })
    }

    /// `system.<method>(*args)` read back as a vector.
    fn vector(
        &mut self,
        method: &str,
        args: impl FnOnce(Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>>,
    ) -> Result<Vec<f64>, NonlinearError> {
        self.call(|system| {
            let args = pyo3::types::PyTuple::new(system.py(), args(system.py())?)?;
            vector_of(&system.call_method1(method, args)?)
        })
    }
}

fn vector_of(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array: PyArrayLike1<'_, f64, AllowTypeChange> = value.extract()?;
    Ok(array.as_array().to_vec())
}

fn array<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyAny> {
    PyArray1::from_slice(py, v).into_any()
}

/// The Python state object an assembly carries.
fn python_state<'s, 'py>(state: &'s StateOf<PySystem<'py>>) -> &'s Bound<'py, PyAny> {
    state
        .payload
        .as_ref()
        .expect("every PySystem assembly carries its Python state")
}

impl<'py> NonlinearSystem for PySystem<'py> {
    type Matrix = Bound<'py, PyAny>;
    type Payload = Bound<'py, PyAny>;

    fn is_linear(&self) -> bool {
        self.linear
    }

    fn initial_guess(&self) -> Vec<f64> {
        self.seed.clone()
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        self.call(|system| {
            let state = system.call_method1("assemble", (array(system.py(), x),))?;
            Ok(AssembledState {
                system_matrix: None,
                total_energy: state.getattr("total_energy")?.extract()?,
                state_change: state.getattr("state_change")?.extract()?,
                payload: Some(state),
            })
        })
    }

    fn solve_linear(&mut self, state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let state = python_state(state).clone();
        self.vector("solve_linear", |_| Ok(vec![state]))
    }

    fn residual(&mut self, x: &[f64], state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        let state = python_state(state).clone();
        self.vector("residual", |py| Ok(vec![array(py, x), state]))
    }

    fn solve_system(
        &mut self,
        matrix: &Self::Matrix,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        let matrix = matrix.clone();
        self.vector("solve_system", |py| Ok(vec![matrix, array(py, rhs)]))
    }

    fn solve_secant(
        &mut self,
        state: &StateOf<Self>,
        rhs: &[f64],
    ) -> Result<Vec<f64>, NonlinearError> {
        let state = python_state(state).clone();
        self.vector("solve_secant", |py| Ok(vec![state, array(py, rhs)]))
    }

    fn on_iteration(
        &mut self,
        i: usize,
        state: &StateOf<Self>,
        err: f64,
        alpha: f64,
        increment: f64,
    ) {
        let state = python_state(state).clone();
        // A raise is held and refuses the next call; there is nothing to return here.
        let _ = self.call(|system| {
            system.call_method1("on_iteration", (i, state, err, alpha, increment))?;
            Ok(())
        });
    }
}

/// `run_quasi_strategy(name, system, max_iter, rtol_energy_pct, m=None, beta=None)
/// -> (x, state, iterations, converged)`.
///
/// `name` is `anderson`, `quasi-newton` (Broyden), `bfgs` or `l-bfgs`; `m` (the history depth) and
/// `beta` (Anderson's mixing) are the strategy's own options, `None` keeping the Rust default. `state` is
/// the Python object the last `assemble` returned (`None` when none ran).
///
/// # Errors
/// `ValueError` for an unknown name or an option the strategy does not take, a callback's own exception
/// unchanged, and `RuntimeError` for a refusal of the strategy itself.
#[pyfunction]
#[pyo3(name = "run_quasi_strategy", signature = (name, system, max_iter, rtol_energy_pct, m=None, beta=None))]
#[allow(clippy::type_complexity)]
fn py_run_quasi_strategy<'py>(
    py: Python<'py>,
    name: &str,
    system: Bound<'py, PyAny>,
    max_iter: usize,
    rtol_energy_pct: f64,
    m: Option<usize>,
    beta: Option<f64>,
) -> PyResult<(Arr<'py>, Option<Bound<'py, PyAny>>, usize, bool)> {
    if beta.is_some() && name != "anderson" {
        return Err(PyValueError::new_err(format!(
            "beta is Anderson's mixing factor; '{name}' takes only m"
        )));
    }
    let strategy: Box<dyn IterationStrategy<PySystem<'py>>> = match name {
        "anderson" => {
            let default = AndersonStrategy::default();
            Box::new(AndersonStrategy {
                m: m.unwrap_or(default.m),
                beta: beta.unwrap_or(default.beta),
            })
        }
        "quasi-newton" => Box::new(BroydenStrategy {
            m: m.unwrap_or(BroydenStrategy::default().m),
        }),
        "bfgs" => Box::new(BfgsStrategy {
            m: m.unwrap_or(BfgsStrategy::default().m),
        }),
        "l-bfgs" => Box::new(LbfgsStrategy {
            m: m.unwrap_or(LbfgsStrategy::default().m),
        }),
        other => {
            return Err(PyValueError::new_err(format!(
                "'{other}' is no quasi-Newton strategy; run_quasi_strategy runs anderson, \
                 quasi-newton, bfgs and l-bfgs"
            )))
        }
    };
    let linear = system.getattr("is_linear")?.is_truthy()?;
    let seed = vector_of(&system.call_method0("initial_guess")?)?;
    let opts = SolveOptions {
        max_iter,
        rtol_energy_pct,
        seed: Some(seed.clone()),
        ..SolveOptions::default()
    };
    let mut seam = PySystem {
        system,
        linear,
        seed,
        raised: None,
    };
    let solved = strategy.solve(&mut seam, &opts);
    if let Some(error) = seam.raised.take() {
        return Err(error);
    }
    let result = solved.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let converged = result.converged();
    Ok((
        result.x.into_pyarray(py),
        result.state.and_then(|state| state.payload),
        result.iterations,
        converged,
    ))
}

/// Register this file's function on `_native`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_run_quasi_strategy, m)?)?;
    Ok(())
}
