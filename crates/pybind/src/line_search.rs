//! The line searches' Python surface: `backtracking`, `armijo`, `SufficientDecrease` and
//! `directional_line_search` (`strong_wolfe` lives with the L-BFGS family). Thin glue over
//! [`numerics::nonlinear::line_search`]; the callbacks are called back under the held GIL.

use numerics::nonlinear::line_search::{
    armijo, backtracking, directional_line_search, Backtrack, BacktrackError, Ray,
    SufficientDecrease,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type Vector<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type Found<T> = (f64, Option<T>, bool, Option<T>);

fn refusal(e: BacktrackError<PyErr>) -> PyErr {
    match e {
        BacktrackError::Evaluation(error) => error,
        refused => PyValueError::new_err(refused.to_string()),
    }
}

fn found<T>(b: Backtrack<T>) -> Found<T> {
    (b.step, b.trial, b.accepted, b.first)
}

/// `backtracking(trial, accept, tries, shrink) -> (step, trial, accepted, first)` ([`backtracking`]);
/// `trial(step)` returns any value, `None` for an unevaluable point; `accept(step, value)` judges it.
///
/// # Errors
/// `ValueError` for `tries` or `shrink`, and a callback's own exception unchanged.
#[pyfunction]
#[pyo3(name = "backtracking")]
fn py_backtracking<'py>(
    trial: &Bound<'py, PyAny>,
    accept: &Bound<'py, PyAny>,
    tries: i64,
    shrink: f64,
) -> PyResult<Found<Bound<'py, PyAny>>> {
    backtracking(
        |step| {
            let value = trial.call1((step,))?;
            Ok(if value.is_none() { None } else { Some(value) })
        },
        |step, value: &Bound<'py, PyAny>| accept.call1((step, value))?.is_truthy(),
        usize::try_from(tries).unwrap_or(0),
        shrink,
    )
    .map(found)
    .map_err(refusal)
}

/// `armijo(phi, phi0, slope0, c1, shrink, tries) -> (step, phi, accepted, first)` ([`armijo`]);
/// `phi(step)` returns a float, `None` for an unevaluable point.
///
/// # Errors
/// `ValueError` for the request, and the callback's own exception unchanged.
#[pyfunction]
#[pyo3(name = "armijo")]
fn py_armijo(
    phi: &Bound<'_, PyAny>,
    phi0: f64,
    slope0: f64,
    c1: f64,
    shrink: f64,
    tries: i64,
) -> PyResult<Found<f64>> {
    let tries = usize::try_from(tries).unwrap_or(0);
    armijo(
        |step| phi.call1((step,))?.extract::<Option<f64>>(),
        phi0,
        slope0,
        c1,
        shrink,
        tries,
    )
    .map(found)
    .map_err(refusal)
}

/// The Armijo predicate ([`SufficientDecrease`]): `predicate(step, phi) -> bool`.
#[pyclass(name = "SufficientDecrease", frozen)]
struct PySufficientDecrease(SufficientDecrease);

#[pymethods]
impl PySufficientDecrease {
    /// `SufficientDecrease(phi0, slope0, c1)`.
    ///
    /// # Errors
    /// `ValueError` for an ascent slope or a constant outside `(0, 1)`.
    #[new]
    fn new(phi0: f64, slope0: f64, c1: f64) -> PyResult<Self> {
        SufficientDecrease::new(phi0, slope0, c1)
            .map(Self)
            .map_err(refusal)
    }

    fn __call__(&self, step: f64, phi: f64) -> bool {
        self.0.holds(step, phi)
    }
}

/// `directional_line_search(residual, start, step, endpoint, r0, curvature) -> point | None`
/// ([`directional_line_search`]); exactly one of `step` and `endpoint` is given, flat. `residual`
/// takes a flat point and returns a flat residual, `None` for an unevaluable trial; `None` back
/// means no trial evaluated.
///
/// # Errors
/// `ValueError` unless exactly one of `step` and `endpoint` is given with `start`'s length, and the
/// callback's own exception unchanged.
#[pyfunction]
#[pyo3(name = "directional_line_search")]
fn py_directional_line_search<'py>(
    py: Python<'py>,
    residual: &Bound<'py, PyAny>,
    start: Vector<'py>,
    step: Option<Vector<'py>>,
    endpoint: Option<Vector<'py>>,
    r0: Vector<'py>,
    curvature: f64,
) -> PyResult<Option<Arr<'py>>> {
    let start = start.as_array().to_vec();
    let r0 = r0.as_array().to_vec();
    let (other, is_endpoint) = match (step, endpoint) {
        (Some(step), None) => (step.as_array().to_vec(), false),
        (None, Some(end)) => (end.as_array().to_vec(), true),
        _ => {
            return Err(PyValueError::new_err(
                "a directional search takes exactly one of a step and an endpoint",
            ))
        }
    };
    if other.len() != start.len() || r0.len() != start.len() {
        return Err(PyValueError::new_err(
            "a directional start, its step or endpoint and its residual must share one length",
        ));
    }
    let ray = if is_endpoint {
        Ray::Endpoint {
            start: &start,
            end: &other,
        }
    } else {
        Ray::Step {
            start: &start,
            step: &other,
        }
    };
    let point = directional_line_search(
        |p: &[f64]| -> PyResult<Option<Vec<f64>>> {
            let value = residual.call1((PyArray1::from_slice(py, p),))?;
            if value.is_none() {
                return Ok(None);
            }
            let value: Vector<'py> = value.extract()?;
            Ok(Some(value.as_array().to_vec()))
        },
        ray,
        &r0,
        curvature,
    )?;
    Ok(point.map(|p| p.into_pyarray(py)))
}

/// Register this file's functions and class on `_native`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_backtracking, m)?)?;
    m.add_function(wrap_pyfunction!(py_armijo, m)?)?;
    m.add_function(wrap_pyfunction!(py_directional_line_search, m)?)?;
    m.add_class::<PySufficientDecrease>()?;
    Ok(())
}
