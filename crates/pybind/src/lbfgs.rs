//! The L-BFGS / strong-Wolfe family's Python surface: `strong_wolfe`, `minimize_lbfgs`, the
//! `LbfgsMemory` class, their two failures and their two constants. Thin glue over
//! [`numerics::nonlinear::line_search::strong_wolfe`], [`numerics::nonlinear::lbfgs`] and
//! [`numerics::nonlinear::secant`]; the Python callbacks are called back under the held GIL.

use numerics::nonlinear::lbfgs::{self, Controls, Error, LbfgsMemory, CURVATURE_EPS};
use numerics::nonlinear::line_search::{strong_wolfe, WolfeControls, WolfeError};
use numerics::nonlinear::secant::SECANT_FLOOR;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type Mat<'py> = Bound<'py, PyArray2<f64>>;

pyo3::create_exception!(
    numerics_lab.line_search,
    WolfeSearchFailed,
    PyRuntimeError,
    "No strong-Wolfe step was found: the ray offers no descent, the evaluation budget ran out, or \
     the zoom bracket collapsed; the message names which and what to do."
);
pyo3::import_exception!(numpy.linalg, LinAlgError);
pyo3::create_exception!(
    numerics_lab.quasi_newton,
    SingularCompactModel,
    LinAlgError,
    "The compact L-BFGS middle matrix is singular in floating point; clear() the memory."
);

fn value_error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// `strong_wolfe(phi_and_slope, phi0, slope0, c1, c2, step, max_step, max_evaluations)
/// -> (step, phi, slope, evaluations, capped)`; `phi_and_slope(a)` returns the tuple `(phi, phi')`.
///
/// # Errors
/// `WolfeSearchFailed` for a failed search, `ValueError` for the constants, and the callback's own
/// exception unchanged.
#[pyfunction]
#[pyo3(name = "strong_wolfe")]
#[allow(clippy::too_many_arguments)]
fn py_strong_wolfe(
    phi_and_slope: &Bound<'_, PyAny>,
    phi0: f64,
    slope0: f64,
    c1: f64,
    c2: f64,
    step: f64,
    max_step: f64,
    max_evaluations: usize,
) -> PyResult<(f64, f64, f64, usize, bool)> {
    let controls = WolfeControls {
        c1,
        c2,
        step,
        max_step,
        max_evaluations,
    };
    let found = strong_wolfe(
        |a| phi_and_slope.call1((a,))?.extract::<(f64, f64)>(),
        phi0,
        slope0,
        controls,
    )
    .map_err(|e| match e {
        WolfeError::Evaluation(error) => error,
        WolfeError::Failed(failure) => WolfeSearchFailed::new_err(failure.to_string()),
        invalid @ WolfeError::InvalidConstants { .. } => value_error(invalid),
    })?;
    Ok((
        found.step,
        found.phi,
        found.slope,
        found.evaluations,
        found.capped,
    ))
}

/// `minimize_lbfgs(fun_and_grad, x0, memory, rtol, atol, max_iter)
/// -> (x, fun, grad, iterations, evaluations, converged, reason)`; `fun_and_grad(x)` returns `(f, grad)`.
///
/// # Errors
/// `ValueError` for the settings and for a gradient of the wrong shape, and the callback's own
/// exception unchanged.
#[pyfunction]
#[pyo3(name = "minimize_lbfgs")]
#[allow(clippy::type_complexity)]
fn py_minimize_lbfgs<'py>(
    py: Python<'py>,
    fun_and_grad: &Bound<'py, PyAny>,
    x0: PyArrayLike1<'py, f64, AllowTypeChange>,
    memory: usize,
    rtol: f64,
    atol: f64,
    max_iter: usize,
) -> PyResult<(Arr<'py>, f64, Arr<'py>, usize, usize, bool, &'static str)> {
    let controls = Controls {
        memory,
        rtol,
        atol,
        max_iterations: max_iter,
    };
    let call = |x: &[f64]| -> PyResult<(f64, Vec<f64>)> {
        let (value, gradient): (f64, PyArrayLike1<'py, f64, AllowTypeChange>) = fun_and_grad
            .call1((PyArray1::from_slice(py, x),))?
            .extract()?;
        Ok((value, gradient.as_array().to_vec()))
    };
    let solution =
        lbfgs::minimize(x0.as_array().to_vec(), controls, call).map_err(|e| match e {
            Error::Evaluation(error) => error,
            refused => value_error(refused),
        })?;
    Ok((
        solution.point.into_pyarray(py),
        solution.value,
        solution.gradient.into_pyarray(py),
        solution.iterations,
        solution.evaluations,
        solution.stop.converged(),
        solution.stop.reason(),
    ))
}

/// `LbfgsMemory(size)` -- the L-BFGS pair memory ([`LbfgsMemory`]).
#[pyclass(name = "LbfgsMemory")]
pub struct PyLbfgsMemory(LbfgsMemory);

#[pymethods]
impl PyLbfgsMemory {
    #[new]
    fn new(size: usize) -> PyResult<Self> {
        LbfgsMemory::new(size).map(Self).map_err(value_error)
    }

    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }

    #[getter]
    fn gamma(&self) -> f64 {
        self.0.gamma()
    }

    #[getter]
    fn dimension(&self) -> Option<usize> {
        self.0.dimension()
    }

    /// `pairs() -> [(s, y, rho)]`, oldest first.
    fn pairs<'py>(&self, py: Python<'py>) -> Vec<(Arr<'py>, Arr<'py>, f64)> {
        self.0
            .pairs()
            .iter()
            .map(|p| {
                (
                    PyArray1::from_slice(py, &p.s),
                    PyArray1::from_slice(py, &p.y),
                    p.rho,
                )
            })
            .collect()
    }

    /// `push(s, y) -> bool`: whether the pair was kept.
    fn push(
        &mut self,
        s: PyArrayLike1<'_, f64, AllowTypeChange>,
        y: PyArrayLike1<'_, f64, AllowTypeChange>,
    ) -> PyResult<bool> {
        let (s, y) = (s.as_array().to_vec(), y.as_array().to_vec());
        self.0.push(&s, &y).map_err(value_error)
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    /// `inverse_apply(q) -> H q`.
    fn inverse_apply<'py>(
        &self,
        py: Python<'py>,
        q: PyArrayLike1<'py, f64, AllowTypeChange>,
    ) -> PyResult<Arr<'py>> {
        let q = q.as_array().to_vec();
        Ok(self
            .0
            .inverse_apply(&q)
            .map_err(value_error)?
            .into_pyarray(py))
    }

    /// `compact_factors() -> (theta, W, M)`.
    fn compact_factors<'py>(&self, py: Python<'py>) -> PyResult<(f64, Mat<'py>, Mat<'py>)> {
        let f = self
            .0
            .compact_factors()
            .map_err(|e| SingularCompactModel::new_err(e.to_string()))?;
        let w = f.w.into_pyarray(py).reshape([f.n, f.columns])?;
        let m = f.m.into_pyarray(py).reshape([f.columns, f.columns])?;
        Ok((f.theta, w, m))
    }
}

/// Register this file's functions, class, failures and constants on `_native`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(py_strong_wolfe, m)?)?;
    m.add_function(wrap_pyfunction!(py_minimize_lbfgs, m)?)?;
    m.add_class::<PyLbfgsMemory>()?;
    m.add("WolfeSearchFailed", py.get_type::<WolfeSearchFailed>())?;
    m.add(
        "SingularCompactModel",
        py.get_type::<SingularCompactModel>(),
    )?;
    m.add("SECANT_FLOOR", SECANT_FLOOR)?;
    m.add("CURVATURE_EPS", CURVATURE_EPS)?;
    Ok(())
}
