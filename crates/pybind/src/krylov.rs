//! The matrix-free Krylov primitives' Python surface: `conjugate_gradient`, `minres` and
//! `steihaug_cg`. Thin glue over [`numerics::linear::krylov`]; the operator is called back under
//! the held GIL.

use numerics::linear::krylov::{
    conjugate_gradient, minres, steihaug_cg, KrylovControls, KrylovError, KrylovSolution,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type Vector<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;

fn operator<'a, 'py>(
    py: Python<'py>,
    apply: &'a Bound<'py, PyAny>,
) -> impl FnMut(&[f64]) -> PyResult<Vec<f64>> + use<'a, 'py> {
    move |v: &[f64]| {
        let product: Vector<'py> = apply.call1((PyArray1::from_slice(py, v),))?.extract()?;
        Ok(product.as_array().to_vec())
    }
}

fn refusal(e: KrylovError<PyErr>) -> PyErr {
    match e {
        KrylovError::Operator(error) => error,
        refused => PyValueError::new_err(refused.to_string()),
    }
}

type Solution<'py> = (Arr<'py>, usize, bool, f64);

fn solution(py: Python<'_>, s: KrylovSolution) -> Solution<'_> {
    (
        s.x.into_pyarray(py),
        s.iterations,
        s.converged,
        s.residual_norm,
    )
}

/// `conjugate_gradient(apply, b, x0, rtol, atol, max_iterations) -> (x, iterations, converged,
/// residual_norm)` ([`conjugate_gradient`]); `apply(v)` returns `A v`.
///
/// # Errors
/// `ValueError` for a tolerance or a length, and the operator's own exception unchanged.
#[pyfunction]
#[pyo3(name = "conjugate_gradient")]
fn py_conjugate_gradient<'py>(
    py: Python<'py>,
    apply: &Bound<'py, PyAny>,
    b: Vector<'py>,
    x0: Option<Vector<'py>>,
    rtol: f64,
    atol: f64,
    max_iterations: Option<usize>,
) -> PyResult<Solution<'py>> {
    let b = b.as_array().to_vec();
    let x0 = x0.map(|v| v.as_array().to_vec());
    let controls = KrylovControls {
        rtol,
        atol,
        max_iterations,
    };
    let found =
        conjugate_gradient(operator(py, apply), &b, x0.as_deref(), controls).map_err(refusal)?;
    Ok(solution(py, found))
}

/// `minres(apply, b, x0, rtol, atol, max_iterations) -> (x, iterations, converged, residual_norm)`
/// ([`minres`]); `apply(v)` returns `A v`.
///
/// # Errors
/// As `conjugate_gradient`.
#[pyfunction]
#[pyo3(name = "minres")]
fn py_minres<'py>(
    py: Python<'py>,
    apply: &Bound<'py, PyAny>,
    b: Vector<'py>,
    x0: Option<Vector<'py>>,
    rtol: f64,
    atol: f64,
    max_iterations: Option<usize>,
) -> PyResult<Solution<'py>> {
    let b = b.as_array().to_vec();
    let x0 = x0.map(|v| v.as_array().to_vec());
    let controls = KrylovControls {
        rtol,
        atol,
        max_iterations,
    };
    let found = minres(operator(py, apply), &b, x0.as_deref(), controls).map_err(refusal)?;
    Ok(solution(py, found))
}

/// `steihaug_cg(hessian, gradient, radius, rtol, max_iterations) -> (step, stop, iterations)`
/// ([`steihaug_cg`]); `stop` is the [`numerics::linear::krylov::SteihaugStop`] spelling.
///
/// # Errors
/// `ValueError` for a radius or a length, and the operator's own exception unchanged.
#[pyfunction]
#[pyo3(name = "steihaug_cg")]
fn py_steihaug_cg<'py>(
    py: Python<'py>,
    hessian: &Bound<'py, PyAny>,
    gradient: Vector<'py>,
    radius: f64,
    rtol: f64,
    max_iterations: Option<usize>,
) -> PyResult<(Arr<'py>, &'static str, usize)> {
    let g = gradient.as_array().to_vec();
    let found =
        steihaug_cg(operator(py, hessian), &g, radius, rtol, max_iterations).map_err(refusal)?;
    Ok((
        found.step.into_pyarray(py),
        found.stop.name(),
        found.iterations,
    ))
}

/// Register this file's functions on `_native`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_conjugate_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(py_minres, m)?)?;
    m.add_function(wrap_pyfunction!(py_steihaug_cg, m)?)?;
    Ok(())
}
