//! The dense secant updates' Python surface: `bfgs_update`, `bfgs_inverse_update`, `sr1_update` and
//! `broyden_inverse_update`. Thin glue over [`numerics::nonlinear::secant`]; a skipped update comes back as
//! `None`, so the Python door can hand back the caller's own model.

use numerics::nonlinear::secant::{
    bfgs_inverse_update, bfgs_update, broyden_inverse_update, sr1_update, DenseUpdateError,
    SR1_SKIP,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Mat<'py> = Bound<'py, PyArray2<f64>>;
type Vector<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type Model<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;

/// The row-major entries of `model` and the vectors, for one dense update.
fn operands(model: &Model<'_>, s: &Vector<'_>, y: &Vector<'_>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        model.as_array().iter().copied().collect(),
        s.as_array().to_vec(),
        y.as_array().to_vec(),
    )
}

/// The updated model as an `n x n` array, or `None` for a skipped update.
fn reshaped(
    py: Python<'_>,
    n: usize,
    updated: Result<Option<Vec<f64>>, DenseUpdateError>,
) -> PyResult<Option<Mat<'_>>> {
    let updated = updated.map_err(|e| PyValueError::new_err(e.to_string()))?;
    updated
        .map(|entries| entries.into_pyarray(py).reshape([n, n]))
        .transpose()
}

/// `bfgs_update(b, s, y, floor, powell) -> B+ | None` ([`bfgs_update`]).
///
/// # Errors
/// `ValueError` for a shape that disagrees or a damping floor outside `(0, 1)`.
#[pyfunction]
#[pyo3(name = "bfgs_update")]
fn py_bfgs_update<'py>(
    py: Python<'py>,
    b: Model<'py>,
    s: Vector<'py>,
    y: Vector<'py>,
    floor: f64,
    powell: Option<f64>,
) -> PyResult<Option<Mat<'py>>> {
    let (b, s, y) = operands(&b, &s, &y);
    reshaped(py, s.len(), bfgs_update(&b, &s, &y, floor, powell))
}

/// `bfgs_inverse_update(h, s, y, floor) -> H+ | None` ([`bfgs_inverse_update`]).
///
/// # Errors
/// `ValueError` for a shape that disagrees.
#[pyfunction]
#[pyo3(name = "bfgs_inverse_update")]
fn py_bfgs_inverse_update<'py>(
    py: Python<'py>,
    h: Model<'py>,
    s: Vector<'py>,
    y: Vector<'py>,
    floor: f64,
) -> PyResult<Option<Mat<'py>>> {
    let (h, s, y) = operands(&h, &s, &y);
    reshaped(py, s.len(), bfgs_inverse_update(&h, &s, &y, floor))
}

/// `sr1_update(b, s, y, skip) -> B+ | None` ([`sr1_update`]).
///
/// # Errors
/// `ValueError` for a shape that disagrees.
#[pyfunction]
#[pyo3(name = "sr1_update")]
fn py_sr1_update<'py>(
    py: Python<'py>,
    b: Model<'py>,
    s: Vector<'py>,
    y: Vector<'py>,
    skip: f64,
) -> PyResult<Option<Mat<'py>>> {
    let (b, s, y) = operands(&b, &s, &y);
    reshaped(py, s.len(), sr1_update(&b, &s, &y, skip))
}

/// `broyden_inverse_update(h, s, y, floor) -> H+ | None` ([`broyden_inverse_update`]).
///
/// # Errors
/// `ValueError` for a shape that disagrees.
#[pyfunction]
#[pyo3(name = "broyden_inverse_update")]
fn py_broyden_inverse_update<'py>(
    py: Python<'py>,
    h: Model<'py>,
    s: Vector<'py>,
    y: Vector<'py>,
    floor: f64,
) -> PyResult<Option<Mat<'py>>> {
    let (h, s, y) = operands(&h, &s, &y);
    reshaped(py, s.len(), broyden_inverse_update(&h, &s, &y, floor))
}

/// Register this file's functions and constant on `_native`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_bfgs_update, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfgs_inverse_update, m)?)?;
    m.add_function(wrap_pyfunction!(py_sr1_update, m)?)?;
    m.add_function(wrap_pyfunction!(py_broyden_inverse_update, m)?)?;
    m.add("SR1_SKIP", SR1_SKIP)?;
    Ok(())
}
