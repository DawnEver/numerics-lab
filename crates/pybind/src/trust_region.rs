//! The trust-region primitives' Python surface: `agreement`, `update_radius` and `dogleg`. Thin glue over
//! [`numerics::nonlinear::trust_region`]; the model product is called back under the held GIL.

use numerics::nonlinear::trust_region::{
    agreement, dogleg, update_radius, RadiusRule, TrustRegionError,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type Vector<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;

/// `agreement(actual, predicted) -> rho` ([`agreement`]).
#[pyfunction]
#[pyo3(name = "agreement")]
fn py_agreement(actual_reduction: f64, predicted_reduction: f64) -> f64 {
    agreement(actual_reduction, predicted_reduction)
}

/// `update_radius(radius, rho, step_norm, max_radius, poor=None, good=None, shrink=None, grow=None)
/// -> radius` ([`update_radius`]); a `None` keeps [`RadiusRule::new`]'s value.
///
/// # Errors
/// `ValueError` unless `0 < poor < good < 1`.
#[pyfunction]
#[pyo3(
    name = "update_radius",
    signature = (radius, rho, step_norm, max_radius, poor=None, good=None, shrink=None, grow=None)
)]
#[allow(clippy::too_many_arguments)]
fn py_update_radius(
    radius: f64,
    rho: f64,
    step_norm: f64,
    max_radius: f64,
    poor: Option<f64>,
    good: Option<f64>,
    shrink: Option<f64>,
    grow: Option<f64>,
) -> PyResult<f64> {
    let default = RadiusRule::new(max_radius);
    let rule = RadiusRule {
        max_radius,
        poor: poor.unwrap_or(default.poor),
        good: good.unwrap_or(default.good),
        shrink: shrink.unwrap_or(default.shrink),
        grow: grow.unwrap_or(default.grow),
    };
    update_radius(radius, rho, step_norm, &rule).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// `dogleg(gradient, hessian_apply, newton_step, radius) -> step` ([`dogleg`]); `hessian_apply(v)` returns `B v`.
///
/// # Errors
/// `ValueError` for a model that is not positive definite along the gradient, and the callback's own
/// exception unchanged.
#[pyfunction]
#[pyo3(name = "dogleg")]
fn py_dogleg<'py>(
    py: Python<'py>,
    gradient: Vector<'py>,
    hessian_apply: &Bound<'py, PyAny>,
    newton_step: Vector<'py>,
    radius: f64,
) -> PyResult<Arr<'py>> {
    let apply = |v: &[f64]| -> PyResult<Vec<f64>> {
        let product: Vector<'py> = hessian_apply
            .call1((PyArray1::from_slice(py, v),))?
            .extract()?;
        Ok(product.as_array().to_vec())
    };
    let step = dogleg(
        &gradient.as_array().to_vec(),
        apply,
        &newton_step.as_array().to_vec(),
        radius,
    )
    .map_err(|e| match e {
        TrustRegionError::Evaluation(error) => error,
        refused => PyValueError::new_err(refused.to_string()),
    })?;
    Ok(step.into_pyarray(py))
}

/// Register this file's functions on `_native`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_agreement, m)?)?;
    m.add_function(wrap_pyfunction!(py_update_radius, m)?)?;
    m.add_function(wrap_pyfunction!(py_dogleg, m)?)?;
    Ok(())
}
