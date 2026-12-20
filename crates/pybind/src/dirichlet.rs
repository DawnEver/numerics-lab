//! `apply_dirichlet_triplets_real` / `apply_dirichlet_triplets_complex`: the Python face of
//! [`numerics::linear::apply_dirichlet_triplets`] (one pinned-row map, one sweep; a conflicting
//! pin refused by name). Thin glue: the triplets, rhs and groups cross as arrays.

use numerics::linear::{apply_dirichlet_triplets, DirichletGroup};
use numerics::sparse::{c64, Scalar};
use numpy::{Element, IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Pinned<'py, T> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<T>>,
    Bound<'py, PyArray1<T>>,
);

fn indices(values: &[i64], what: &str) -> PyResult<Vec<u32>> {
    values
        .iter()
        .map(|&v| {
            u32::try_from(v).map_err(|_| {
                PyValueError::new_err(format!(
                    "{what} index {v} is outside [0, 2**32): a negative or oversized index would wrap"
                ))
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn pinned<'py, T: Scalar + Element>(
    py: Python<'py>,
    rows: PyReadonlyArray1<'py, i64>,
    cols: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, T>,
    rhs: PyReadonlyArray1<'py, T>,
    group_values: PyReadonlyArray1<'py, T>,
    group_indices: Vec<PyReadonlyArray1<'py, i64>>,
    bias: T,
) -> PyResult<Pinned<'py, T>> {
    let rows = indices(rows.as_slice()?, "row")?;
    let cols = indices(cols.as_slice()?, "column")?;
    let values = values.as_slice()?.to_vec();
    if rows.len() != cols.len() || rows.len() != values.len() {
        return Err(PyValueError::new_err(format!(
            "COO triplets must be the same length; got rows={}, cols={}, values={}",
            rows.len(),
            cols.len(),
            values.len()
        )));
    }
    let group_values = group_values.as_slice()?;
    if group_values.len() != group_indices.len() {
        return Err(PyValueError::new_err(format!(
            "{} group values for {} index groups; give one value per group",
            group_values.len(),
            group_indices.len()
        )));
    }
    let groups = group_values
        .iter()
        .zip(&group_indices)
        .map(|(&value, ids)| {
            Ok(DirichletGroup {
                value,
                indices: indices(ids.as_slice()?, "pinned")?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mut rhs = rhs.as_slice()?.to_vec();
    let (rows, cols, values) =
        apply_dirichlet_triplets(rows, cols, values, &mut rhs, &groups, bias)
            .map_err(|why| PyValueError::new_err(why.to_string()))?;
    let wide = |v: Vec<u32>| v.into_iter().map(i64::from).collect::<Vec<_>>();
    Ok((
        wide(rows).into_pyarray(py),
        wide(cols).into_pyarray(py),
        values.into_pyarray(py),
        rhs.into_pyarray(py),
    ))
}

/// `apply_dirichlet_triplets_real(rows, cols, values, rhs, group_values, group_indices, bias)`
/// -> `(rows, cols, values, rhs)` with every group pinned (real values).
#[pyfunction]
#[pyo3(name = "apply_dirichlet_triplets_real")]
#[allow(clippy::too_many_arguments)]
pub fn py_apply_dirichlet_triplets_real<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray1<'py, i64>,
    cols: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, f64>,
    rhs: PyReadonlyArray1<'py, f64>,
    group_values: PyReadonlyArray1<'py, f64>,
    group_indices: Vec<PyReadonlyArray1<'py, i64>>,
    bias: f64,
) -> PyResult<Pinned<'py, f64>> {
    pinned(
        py,
        rows,
        cols,
        values,
        rhs,
        group_values,
        group_indices,
        bias,
    )
}

/// `apply_dirichlet_triplets_complex(...)`: the same with complex values and rhs; *bias* is `(re, im)`.
#[pyfunction]
#[pyo3(name = "apply_dirichlet_triplets_complex")]
#[allow(clippy::too_many_arguments)]
pub fn py_apply_dirichlet_triplets_complex<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray1<'py, i64>,
    cols: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, c64>,
    rhs: PyReadonlyArray1<'py, c64>,
    group_values: PyReadonlyArray1<'py, c64>,
    group_indices: Vec<PyReadonlyArray1<'py, i64>>,
    bias: (f64, f64),
) -> PyResult<Pinned<'py, c64>> {
    let bias = c64::new(bias.0, bias.1);
    pinned(
        py,
        rows,
        cols,
        values,
        rhs,
        group_values,
        group_indices,
        bias,
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_apply_dirichlet_triplets_real, m)?)?;
    m.add_function(wrap_pyfunction!(py_apply_dirichlet_triplets_complex, m)?)?;
    Ok(())
}
