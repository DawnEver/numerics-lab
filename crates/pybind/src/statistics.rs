//! `numerics::statistics` on `_native`: float64 arrays in, floats, tuples and dicts out; a refusal is a
//! `ValueError` carrying the kernel's own text.

use numerics::statistics::reference_grid::{
    local_spikes, reconcile, resample, spatial_outliers, Deviation, Ladder, Reach,
};
use numerics::statistics::settledness as st;
use numerics::statistics::steady::{last_period_errors, PeriodicRecord};
use numerics::statistics::StatisticsError;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Row = (f64, f64, f64, f64, f64, f64, f64);
type Mask<'py> = Bound<'py, PyArray1<bool>>;
type Resampled<'py> = (Bound<'py, PyArray2<f64>>, Vec<(Option<&'static str>, bool)>);
/// The rows of an `n x N` array, refusing any other column count.
fn rows<const N: usize>(a: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; N]>> {
    let v = a.as_array();
    if v.ncols() != N {
        return Err(PyValueError::new_err(format!(
            "expected an n x {N} array, got {} x {}",
            v.nrows(),
            v.ncols()
        )));
    }
    Ok(v.rows()
        .into_iter()
        .map(|r| std::array::from_fn(|j| r[j]))
        .collect())
}

fn refuse(e: &StatisticsError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn vec(a: &PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    a.as_array().iter().copied().collect()
}

/// `settled_cycle_envelope(times, samples, period)` -> `(mean per-cycle ripple, midpoint drift)`.
#[pyfunction]
#[pyo3(name = "settled_cycle_envelope")]
pub fn py_settled_cycle_envelope(
    times: PyReadonlyArray1<'_, f64>,
    samples: PyReadonlyArray1<'_, f64>,
    period: f64,
) -> PyResult<(f64, f64)> {
    st::cycle_envelope(&vec(&times), &vec(&samples), period).map_err(|e| refuse(&e))
}

/// `settled_per_cycle_drift(times, samples, period, block_periods, minimum_blocks)` -> block drift.
#[pyfunction]
#[pyo3(name = "settled_per_cycle_drift")]
pub fn py_settled_per_cycle_drift(
    times: PyReadonlyArray1<'_, f64>,
    samples: PyReadonlyArray1<'_, f64>,
    period: f64,
    block_periods: usize,
    minimum_blocks: usize,
) -> PyResult<f64> {
    st::per_cycle_drift(
        &vec(&times),
        &vec(&samples),
        period,
        block_periods,
        minimum_blocks,
    )
    .map_err(|e| refuse(&e))
}

/// `settled_midpoint_shape(midpoints)` -> `(trend over peak-to-peak, rising fraction)`.
#[pyfunction]
#[pyo3(name = "settled_midpoint_shape")]
pub fn py_settled_midpoint_shape(midpoints: PyReadonlyArray1<'_, f64>) -> (f64, f64) {
    st::midpoint_shape(&vec(&midpoints))
}

/// `settled_verdict(ratios, drop_factor, end_fraction)` -> `'settles'` or `'floor'`.
#[pyfunction]
#[pyo3(name = "settled_verdict")]
pub fn py_settled_verdict(
    ratios: PyReadonlyArray1<'_, f64>,
    drop_factor: f64,
    end_fraction: f64,
) -> PyResult<&'static str> {
    st::settle_verdict(&vec(&ratios), drop_factor, end_fraction)
        .map(st::SettleVerdict::as_str)
        .map_err(|e| refuse(&e))
}

/// `settled_sweep_windows(times, samples, period, width, step)` -> a list of
/// `(start, end, mean, ripple, drift, trend, monotone_fraction)`.
#[pyfunction]
#[pyo3(name = "settled_sweep_windows")]
pub fn py_settled_sweep_windows(
    times: PyReadonlyArray1<'_, f64>,
    samples: PyReadonlyArray1<'_, f64>,
    period: f64,
    width: f64,
    step: f64,
) -> PyResult<Vec<Row>> {
    let rows = st::sweep_windows(&vec(&times), &vec(&samples), period, width, step)
        .map_err(|e| refuse(&e))?;
    Ok(rows
        .into_iter()
        .map(|r| {
            (
                r.start,
                r.end,
                r.mean,
                r.ripple,
                r.drift,
                r.trend,
                r.monotone_fraction,
            )
        })
        .collect())
}

/// One leg's owned arrays: the time grid, flows and efforts (`samples x ports`), the load.
struct Leg {
    times: Vec<f64>,
    flows: Vec<f64>,
    efforts: Vec<f64>,
    load: Vec<f64>,
    ports: usize,
}

impl Leg {
    fn record(&self, rate: f64) -> PeriodicRecord<'_> {
        PeriodicRecord {
            times: &self.times,
            flows: &self.flows,
            efforts: &self.efforts,
            load: &self.load,
            rate,
        }
    }
}

fn leg(
    name: &str,
    times: &PyReadonlyArray1<'_, f64>,
    flows: &PyReadonlyArray2<'_, f64>,
    efforts: &PyReadonlyArray2<'_, f64>,
    load: &PyReadonlyArray1<'_, f64>,
) -> PyResult<Leg> {
    let (f, e) = (flows.as_array(), efforts.as_array());
    if f.dim() != e.dim() {
        return Err(PyValueError::new_err(format!(
            "the {name} flows are {:?} and its efforts {:?}; one samples x ports shape is needed",
            f.dim(),
            e.dim()
        )));
    }
    Ok(Leg {
        times: vec(times),
        flows: f.iter().copied().collect(),
        efforts: e.iter().copied().collect(),
        load: vec(load),
        ports: f.dim().1,
    })
}

/// `steady_last_period_errors(candidate_times, candidate_flows, candidate_efforts, candidate_load,
/// candidate_rate, reference_times, reference_flows, reference_efforts, reference_load, reference_rate,
/// candidate_window, reference_window, period, harmonic)` -> a dict of `flow`, `load`, `flow_harmonic`,
/// `port_power`, `load_power` and `power_difference` (see `numerics::statistics::steady`).
#[pyfunction]
#[pyo3(name = "steady_last_period_errors")]
#[allow(clippy::too_many_arguments)]
pub fn py_steady_last_period_errors<'py>(
    py: Python<'py>,
    candidate_times: PyReadonlyArray1<'py, f64>,
    candidate_flows: PyReadonlyArray2<'py, f64>,
    candidate_efforts: PyReadonlyArray2<'py, f64>,
    candidate_load: PyReadonlyArray1<'py, f64>,
    candidate_rate: f64,
    reference_times: PyReadonlyArray1<'py, f64>,
    reference_flows: PyReadonlyArray2<'py, f64>,
    reference_efforts: PyReadonlyArray2<'py, f64>,
    reference_load: PyReadonlyArray1<'py, f64>,
    reference_rate: f64,
    candidate_window: (f64, f64),
    reference_window: (f64, f64),
    period: f64,
    harmonic: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let c = leg(
        "candidate",
        &candidate_times,
        &candidate_flows,
        &candidate_efforts,
        &candidate_load,
    )?;
    let r = leg(
        "reference",
        &reference_times,
        &reference_flows,
        &reference_efforts,
        &reference_load,
    )?;
    if c.ports != r.ports {
        return Err(PyValueError::new_err(format!(
            "the candidate has {} ports and the reference {}",
            c.ports, r.ports
        )));
    }
    let e = last_period_errors(
        &c.record(candidate_rate),
        &r.record(reference_rate),
        c.ports,
        candidate_window,
        reference_window,
        period,
        harmonic,
    )
    .map_err(|e| refuse(&e))?;
    let out = PyDict::new(py);
    out.set_item("flow", e.flow)?;
    out.set_item("load", e.load)?;
    out.set_item("flow_harmonic", e.flow_harmonic)?;
    out.set_item("port_power", e.port_power)?;
    out.set_item("load_power", e.load_power)?;
    out.set_item("power_difference", e.power_difference)?;
    Ok(out)
}

/// `reference_snap_torques(x, step, offset)` -> each `x` on its nearest rung of `offset + i * step`,
/// ties to the even rung.
#[pyfunction]
pub fn reference_snap_torques<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    step: f64,
    offset: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ladder = Ladder { step, offset };
    let x = x.as_array();
    Ok(x.iter()
        .map(|&t| ladder.snap(t))
        .collect::<Vec<_>>()
        .into_pyarray(py))
}

/// `reference_reconcile(a, b, step, offset, tolerance)` -> `(keep_a, keep_b)` over `n x 3` rows
/// `[key, x, value]`: a row is dropped when it exceeds the other run's cell median by `tolerance`.
#[pyfunction]
pub fn reference_reconcile<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
    step: f64,
    offset: f64,
    tolerance: f64,
) -> PyResult<(Mask<'py>, Mask<'py>)> {
    let (a, b) = (rows::<3>(&a)?, rows::<3>(&b)?);
    let ladder = Ladder { step, offset };
    let (a, b) = py.detach(|| reconcile(&a, &b, ladder, tolerance));
    Ok((a.into_pyarray(py), b.into_pyarray(py)))
}

/// `reference_local_spikes(rows, key_atol, half_window, threshold, multiplicative)` -> the spike mask
/// over `n x 3` rows `[key, x, value]`; `threshold` is a factor when `multiplicative`, else absolute.
#[pyfunction]
pub fn reference_local_spikes<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    key_atol: f64,
    half_window: usize,
    threshold: f64,
    multiplicative: bool,
) -> PyResult<Mask<'py>> {
    let data = rows::<3>(&data)?;
    let deviation = if multiplicative {
        Deviation::Factor(threshold)
    } else {
        Deviation::Absolute(threshold)
    };
    Ok(py
        .detach(|| local_spikes(&data, key_atol, half_window, deviation))
        .map_err(|e| refuse(&e))?
        .into_pyarray(py))
}

/// `reference_spatial_outliers(rows, abs_tol, k)` -> the outlier mask over `n x 3` rows `[x, y, value]`
/// against the median of each row's `k` nearest neighbors in the normalized plane.
#[pyfunction]
pub fn reference_spatial_outliers<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    abs_tol: f64,
    k: usize,
) -> PyResult<Mask<'py>> {
    let data = rows::<3>(&data)?;
    Ok(py
        .detach(|| spatial_outliers(&data, abs_tol, k))
        .map_err(|e| refuse(&e))?
        .into_pyarray(py))
}

/// `reference_grid_resample(source, columns, reference, key_atol, below_budget)` -> `(values, status)`:
/// `values` is `len(columns) x len(reference)` (NaN where unreached) and `status` one
/// `(miss_reason | None, extrapolated)` per reference row, the reason one of `speed_not_solved`,
/// `below_source_range`, `above_source_range`. `source` and `reference` are `n x 2` rows `[key, x]`.
#[pyfunction]
pub fn reference_grid_resample<'py>(
    py: Python<'py>,
    source: PyReadonlyArray2<'py, f64>,
    columns: Vec<PyReadonlyArray1<'py, f64>>,
    reference: PyReadonlyArray2<'py, f64>,
    key_atol: f64,
    below_budget: f64,
) -> PyResult<Resampled<'py>> {
    let (source, reference) = (rows::<2>(&source)?, rows::<2>(&reference)?);
    let columns: Vec<Vec<f64>> = columns.iter().map(|c| c.as_array().to_vec()).collect();
    let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let (values, reach) = py
        .detach(|| resample(&source, &columns, &reference, key_atol, below_budget))
        .map_err(|e| refuse(&e))?;
    let status = reach
        .into_iter()
        .map(|r| match r {
            Reach::Solved => (None, false),
            Reach::Extrapolated => (None, true),
            Reach::KeyNotSolved => (Some("speed_not_solved"), false),
            Reach::BelowSourceRange => (Some("below_source_range"), false),
            Reach::AboveSourceRange => (Some("above_source_range"), false),
        })
        .collect();
    let values =
        PyArray2::from_vec2(py, &values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((values, status))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_settled_cycle_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(py_settled_per_cycle_drift, m)?)?;
    m.add_function(wrap_pyfunction!(py_settled_midpoint_shape, m)?)?;
    m.add_function(wrap_pyfunction!(py_settled_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(py_settled_sweep_windows, m)?)?;
    m.add_function(wrap_pyfunction!(py_steady_last_period_errors, m)?)?;
    m.add_function(wrap_pyfunction!(reference_grid_resample, m)?)?;
    m.add_function(wrap_pyfunction!(reference_snap_torques, m)?)?;
    m.add_function(wrap_pyfunction!(reference_reconcile, m)?)?;
    m.add_function(wrap_pyfunction!(reference_local_spikes, m)?)?;
    m.add_function(wrap_pyfunction!(reference_spatial_outliers, m)?)?;
    Ok(())
}
