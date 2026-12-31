//! A nonlinear right-state projection at unchanged finite storage.

use crate::linear::{direct::DirectFactorization, solve_direct};
use crate::sparse::{Coo, Csr, SparseError};

use super::{
    AssembledState, IterationStrategy, NewtonLineSearchStrategy, NonlinearError, NonlinearSystem,
    SolveOptions, StateOf,
};

/// Fixed row authority supplied by the equation.
pub struct StorageRows {
    /// Left-null rows of the storage derivative, also projecting the algebraic residual.
    pub algebraic_rows: Csr,
    /// Independent storage output rows in caller order.
    pub stored_rows: Vec<usize>,
}

/// Actual nonlinear storage and residual, and their Jacobians at a single state.
pub struct StorageEvaluation {
    pub storage: Vec<f64>,
    pub storage_jacobian: Csr,
    pub residual: Vec<f64>,
    pub residual_jacobian: Csr,
}

/// Iteration budget and state-consistency tolerance for the right-state solve.
#[derive(Clone, Copy)]
pub struct RightStateOptions {
    pub max_iterations: usize,
    pub tolerance: f64,
}

fn equation(reason: impl Into<String>) -> NonlinearError {
    NonlinearError::Equation(reason.into())
}

#[allow(clippy::needless_pass_by_value)] // a `map_err` adapter receives the error by value
fn sparse(reason: SparseError) -> NonlinearError {
    equation(reason.to_string())
}

fn finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn row(matrix: &Csr, index: usize) -> impl Iterator<Item = (u32, f64)> + '_ {
    let indptr = matrix.indptr();
    (indptr[index] as usize..indptr[index + 1] as usize)
        .map(|entry| (matrix.indices()[entry], matrix.values()[entry]))
}

fn stamp(
    target: &mut Coo,
    destination: u32,
    matrix: &Csr,
    source: usize,
    scale: f64,
) -> Result<(), NonlinearError> {
    for (column, value) in row(matrix, source) {
        target
            .push(destination, column, scale * value)
            .map_err(sparse)?;
    }
    Ok(())
}

fn stamp_projected(
    target: &mut Coo,
    offset: u32,
    projector: &Csr,
    matrix: &Csr,
) -> Result<(), NonlinearError> {
    for (destination, source) in (offset..).zip(0..projector.shape().0) {
        for (index, weight) in row(projector, source) {
            stamp(target, destination, matrix, index as usize, weight)?;
        }
    }
    Ok(())
}

fn validate_rows(
    seed: &[f64],
    rows: &StorageRows,
    options: &RightStateOptions,
) -> Result<(), NonlinearError> {
    let n = seed.len();
    let stored = rows.stored_rows.len();
    if n == 0
        || u32::try_from(n).is_err()
        || stored > n
        || rows.algebraic_rows.shape() != (n - stored, n)
        || !finite(seed)
        || !finite(rows.algebraic_rows.values())
    {
        return Err(equation(
            "finite-storage state and declared rows have invalid shapes or values",
        ));
    }
    let mut selected = vec![false; n];
    for &index in &rows.stored_rows {
        let covered = selected
            .get_mut(index)
            .ok_or_else(|| equation("stored row is out of range"))?;
        if std::mem::replace(covered, true) {
            return Err(equation("stored rows contain a duplicate"));
        }
    }
    if options.max_iterations == 0
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.0
        || !(options.tolerance * 100.0).is_finite()
    {
        return Err(equation(
            "finite-storage projection needs a positive budget and finite tolerance",
        ));
    }
    Ok(())
}

fn validate_evaluation(evaluation: &StorageEvaluation, n: usize) -> Result<(), NonlinearError> {
    if evaluation.storage.len() != n
        || evaluation.residual.len() != n
        || evaluation.storage_jacobian.shape() != (n, n)
        || evaluation.residual_jacobian.shape() != (n, n)
        || !finite(&evaluation.storage)
        || !finite(&evaluation.residual)
        || !finite(evaluation.storage_jacobian.values())
        || !finite(evaluation.residual_jacobian.values())
    {
        return Err(equation("invalid finite-storage values or Jacobian shapes"));
    }
    Ok(())
}

fn check_left_nullspace(
    rows: &Csr,
    storage_tangent: &Csr,
    tolerance: f64,
) -> Result<(), NonlinearError> {
    // Coordinate units can vary independently. A large derivative in one
    // column must not suppress a nonzero nullspace product in another.
    let mut column_scales = vec![0.0_f64; storage_tangent.shape().1];
    for (&column, &value) in storage_tangent
        .indices()
        .iter()
        .zip(storage_tangent.values())
    {
        let scale = &mut column_scales[column as usize];
        *scale = scale.max(value.abs());
    }
    let row_count = rows.shape().0;
    let mut projected = Coo::new(row_count, storage_tangent.shape().1);
    for (destination, source) in (0_u32..).zip(0..row_count) {
        // The units of one algebraic row must not change the certificate of another.
        let row_scale = row(rows, source)
            .map(|(_, weight)| weight.abs())
            .fold(0.0, f64::max);
        if row_scale == 0.0 {
            continue; // Final rate-authority checking still refuses a singular projection.
        }
        for (index, weight) in row(rows, source) {
            let normalized = weight / row_scale;
            for (column, value) in row(storage_tangent, index as usize) {
                let scale = column_scales[column as usize];
                if scale != 0.0 {
                    projected
                        .push(destination, column, normalized * (value / scale))
                        .map_err(sparse)?;
                }
            }
        }
    }
    let product = projected.to_csr().map_err(sparse)?;
    for index in 0..row_count {
        if row(&product, index).any(|(_, value)| !value.is_finite() || value.abs() > tolerance) {
            return Err(equation(format!(
                "declared left nullspace row {index} does not annihilate the storage Jacobian"
            )));
        }
    }
    Ok(())
}

struct Projection<'a, F> {
    seed: &'a [f64],
    rows: &'a StorageRows,
    target: Vec<f64>,
    first: Option<StorageEvaluation>,
    evaluate: F,
    tolerance: f64,
}

struct Balances {
    equations: Vec<f64>,
    storage_change: Vec<f64>,
}

impl<F: FnMut(&[f64]) -> StorageEvaluation> NonlinearSystem for Projection<'_, F> {
    type Matrix = Csr;
    type Payload = Balances;

    fn initial_guess(&self) -> Vec<f64> {
        self.seed.to_vec()
    }

    fn assemble(&mut self, x: &[f64]) -> Result<StateOf<Self>, NonlinearError> {
        let n = self.seed.len();
        let evaluation = self.first.take().unwrap_or_else(|| (self.evaluate)(x));
        validate_evaluation(&evaluation, n)?;
        check_left_nullspace(
            &self.rows.algebraic_rows,
            &evaluation.storage_jacobian,
            self.tolerance,
        )?;

        let mut tangent = Coo::new(n, n);
        let storage_change: Vec<_> = evaluation
            .storage
            .iter()
            .zip(&self.target)
            .map(|(new, old)| new - old)
            .collect();
        let mut equations = Vec::with_capacity(n);
        for (destination, &source) in (0_u32..).zip(&self.rows.stored_rows) {
            equations.push(storage_change[source]);
            stamp(
                &mut tangent,
                destination,
                &evaluation.storage_jacobian,
                source,
                1.0,
            )?;
        }
        equations.extend(
            self.rows
                .algebraic_rows
                .matvec(&evaluation.residual)
                .map_err(sparse)?,
        );
        let offset = u32::try_from(self.rows.stored_rows.len())
            .map_err(|_| equation("too many stored rows"))?;
        stamp_projected(
            &mut tangent,
            offset,
            &self.rows.algebraic_rows,
            &evaluation.residual_jacobian,
        )?;
        let tangent = tangent.to_csr().map_err(sparse)?;
        if !finite(&storage_change) || !finite(&equations) || !finite(tangent.values()) {
            return Err(equation("nonfinite finite-storage projection equations"));
        }
        Ok(AssembledState {
            system_matrix: Some(tangent),
            total_energy: max_abs(&equations),
            state_change: 0.0,
            payload: Some(Balances {
                equations,
                storage_change,
            }),
        })
    }

    fn solve_linear(&mut self, _state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        Err(equation(
            "finite-storage projection needs its Newton tangent",
        ))
    }

    fn residual(&mut self, _x: &[f64], state: &StateOf<Self>) -> Result<Vec<f64>, NonlinearError> {
        state
            .payload
            .as_ref()
            .map(|balances| balances.equations.clone())
            .ok_or_else(|| equation("missing assembled finite-storage equations"))
    }

    fn tangent(
        &mut self,
        _x: &[f64],
        state: &StateOf<Self>,
    ) -> Result<Option<Csr>, NonlinearError> {
        Ok(state.system_matrix.clone())
    }

    fn solve_system(&mut self, matrix: &Csr, rhs: &[f64]) -> Result<Vec<f64>, NonlinearError> {
        solve_direct(matrix, rhs)
            .map_err(|cause| equation(format!("finite-storage rate authority: {cause}")))
    }
}

/// Project the seed to an algebraically consistent right state without changing any actual storage.
///
/// # Errors
/// Refuses invalid equations, a failed left-nullspace claim, nonconvergence, or a right state
/// at which the caller's storage and algebraic rows do not provide rate authority.
pub fn right_state(
    seed: &[f64],
    rows: &StorageRows,
    options: RightStateOptions,
    mut evaluate: impl FnMut(&[f64]) -> StorageEvaluation,
) -> Result<Vec<f64>, NonlinearError> {
    validate_rows(seed, rows, &options)?;
    let first = evaluate(seed);
    validate_evaluation(&first, seed.len())?;
    let mut system = Projection {
        seed,
        rows,
        target: first.storage.clone(),
        first: Some(first),
        evaluate,
        tolerance: options.tolerance,
    };
    let result = NewtonLineSearchStrategy::default().solve(
        &mut system,
        &SolveOptions {
            max_iter: options.max_iterations,
            rtol_energy_pct: 100.0 * options.tolerance,
            seed: None,
            ..SolveOptions::default()
        },
    )?;
    let final_state = result
        .state
        .ok_or_else(|| equation("missing final finite-storage state"))?;
    let balances = final_state
        .payload
        .ok_or_else(|| equation("missing final finite-storage balances"))?;
    if max_abs(&balances.equations) > options.tolerance
        || max_abs(&balances.storage_change) > options.tolerance
    {
        return Err(equation(
            "no right state met the algebraic and finite-storage constraints",
        ));
    }
    let tangent = final_state
        .system_matrix
        .ok_or_else(|| equation("missing final finite-storage rate authority"))?;
    // The shared Newton solver may accept a zero-residual seed without a solve.
    // The endpoint still needs an actual nonsingular rate operator.
    let authority_error = |cause| equation(format!("finite-storage rate authority: {cause}"));
    let mut factor = DirectFactorization::new(&tangent).map_err(authority_error)?;
    factor.refactor(&tangent).map_err(authority_error)?;
    Ok(result.x)
}
