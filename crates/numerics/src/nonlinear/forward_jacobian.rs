//! Scale-aware forward differentiation with an exact linear corner.

/// Why no Jacobian was formed.
#[derive(Debug)]
pub enum Error<E> {
    /// The input or a returned value is not admissible.
    Invalid(&'static str),
    /// The remainder itself refused.
    Callback(E),
}

/// Differentiate the supplied remainder once per coordinate, then add its
/// separately known square linear block to the top-left corner. Both matrices
/// are row-major. Calls are baseline first, then columns in state order.
///
/// # Errors
/// [`Error::Invalid`] for mismatched or non-finite input, output or derivative, or a scale at which the state does not
/// move; [`Error::Callback`] with the remainder's own refusal.
pub fn with_linear_corner<E>(
    state: &[f64],
    scale: &[f64],
    linear: &[f64],
    order: usize,
    mut remainder: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, Error<E>> {
    let n = state.len();
    let size = n
        .checked_mul(n)
        .ok_or(Error::Invalid("Jacobian shape overflows"))?;
    if n != scale.len() || order > n || order.checked_mul(order) != Some(linear.len()) {
        return Err(Error::Invalid(
            "Jacobian state, scale and exact block shapes disagree",
        ));
    }
    if state.iter().chain(linear).any(|v| !v.is_finite())
        || scale.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(Error::Invalid(
            "Jacobian needs finite state, exact block and nonnegative scales",
        ));
    }
    let mut evaluate = |point: &[f64]| {
        let value = remainder(point).map_err(Error::Callback)?;
        if value.len() != n || value.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(
                "Jacobian callback must return one finite remainder per state",
            ));
        }
        Ok(value)
    };
    let base = evaluate(state)?;
    let mut shifted = state.to_vec();
    let mut result = vec![0.0; size];
    for col in 0..n {
        let delta = f64::EPSILON.sqrt() * state[col].abs().max(scale[col]);
        shifted[col] = state[col] + delta;
        if shifted[col] == state[col] || !shifted[col].is_finite() {
            return Err(Error::Invalid(
                "no finite advancing perturbation at the declared Jacobian scale",
            ));
        }
        let value = evaluate(&shifted)?;
        shifted[col] = state[col];
        for row in 0..n {
            result[row * n + col] = (value[row] - base[row]) / delta;
        }
    }
    for i in 0..order {
        for j in 0..order {
            result[i * n + j] += linear[i * order + j];
        }
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("Jacobian has a non-finite derivative"));
    }
    Ok(result)
}
