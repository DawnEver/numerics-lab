//! Constant sparse first-order dynamics, using the engine's BDF schemes and prepared direct factor.

use crate::integrators::IntegratorState;
use crate::linear::{check_direct_residual, direct::DirectFactorization};
use crate::marching::clock::{nominal_window, start_bdf_on_grid};
use crate::sparse::{Coo, Csr};

pub struct March {
    pub times: Vec<f64>,
    /// Accepted states, row-major, excluding the incoming state.
    pub states: Vec<f64>,
    /// Physical landing times whose outgoing integration history was shifted.
    pub corrected_times: Vec<f64>,
}

/// Coarse correction of the boundary moment of a constant first-order pencil.
/// The caller supplies the coarse tangent, including its boundary treatment.
pub fn affine_cycle_shift(
    coarse: &Csr,
    mass: &Csr,
    boundary: &[f64],
    origin: &[f64],
    period: f64,
    sign: i8,
) -> Result<Vec<f64>, String> {
    if !period.is_finite()
        || period <= 0.0
        || !matches!(sign, -1 | 1)
        || boundary.len() != origin.len()
    {
        return Err("affine EEC needs a positive period, a valid sign and aligned moments".into());
    }
    let mismatch: Vec<_> = boundary
        .iter()
        .zip(origin)
        .map(|(end, start)| {
            if sign == 1 {
                (end - start) / period
            } else {
                -(end + start) / period
            }
        })
        .collect();
    let rhs = mass.matvec(&mismatch).map_err(|e| e.to_string())?;
    crate::linear::solve_linear_system(coarse, &rhs, Some("direct"), None, None)
        .map_err(|e| e.to_string())
}

#[allow(clippy::cast_possible_truncation)] // a row of a CSR matrix, whose indices are u32
fn implicit_operator(stiffness: &Csr, mass: &Csr, rate_weight: f64) -> Result<Csr, String> {
    let n = stiffness.shape().0;
    let mut coo = Coo::with_capacity(n, n, stiffness.nnz() + mass.nnz());
    for (matrix, weight) in [(stiffness, 1.0), (mass, rate_weight)] {
        for (row, bounds) in matrix.indptr().windows(2).enumerate() {
            for i in bounds[0] as usize..bounds[1] as usize {
                let weighted = weight * matrix.values()[i];
                if !weighted.is_finite() {
                    return Err("affine BDF operator contains a non-finite coefficient".into());
                }
                coo.push_unchecked(row as u32, matrix.indices()[i], weighted);
            }
        }
    }
    coo.to_csr().map_err(|error| error.to_string())
}

/// March `K u + M u_dot = load` on the nominal BDF clock.
/// Steps with the same derivative weight share a factor; a change in weight
/// (bootstrap or shortened endpoint) refactors the same symbolic pattern.
pub fn march_bdf(
    stiffness: &Csr,
    mass: &Csr,
    load: &[f64],
    initial: Vec<f64>,
    [start, end, dt]: [f64; 3],
    integrator: &str,
) -> Result<March, String> {
    let (times, widths) = nominal_window(start, start, end, dt)?;
    march_bdf_on_grid(
        stiffness,
        mass,
        initial,
        &times,
        &widths,
        integrator,
        None,
        None,
        |_, rhs| {
            if load.len() != rhs.len() {
                return Err("affine BDF load does not match the state".into());
            }
            rhs.copy_from_slice(load);
            Ok(())
        },
        None::<fn(&IntegratorState, f64, &[f64], f64) -> Result<(), String>>,
    )
}

/// March a fixed sparse pencil with a time-dependent load. A driver supplies
/// the accepted clock once; the callback receives the exact accepted rate
/// and certified equation residual, never a derivative reconstructed later.
#[allow(clippy::too_many_arguments)]
pub fn march_bdf_on_grid(
    stiffness: &Csr,
    mass: &Csr,
    initial: Vec<f64>,
    times: &[f64],
    widths: &[f64],
    integrator: &str,
    previous: Option<(Vec<f64>, f64)>,
    correction: Option<(f64, i8, f64)>,
    mut load_at: impl FnMut(f64, &mut [f64]) -> Result<(), String>,
    mut accepted_step: Option<impl FnMut(&IntegratorState, f64, &[f64], f64) -> Result<(), String>>,
) -> Result<March, String> {
    let n = initial.len();
    if n == 0 || stiffness.shape() != (n, n) || mass.shape() != (n, n) {
        return Err("affine BDF requires matching square operators, load and initial state".into());
    }
    let resumed = previous.is_some();
    let (scheme, mut state) = start_bdf_on_grid(integrator, initial, times, widths, previous)?;
    let mut cycle = if let Some((period, sign, dt)) = correction {
        if resumed
            || !period.is_finite()
            || period <= 0.0
            || !matches!(sign, -1 | 1)
            || !dt.is_finite()
            || dt <= 0.0
            || times[0] + period <= times[0]
        {
            return Err("affine EEC needs a fresh clock, positive period and valid sign".into());
        }
        if integrator == "bdf2" {
            let ticks = period / dt;
            let count = (times[times.len() - 1] - times[0]) / dt;
            if !ticks.is_finite()
                || !count.is_finite()
                || ticks < 1.0
                || (ticks - ticks.round()).abs() > 1e-9
                || (count - count.round()).abs() > 1e-9
            {
                return Err("EEC requires a uniform BDF2 grid and aligned endpoints".into());
            }
        }
        let coarse = if sign < 0 {
            implicit_operator(stiffness, mass, 2.0 / period)?
        } else {
            stiffness.clone()
        };
        Some((
            period,
            sign,
            1usize,
            state.us.last().expect("BDF has an initial state").clone(),
            coarse,
        ))
    } else {
        None
    };
    let mut prepared: Option<(f64, Csr, DirectFactorization)> = None;
    let mut accepted = Vec::new();
    let mut corrected_times = Vec::new();
    let mut load = vec![0.0; n];
    let mut derivative = if accepted_step.is_some() {
        vec![0.0; n]
    } else {
        Vec::new()
    };
    for (&time, &width) in times[1..].iter().zip(widths) {
        let form = scheme
            .prepare(&state, width, time)
            .map_err(|error| error.to_string())?;
        let rate = form.weights.alpha1.re;
        if prepared.as_ref().is_none_or(|(held, _, _)| *held != rate) {
            let operator = implicit_operator(stiffness, mass, rate)?;
            let mut factor = match prepared.take() {
                Some((_, _, factor)) => factor,
                None => DirectFactorization::new(&operator)
                    .map_err(|error| format!("affine BDF analysis: {error:?}"))?,
            };
            factor
                .refactor(&operator)
                .map_err(|error| format!("affine BDF factorization: {error:?}"))?;
            prepared = Some((rate, operator, factor));
        }
        let (_, operator, factor) = prepared
            .as_ref()
            .expect("implicit factor prepared before solve");
        let history = mass
            .matvec(&form.h_dot)
            .map_err(|error| error.to_string())?;
        load_at(time, &mut load)?;
        if load.iter().any(|x| !x.is_finite()) {
            return Err("affine BDF requires a finite load at each step".into());
        }
        let rhs: Vec<_> = load
            .iter()
            .zip(history)
            .map(|(load, prior)| load - prior)
            .collect();
        let mut next = rhs.clone();
        factor
            .solve_in_place(&mut next, 1)
            .map_err(|error| format!("affine BDF back-substitution: {error:?}"))?;
        if next.iter().any(|x| !x.is_finite()) {
            return Err("affine BDF returned a non-finite state".into());
        }
        check_direct_residual(operator, &rhs, &next)
            .map_err(|error| format!("affine BDF at t={time}: {error}"))?;
        let observed_residual = if accepted_step.is_some() {
            for ((out, &u), &h) in derivative.iter_mut().zip(&next).zip(&form.h_dot) {
                *out = rate * u + h;
            }
            let force = stiffness.matvec(&next).map_err(|e| e.to_string())?;
            let storage = mass.matvec(&derivative).map_err(|e| e.to_string())?;
            let residual = force
                .iter()
                .zip(storage)
                .zip(&load)
                .fold(0.0_f64, |norm, ((k, m), f)| norm.hypot(k + m - f));
            if !residual.is_finite() || derivative.iter().any(|x| !x.is_finite()) {
                return Err(
                    "affine BDF accepted state has a non-finite physical rate or residual".into(),
                );
            }
            Some(residual)
        } else {
            None
        };
        accepted.extend(&next);
        if integrator == "bdf2" && state.us.len() == 1 {
            if let Some((_, _, _, moment, _)) = &mut cycle {
                for ((m, &a), &b) in moment.iter_mut().zip(&state.us[0]).zip(&next) {
                    *m = 0.5 * (a + b);
                }
            }
        }
        state = scheme
            .advance(&state, next, width, time)
            .map_err(|error| error.to_string())?;
        if let (Some(report), Some(residual)) = (&mut accepted_step, observed_residual) {
            report(&state, width, &derivative, residual)?;
        }
        if let Some((period, sign, tick, moment, coarse)) = &mut cycle {
            #[allow(clippy::cast_precision_loss)] // a cycle count far below 2^52
            let edge = times[0] + *tick as f64 * *period;
            let tolerance = *period * 1e-12;
            if (time - edge).abs() <= tolerance {
                let last = state.us.last().expect("accepted state");
                let boundary: Vec<_> = if let [old, _] = state.us.as_slice() {
                    last.iter()
                        .zip(old)
                        .map(|(new, old)| 1.5 * new - 0.5 * old)
                        .collect()
                } else {
                    last.clone()
                };
                let shift = affine_cycle_shift(coarse, mass, &boundary, moment, *period, *sign)?;
                for row in &mut state.us {
                    for (u, d) in row.iter_mut().zip(&shift) {
                        *u += d;
                    }
                }
                *moment = boundary.iter().zip(&shift).map(|(u, d)| u + d).collect();
                corrected_times.push(time);
                *tick += 1;
            } else if time > edge {
                return Err("TP-EEC requires step times at every correction period".into());
            }
        }
    }
    Ok(March {
        times: times[1..].to_vec(),
        states: accepted,
        corrected_times,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varying_load_and_accepted_rate_use_the_same_shortened_grid() {
        let scalar = |a| {
            Coo::from_triplets(1, 1, vec![0], vec![0], vec![a])
                .unwrap()
                .to_csr()
                .unwrap()
        };
        let variable_load = |t: f64| 4.0 * t + 2.0;
        for scheme in ["bdf1", "bdf2"] {
            let mut observations = Vec::new();
            let result = march_bdf_on_grid(
                &scalar(4.0),
                &scalar(2.0),
                vec![0.0],
                &[0.0, 0.1, 0.2, 0.25],
                &[0.1, 0.1, 0.05],
                scheme,
                None,
                None,
                |time, load| {
                    load[0] = variable_load(time);
                    Ok(())
                },
                Some(|state: &IntegratorState, _, rate: &[f64], residual| {
                    observations.push((state.t, state.us.last().unwrap()[0], rate[0], residual));
                    Ok(())
                }),
            )
            .unwrap();
            assert_eq!(observations.len(), 3);
            for ((time, state, rate, residual), accepted) in
                observations.into_iter().zip(result.states)
            {
                assert_eq!(state, accepted);
                assert!((state - time).abs() < 1e-14);
                assert!((rate - 1.0).abs() < 1e-13);
                assert!(residual < 1e-13);
            }
        }
    }

    #[test]
    fn a_decay_and_algebraic_pin_land_through_a_short_final_interval() {
        let stiffness = Coo::from_triplets(2, 2, vec![0, 1], vec![0, 1], vec![4., 1.])
            .unwrap()
            .to_csr()
            .unwrap();
        let mass = Coo::from_triplets(2, 2, vec![0], vec![0], vec![2.])
            .unwrap()
            .to_csr()
            .unwrap();
        let result = march_bdf(
            &stiffness,
            &mass,
            &[8., 0.3],
            vec![3., 7.],
            [0., 0.25, 0.1],
            "bdf1",
        )
        .unwrap();
        assert_eq!(result.times, [0.1, 0.2, 0.25]);
        let mut gain = 1.0;
        for (width, row) in [0.1, 0.1, 0.05]
            .into_iter()
            .zip(result.states.chunks_exact(2))
        {
            gain /= 1.0 + width * 2.0;
            assert!((row[0] - 2.0 - gain).abs() < 1e-14);
            assert_eq!(row[1], 0.3);
        }
    }

    #[test]
    fn bdf2_replays_the_quadratic_derivative_at_the_actual_endpoint() {
        let scalar = |a| {
            Coo::from_triplets(1, 1, vec![0], vec![0], vec![a])
                .unwrap()
                .to_csr()
                .unwrap()
        };
        let result = march_bdf(
            &scalar(4.),
            &scalar(2.),
            &[8.],
            vec![3.],
            [0., 0.25, 0.1],
            "bdf2",
        )
        .unwrap();
        assert_eq!(result.times, [0.1, 0.2, 0.25]);
        let first = (8. + 2. * 3. / 0.1) / (4. + 2. / 0.1);
        assert!((result.states[0] - first).abs() < 1e-14);
        let (mut older, mut previous) = (3., first);
        for (h, actual) in [0.1, 0.05].into_iter().zip(&result.states[1..]) {
            let k = 0.1;
            let rate_next = 1. / h + 1. / (h + k);
            let rate_prev = -(h + k) / (h * k);
            let rate_older = h / (k * (h + k));
            let expected =
                (8. - 2. * (rate_prev * previous + rate_older * older)) / (4. + 2. * rate_next);
            assert!((actual - expected).abs() < 1e-14);
            (older, previous) = (previous, expected);
        }
    }
}
