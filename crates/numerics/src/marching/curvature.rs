//! Curvature control for a BDF trajectory; equation and commit stay with the caller.

use crate::marching::clock::instant_roundoff;

pub struct CurvatureControl {
    proposal: f64,
    minimum: f64,
    maximum: f64,
    atol: f64,
}

pub enum CurvatureDecision {
    Retry,
    /// No smaller trial is requested; the equation's convergence gate still holds.
    Resolve {
        indicator_unmet: bool,
    },
}

impl CurvatureControl {
    pub fn new(dt: f64, on_lattice: bool, atol: f64) -> Result<Self, &'static str> {
        let minimum = if on_lattice { dt } else { dt / 1000.0 };
        let maximum = dt * 1000.0;
        if minimum <= 0.0 || !minimum.is_finite() || !maximum.is_finite() || maximum < minimum {
            return Err("adaptive step bounds must be positive and finite");
        }
        if atol <= 0.0 || !atol.is_finite() {
            return Err("adaptive curvature tolerance must be positive and finite");
        }
        Ok(Self {
            proposal: dt,
            minimum,
            maximum,
            atol,
        })
    }

    pub fn proposal(&self, remaining: f64) -> f64 {
        self.proposal.min(remaining)
    }

    /// An unconstrained adaptive cell, with an exactly authored stop label.
    pub fn continuous_cell(&self, from: f64, stop: f64) -> Result<(f64, f64), &'static str> {
        let remaining = stop - from;
        let proposal = self.proposal(remaining);
        let to = if proposal == remaining {
            stop
        } else {
            from + proposal
        };
        let width = to - from;
        if !width.is_finite() || width <= 0.0 || to > stop {
            return Err("adaptive step cannot make representable clock progress");
        }
        Ok((to, width))
    }

    pub fn next_proposal(&self) -> f64 {
        self.proposal
    }

    /// Accepted discontinuities invalidate the preceding curvature forecast.
    pub fn reset_at_discontinuity(&mut self) {
        self.proposal = self.minimum;
    }

    pub fn restore_proposal(&mut self, proposal: f64) -> Result<(), &'static str> {
        if !proposal.is_finite() || proposal <= 0.0 || proposal > self.maximum {
            return Err("adaptive checkpoint proposal is outside the controller's bounds");
        }
        self.proposal = proposal;
        Ok(())
    }

    pub fn assess(
        &mut self,
        (time, dt): (f64, f64),
        previous: Option<(f64, &[f64], &[f64])>,
        candidate: &[f64],
        converged: bool,
    ) -> CurvatureDecision {
        let error = previous.map_or(0.0, |(h, old, last)| {
            let ratio = dt / h;
            candidate
                .iter()
                .zip(last)
                .zip(old)
                .map(|((&probe, &u), &old)| {
                    let d = probe - (u + (u - old) * ratio);
                    d * d
                })
                .sum::<f64>()
                .sqrt()
                .max(1e-300)
        });
        let indicator_unmet = error > self.atol;
        // Subtracting absolute clock labels can round the same floor width a few ulps upward.
        if dt > self.minimum + instant_roundoff(time, time) && (!converged || indicator_unmet) {
            self.proposal = (dt / 2.0).max(self.minimum);
            return CurvatureDecision::Retry;
        }
        self.proposal = if error == 0.0 {
            dt
        } else {
            (dt * (1.2 * (self.atol / error).sqrt()).min(2.0)).clamp(self.minimum, self.maximum)
        };
        CurvatureDecision::Resolve { indicator_unmet }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejection_halves_the_proposal_and_the_representable_floor_reports_unmet_curvature() {
        let mut control = CurvatureControl::new(1.0, false, 0.1).unwrap();
        let previous = Some((1.0, [0.0].as_slice(), [0.0].as_slice()));
        assert!(matches!(
            control.assess((2.0, 1.0), previous, &[1.0], true),
            CurvatureDecision::Retry
        ));
        assert_eq!(control.proposal(10.0), 0.5);
        assert!(matches!(
            control.assess((1.0, 0.001), previous, &[1.0], true),
            CurvatureDecision::Resolve {
                indicator_unmet: true
            }
        ));
    }

    #[test]
    fn an_exactly_extrapolated_linear_trajectory_doubles_the_proposal() {
        // u(t) = t: the secant forecast is exact, so the indicator sits at its floor and the
        // growth factor saturates at 2.
        let mut control = CurvatureControl::new(1.0, false, 0.1).unwrap();
        let previous = Some((1.0, [0.0].as_slice(), [1.0].as_slice()));
        assert!(matches!(
            control.assess((2.0, 1.0), previous, &[2.0], true),
            CurvatureDecision::Resolve {
                indicator_unmet: false
            }
        ));
        assert_eq!(control.next_proposal(), 2.0);
        control.reset_at_discontinuity();
        assert_eq!(control.next_proposal(), 1e-3);
        assert_eq!(control.continuous_cell(0.0, 0.25).unwrap().0, 1e-3);
    }
}
