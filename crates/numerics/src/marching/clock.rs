//! Floating clock labels and their arithmetic resolution.

#![allow(clippy::cast_precision_loss)] // tick counts are bounded by 2^52 before they become labels

use crate::integrators::{Bdf1, Bdf2, IntegratorState, TimeIntegrator};

/// Admit a caller's landed grid and restore the BDF integrator's history.
/// Widths are independent of the clock labels so nominal widths need not be
/// recomputed by subtracting separately rounded instants.
pub fn start_bdf_on_grid(
    integrator: &str,
    initial: Vec<f64>,
    times: &[f64],
    widths: &[f64],
    previous: Option<(Vec<f64>, f64)>,
) -> Result<(&'static dyn TimeIntegrator, IntegratorState), String> {
    let scheme: &dyn TimeIntegrator = match integrator {
        "bdf1" => &Bdf1,
        "bdf2" => &Bdf2,
        _ => return Err("first-order march needs BDF1 or BDF2".into()),
    };
    if initial.is_empty() || initial.iter().any(|x| !x.is_finite()) {
        return Err("BDF requires a nonempty finite initial state".into());
    }
    if widths.is_empty()
        || times.len().checked_sub(1) != Some(widths.len())
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|t| t[1] <= t[0])
        || widths.iter().any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(
            "BDF clock needs finite increasing times and matching positive step widths".into(),
        );
    }
    let state = if let Some((older, width)) = previous {
        if integrator != "bdf2"
            || older.len() != initial.len()
            || older.iter().any(|u| !u.is_finite())
            || !width.is_finite()
            || width <= 0.0
        {
            return Err(
                "BDF restart needs a finite older BDF2 state and a positive landed step width"
                    .into(),
            );
        }
        IntegratorState {
            us: vec![older, initial],
            t: times[0],
            v: None,
            a: None,
            steps: vec![width],
        }
    } else {
        scheme
            .start(initial, times[0], None, None)
            .map_err(|error| error.to_string())?
    };
    Ok((scheme, state))
}

/// Spacing between finite clock labels, independent of the sign of the clock.
pub fn spacing(time: f64) -> f64 {
    let magnitude = time.abs();
    let bits = magnitude.to_bits();
    if magnitude == f64::MAX {
        magnitude - f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1) - magnitude
    }
}

/// Four ULPs, the temporal engine's bound for identifying only arithmetic roundoff.
pub fn instant_roundoff(a: f64, b: f64) -> f64 {
    4.0 * spacing(a).max(spacing(b))
}

/// The endpoints are the same instant at floating clock resolution.
pub fn same_instant(a: f64, b: f64) -> bool {
    (a - b).abs() <= instant_roundoff(a, b)
}

/// The nominal fixed grid keeps its declared spacing even when its labels round separately.
pub fn nominal_cell(anchor: f64, index: usize, dt: f64, from: f64, end: f64) -> (f64, f64) {
    let k = index as f64;
    let target = anchor + (k + 1.0) * dt;
    let spacing = if anchor + k * dt == from {
        dt
    } else {
        target - from
    };
    if same_instant(target, end) {
        (end, spacing)
    } else if target > end {
        (end, end - from)
    } else {
        (target, spacing)
    }
}

pub fn nominal_end_tolerance(start: f64, end: f64) -> f64 {
    (1e-12 * (end - start)).max(instant_roundoff(end, end))
}

/// Recover the parent's nominal cursor without re-anchoring at the resumed time.
pub fn nominal_cursor(anchor: f64, time: f64, dt: f64) -> Result<usize, &'static str> {
    let ticks = (time - anchor) / dt;
    if !ticks.is_finite() || ticks < 0.0 || ticks >= (1_u64 << 52) as f64 {
        return Err("checkpoint nominal grid anchor is outside the representable time lattice");
    }
    let nearest = ticks.round();
    let index = if anchor + nearest * dt > time {
        nearest - 1.0
    } else {
        nearest
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(index as usize)
}

/// Issue time labels and numerical widths for a fixed unbroken window.
/// A breakpoint/locator controller must issue its own accepted cells.
pub fn nominal_window(
    anchor: f64,
    start: f64,
    end: f64,
    dt: f64,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if !start.is_finite() || !end.is_finite() || !dt.is_finite() || end <= start || dt <= 0.0 {
        return Err("a nominal BDF window needs finite increasing times and positive dt");
    }
    let mut times = vec![start];
    let mut widths = Vec::new();
    let end_tol = nominal_end_tolerance(start, end);
    let mut from = start;
    let mut index = nominal_cursor(anchor, start, dt)?;
    while from < end - end_tol {
        let (target, width) = nominal_cell(anchor, index, dt, from, end);
        if target <= from || !width.is_finite() || width <= 0.0 {
            return Err("the nominal BDF window cannot make representable clock progress");
        }
        widths.push(width);
        times.push(target);
        from = target;
        index += 1;
    }
    Ok((times, widths))
}

/// Insert exact physical deadlines into a nominal window, without starting
/// a new lattice. Unsplit cells keep their declared width; split cells use
/// the differences of the actual one-sided labels.
pub fn nominal_window_with_deadlines(
    anchor: f64,
    start: f64,
    end: f64,
    dt: f64,
    deadlines: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let (times, widths) = nominal_window(anchor, start, end, dt)?;
    if deadlines.is_empty() {
        return Ok((times, widths));
    }
    if deadlines.iter().any(|t| !t.is_finite()) || deadlines.windows(2).any(|w| w[0] >= w[1]) {
        return Err("exact clock deadlines need finite strictly increasing labels");
    }
    let mut edges = deadlines
        .iter()
        .copied()
        .filter(|&t| start <= t && t <= end)
        .peekable();
    for edge in edges.clone() {
        let cursor = nominal_cursor(anchor, edge, dt)? as f64;
        for index in [cursor, cursor + 1.0] {
            let nominal = anchor + index * dt;
            if edge != nominal && same_instant(edge, nominal) {
                return Err("exact source edge is too close to a distinct nominal clock label");
            }
        }
    }
    let mut issued = vec![start];
    let mut spacings = Vec::new();
    for (pair, spacing) in times.windows(2).zip(widths) {
        let [mut from, to] = [pair[0], pair[1]];
        while edges.next_if(|&edge| edge <= from).is_some() {}
        while let Some(edge) = edges.next_if(|&edge| edge < to) {
            if same_instant(edge, from) || same_instant(edge, to) {
                return Err("exact source edge cannot split this representable clock cell");
            }
            spacings.push(edge - from);
            issued.push(edge);
            from = edge;
        }
        issued.push(to);
        spacings.push(if from == pair[0] { spacing } else { to - from });
    }
    if edges.any(|edge| Some(edge) != issued.last().copied()) {
        return Err("exact source edge is outside the representable nominal window");
    }
    Ok((issued, spacings))
}

/// Motion time labels are origin plus an integer number of the declared quantum.
/// Numerical widths are issued from tick counts, never by subtracting displayed labels.
#[derive(Clone, Copy)]
pub struct MotionTimeGrid {
    origin: f64,
    quantum: f64,
}

impl MotionTimeGrid {
    pub fn new(origin: f64, quantum: f64) -> Result<Self, &'static str> {
        if !origin.is_finite() || !quantum.is_finite() || quantum <= 0.0 {
            return Err("motion time grid needs a finite origin and positive quantum");
        }
        let grid = Self { origin, quantum };
        grid.tick_at(origin)?;
        Ok(grid)
    }

    fn label(self, tick: f64) -> f64 {
        self.origin + tick * self.quantum
    }

    fn tick_at(self, time: f64) -> Result<f64, &'static str> {
        let index = ((time - self.origin) / self.quantum).round();
        if index.abs() < (1_u64 << 53) as f64
            && self.quantum >= spacing(time)
            && self.label(index) == time
            && self.label(index - 1.0) < time
            && time < self.label(index + 1.0)
        {
            Ok(index)
        } else {
            Err("adaptive time lattice requires aligned and representable times")
        }
    }

    pub fn validate_instant(self, time: f64) -> Result<(), &'static str> {
        self.tick_at(time).map(|_| ())
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn tick(self, time: f64) -> Result<i64, &'static str> {
        self.tick_at(time).map(|tick| tick as i64)
    }

    pub fn span(self, from: f64, to: f64) -> Result<f64, &'static str> {
        let width = (self.tick_at(to)? - self.tick_at(from)?) * self.quantum;
        if width > 0.0 && width.is_finite() {
            Ok(width)
        } else {
            Err("motion lattice span must advance the clock")
        }
    }

    pub fn previous(self, time: f64, width: f64) -> Result<f64, &'static str> {
        let now = self.tick_at(time)?;
        let ticks = (width / self.quantum).round();
        if ticks < 1.0 || width != ticks * self.quantum || now - ticks == now {
            return Err("accepted motion step is not an integer number of lattice cells");
        }
        let then = self.label(now - ticks);
        self.tick_at(then)?;
        Ok(then)
    }

    /// Floor a proposal to whole cells, never less than one, and do not cross the next limit.
    pub fn cell(self, from: f64, limit: f64, proposal: f64) -> Result<(f64, f64), &'static str> {
        let tick = self.tick_at(from)?;
        let remaining = self.tick_at(limit)? - tick;
        if !proposal.is_finite() || proposal <= 0.0 || remaining < 1.0 {
            return Err("adaptive step cannot make representable clock progress");
        }
        let guess = (proposal / self.quantum).floor().min(remaining);
        let count = if guess * self.quantum > proposal {
            guess - 1.0
        } else if (guess + 1.0) * self.quantum <= proposal {
            guess + 1.0
        } else {
            guess
        };
        let count = count.max(1.0).min(remaining);
        let time = self.label(tick + count);
        self.tick_at(time)?;
        Ok((time, count * self.quantum))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_end_labels_can_differ_by_roundoff_but_not_another_cell() {
        let time: f64 = 1e12;
        assert!(same_instant(time, f64::from_bits(time.to_bits() + 4)));
        assert!(!same_instant(time, f64::from_bits(time.to_bits() + 5)));
        assert_eq!(spacing(time), spacing(-time));
        assert!(spacing(f64::MAX).is_finite());
    }

    #[test]
    fn a_partial_final_cell_has_its_true_width() {
        let (labels, widths) = nominal_window(0.0, 0.0, 0.25, 0.1).unwrap();
        assert_eq!(labels, [0.0, 0.1, 0.2, 0.25]);
        assert_eq!(widths, [0.1, 0.1, 0.25 - 0.2]);
        let (labels, widths) = nominal_window(0.0, 0.15, 0.25, 0.1).unwrap();
        assert_eq!(labels, [0.15, 0.2, 0.25]);
        assert_eq!(widths, [0.2 - 0.15, 0.25 - 0.2]);
    }

    #[test]
    fn a_source_edge_splits_only_its_parent_nominal_cell() {
        let anchor = 1e9;
        let dt = 0.01;
        let at = |k: f64| anchor + k * dt;
        let edge = at(1.5);
        let edges = [edge, at(3.0)];
        let (times, widths) =
            nominal_window_with_deadlines(anchor, anchor, at(4.0), dt, &edges).unwrap();
        assert_eq!(times, [anchor, at(1.0), edge, at(2.0), at(3.0), at(4.0)]);
        assert_eq!(widths, [dt, edge - at(1.0), at(2.0) - edge, dt, dt]);
        let (tail, tail_widths) =
            nominal_window_with_deadlines(anchor, edge, at(4.0), dt, &edges).unwrap();
        assert_eq!(tail, times[2..]);
        assert_eq!(tail_widths, widths[2..]);
        assert!(
            nominal_window_with_deadlines(anchor, anchor, at(2.0), dt, &[at(1.0).next_up()])
                .unwrap_err()
                .contains("too close to a distinct nominal clock label")
        );
    }

    #[test]
    fn adaptive_motion_quantizes_proposals_not_observations_or_history() {
        let origin = 1e9;
        let dt = 0.01;
        let grid = MotionTimeGrid::new(origin, dt).unwrap();
        let at = |k: f64| origin + k * dt;
        assert_eq!(
            grid.cell(at(3.0), at(20.0), 3.8 * dt),
            Ok((at(6.0), 3.0 * dt))
        );
        assert_eq!(
            grid.cell(at(3.0), at(5.0), 7.0 * dt),
            Ok((at(5.0), 2.0 * dt))
        );
        assert_eq!(grid.cell(at(3.0), at(20.0), dt / 2.0), Ok((at(4.0), dt)));
        assert_ne!(at(6.0) - at(3.0), 3.0 * dt);
        assert_eq!(grid.span(at(3.0), at(6.0)), Ok(3.0 * dt));
        assert_eq!(grid.previous(at(6.0), 3.0 * dt), Ok(at(3.0)));
        assert!(grid.previous(at(6.0), at(6.0) - at(3.0)).is_err());
        assert!(grid.cell(at(3.0), at(5.5), 7.0 * dt).is_err());
        assert!(grid.validate_instant(at(1.0) + 1e-6).is_err());
        assert!(grid
            .validate_instant(f64::from_bits(at(1.0).to_bits() + 1))
            .is_err());
        assert!(MotionTimeGrid::new(origin, 1e-12).is_err());
    }

    #[test]
    fn only_bdf_schemes_start_on_a_landed_grid() {
        assert!(start_bdf_on_grid("newmark", vec![1.0], &[0.0, 1.0], &[1.0], None).is_err());
        let (_, state) = start_bdf_on_grid(
            "bdf2",
            vec![1.0],
            &[0.0, 1.0],
            &[1.0],
            Some((vec![0.5], 0.5)),
        )
        .unwrap();
        assert_eq!((state.us.len(), state.steps), (2, vec![0.5]));
    }
}
