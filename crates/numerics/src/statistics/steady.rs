//! The errors of a candidate record's LAST period against a reference record's, phase-aligned on time.
//!
//! A record is a time grid with `ports` port flows and efforts (row-major `samples x ports`), one load
//! signal and the constant rate that multiplies it into a power. Each leg is read over its own window
//! `(start, end]`; the candidate is interpolated onto the reference's samples by its phase
//! `t mod period` (absolute time is the shared phase, so a real phase error is never aligned away).
//!
//! The errors ([`LastPeriodErrors`]):
//! * `flow`: max over ports of `max|f_c - f_r| / max|f_r|`;
//! * `load`: `max|l_c - l_r| / max|l_r|`;
//! * `flow_harmonic`: max over ports of `|H_c - H_r| / |H1_r|`, the complex phasors of the judged
//!   harmonic over each leg's own window and of the fundamental of the reference;
//! * `port_power` / `load_power` / `power_difference`: `|P_c - P_r| / |P_r|` of the window means of
//!   `sum_k e_k f_k`, of `rate * l`, and of their difference.
//!
//! A zero scale is 0 when its error is too, and infinite (a failure) otherwise: no floor.

use std::f64::consts::PI;

use super::StatisticsError;

/// Relative slack on a window edge, in periods: round-off of `k * period` sums is about 1e-15 relative.
pub const WINDOW_EDGE_SLACK: f64 = 1.0e-9;
/// Relative tolerance of "uniform in time": window means are sample means, so the step must be uniform.
pub const UNIFORM_STEP_RTOL: f64 = 1.0e-6;

/// One leg: a time grid, port flows and efforts (`samples x ports`, row-major), a load signal and its rate.
#[derive(Debug, Clone, Copy)]
pub struct PeriodicRecord<'a> {
    /// The time grid, non-decreasing.
    pub times: &'a [f64],
    /// Port flows, `samples x ports` row-major.
    pub flows: &'a [f64],
    /// Port efforts, `samples x ports` row-major, each held over its sample's interval.
    pub efforts: &'a [f64],
    /// The load signal.
    pub load: &'a [f64],
    /// The constant rate turning the mean load into a power.
    pub rate: f64,
}

/// The last-period errors of a candidate against a reference; see the module doc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LastPeriodErrors {
    pub flow: f64,
    pub load: f64,
    pub flow_harmonic: f64,
    pub port_power: f64,
    pub load_power: f64,
    pub power_difference: f64,
}

/// One leg restricted to its window.
struct Window {
    times: Vec<f64>,
    /// Per port, the flow samples.
    flows: Vec<Vec<f64>>,
    port_power: f64,
    load: Vec<f64>,
    load_power: f64,
}

fn input(text: String) -> StatisticsError {
    StatisticsError::Input(text)
}

fn window(
    leg: &str,
    record: &PeriodicRecord<'_>,
    ports: usize,
    bounds: (f64, f64),
    period: f64,
) -> Result<Window, StatisticsError> {
    let n = record.times.len();
    if record.flows.len() != n * ports
        || record.efforts.len() != n * ports
        || record.load.len() != n
    {
        return Err(input(format!(
            "the {leg} record needs {n} x {ports} flows and efforts and {n} load samples, got {}, {} and {}",
            record.flows.len(),
            record.efforts.len(),
            record.load.len()
        )));
    }
    let (start, end) = bounds;
    if end.is_nan() || start.is_nan() || end <= start {
        return Err(input(format!("the {leg} window ({start}, {end}] is empty")));
    }
    let slack = WINDOW_EDGE_SLACK * period;
    let rows: Vec<usize> = (0..n)
        .filter(|&i| record.times[i] > start + slack && record.times[i] <= end + slack)
        .collect();
    if rows.len() < 2 {
        return Err(StatisticsError::Insufficient(format!(
            "the {leg} window ({start:.6e}, {end:.6e}] holds {} sample(s)",
            rows.len()
        )));
    }
    let times: Vec<f64> = rows.iter().map(|&i| record.times[i]).collect();
    let first = times[1] - times[0];
    if times
        .windows(2)
        .any(|w| ((w[1] - w[0]) - first).abs() > UNIFORM_STEP_RTOL * first.abs())
    {
        return Err(input(format!(
            "the {leg} window must be uniform in time: its means are sample means"
        )));
    }
    let flows = (0..ports)
        .map(|k| rows.iter().map(|&i| record.flows[i * ports + k]).collect())
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let count = rows.len() as f64;
    let port_power = rows
        .iter()
        .map(|&i| {
            (0..ports)
                .map(|k| record.efforts[i * ports + k] * record.flows[i * ports + k])
                .sum::<f64>()
        })
        .sum::<f64>()
        / count;
    let load: Vec<f64> = rows.iter().map(|&i| record.load[i]).collect();
    let load_power = load.iter().sum::<f64>() / count * record.rate;
    Ok(Window {
        times,
        flows,
        port_power,
        load,
        load_power,
    })
}

/// `error / scale`; a zero scale is 0 when the error is too and infinite otherwise.
fn ratio(error: f64, scale: f64) -> f64 {
    if scale != 0.0 {
        error / scale
    } else if error == 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}

fn relative(candidate: f64, reference: f64) -> f64 {
    ratio((candidate - reference).abs(), reference.abs())
}

/// `numpy.interp(x, xp, fp, period=period)`: linear interpolation of a periodic table.
fn periodic_interp(x: &[f64], xp: &[f64], fp: &[f64], period: f64) -> Vec<f64> {
    let mut table: Vec<(f64, f64)> = xp
        .iter()
        .zip(fp)
        .map(|(&a, &b)| (a.rem_euclid(period), b))
        .collect();
    table.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (first, last) = (table[0], table[table.len() - 1]);
    table.insert(0, (last.0 - period, last.1));
    table.push((first.0 + period, first.1));
    x.iter()
        .map(|&v| {
            let v = v.rem_euclid(period);
            let j = table
                .partition_point(|p| p.0 <= v)
                .clamp(1, table.len() - 1);
            let ((x0, y0), (x1, y1)) = (table[j - 1], table[j]);
            if x1 <= x0 {
                y1
            } else {
                y0 + (v - x0) * (y1 - y0) / (x1 - x0)
            }
        })
        .collect()
}

/// `2 * mean(s * exp(-2 pi i f t))`: the complex phasor `(re, im)` of frequency `f`.
#[allow(clippy::cast_precision_loss)]
fn phasor(times: &[f64], samples: &[f64], frequency: f64) -> (f64, f64) {
    let (mut re, mut im) = (0.0, 0.0);
    for (&t, &s) in times.iter().zip(samples) {
        let angle = -2.0 * PI * frequency * t;
        re += s * angle.cos();
        im += s * angle.sin();
    }
    let n = times.len() as f64;
    (2.0 * re / n, 2.0 * im / n)
}

fn pointwise(candidate: &Window, reference: &Window, c: &[f64], r: &[f64], period: f64) -> f64 {
    let on_reference = periodic_interp(&reference.times, &candidate.times, c, period);
    let error = on_reference
        .iter()
        .zip(r)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    ratio(error, r.iter().map(|v| v.abs()).fold(0.0, f64::max))
}

/// The last-period errors of `candidate` over `candidate_window` against `reference` over
/// `reference_window`, each window `(start, end]`, at `harmonic` of `1 / period`.
///
/// # Errors
/// [`StatisticsError::Input`]: a non-positive period, `ports` or `harmonic` of 0, arrays whose
/// lengths disagree, an empty or non-uniform window; [`StatisticsError::Insufficient`]: a window
/// holding fewer than two samples.
pub fn last_period_errors(
    candidate: &PeriodicRecord<'_>,
    reference: &PeriodicRecord<'_>,
    ports: usize,
    candidate_window: (f64, f64),
    reference_window: (f64, f64),
    period: f64,
    harmonic: u32,
) -> Result<LastPeriodErrors, StatisticsError> {
    if !(period > 0.0 && period.is_finite()) {
        return Err(input(format!(
            "the period must be positive and finite, got {period}"
        )));
    }
    if ports == 0 || harmonic == 0 {
        return Err(input(format!(
            "ports and harmonic must be >= 1, got ports {ports} and harmonic {harmonic}"
        )));
    }
    let c = window("candidate", candidate, ports, candidate_window, period)?;
    let r = window("reference", reference, ports, reference_window, period)?;
    let frequency = 1.0 / period;
    let mut flow = 0.0_f64;
    let mut flow_harmonic = 0.0_f64;
    for k in 0..ports {
        flow = flow.max(pointwise(&c, &r, &c.flows[k], &r.flows[k], period));
        let order = f64::from(harmonic) * frequency;
        let (cr, ci) = phasor(&c.times, &c.flows[k], order);
        let (rr, ri) = phasor(&r.times, &r.flows[k], order);
        let (fr, fi) = phasor(&r.times, &r.flows[k], frequency);
        flow_harmonic = flow_harmonic.max(ratio((cr - rr).hypot(ci - ri), fr.hypot(fi)));
    }
    Ok(LastPeriodErrors {
        flow,
        load: pointwise(&c, &r, &c.load, &r.load, period),
        flow_harmonic,
        port_power: relative(c.port_power, r.port_power),
        load_power: relative(c.load_power, r.load_power),
        power_difference: relative(c.port_power - c.load_power, r.port_power - r.load_power),
    })
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;

    struct Leg {
        times: Vec<f64>,
        flows: Vec<f64>,
        efforts: Vec<f64>,
        load: Vec<f64>,
    }

    impl Leg {
        /// Two ports over `[0, periods]` (period 1), `per` samples a period: flows `a sin(2 pi (t + shift) + 2 pi k / 3)`
        /// plus `h7` of the 7th harmonic, efforts `1 + sin` of the same angle, load `1 + a sin(4 pi t)`.
        fn new(periods: usize, per: usize, a: f64, shift: f64, h7: f64) -> Self {
            let n = periods * per + 1;
            let times: Vec<f64> = (0..n).map(|i| i as f64 / per as f64).collect();
            let mut flows = Vec::new();
            let mut efforts = Vec::new();
            for &t in &times {
                for k in 0..2 {
                    let angle = 2.0 * PI * (t + shift) + 2.0 * PI * f64::from(k) / 3.0;
                    flows.push(a * angle.sin() + h7 * (7.0 * 2.0 * PI * t).sin());
                    efforts.push(angle.sin() + 1.0);
                }
            }
            let load = times
                .iter()
                .map(|&t| 1.0 + a * (4.0 * PI * t).sin())
                .collect();
            Self {
                times,
                flows,
                efforts,
                load,
            }
        }

        fn record(&self) -> PeriodicRecord<'_> {
            PeriodicRecord {
                times: &self.times,
                flows: &self.flows,
                efforts: &self.efforts,
                load: &self.load,
                rate: 3.0,
            }
        }
    }

    fn errors(c: &Leg, r: &Leg, cw: (f64, f64), rw: (f64, f64)) -> LastPeriodErrors {
        last_period_errors(&c.record(), &r.record(), 2, cw, rw, 1.0, 7).unwrap()
    }

    #[test]
    fn identical_periods_have_zero_errors() {
        let leg = Leg::new(3, 200, 2.0, 0.0, 0.1);
        let e = errors(&leg, &leg, (2.0, 3.0), (2.0, 3.0));
        assert_eq!(
            e,
            LastPeriodErrors {
                flow: 0.0,
                load: 0.0,
                flow_harmonic: 0.0,
                port_power: 0.0,
                load_power: 0.0,
                power_difference: 0.0
            }
        );
    }

    #[test]
    fn an_earlier_period_of_a_periodic_record_is_the_same_period() {
        // a different window and a different sample count meet at the same phase.
        let c = Leg::new(5, 400, 2.0, 0.0, 0.1);
        let r = Leg::new(3, 200, 2.0, 0.0, 0.1);
        let e = errors(&c, &r, (1.0, 2.0), (2.0, 3.0));
        assert!(
            e.flow < 1e-12 && e.load < 1e-12 && e.flow_harmonic < 1e-12,
            "{e:?}"
        );
        assert!(e.port_power < 1e-12 && e.load_power < 1e-12, "{e:?}");
    }

    #[test]
    fn a_scaled_copy_reads_its_scale() {
        let c = Leg::new(3, 200, 2.2, 0.0, 0.11);
        let r = Leg::new(3, 200, 2.0, 0.0, 0.1);
        let e = errors(&c, &r, (2.0, 3.0), (2.0, 3.0));
        // flows scale by 1.1 exactly: max|0.1 f_r| / max|f_r|, and the 7th phasor by 0.1 of 0.1 / 2.
        assert!((e.flow - 0.1).abs() < 1e-12, "{e:?}");
        assert!((e.flow_harmonic - 0.01 / 2.0).abs() < 1e-12, "{e:?}");
        // the load's mean is 1 on both legs; its swing grows 0.2 against a peak of 3.
        assert!((e.load - 0.2 / 3.0).abs() < 1e-3, "{e:?}");
        assert!(e.load_power < 1e-12, "{e:?}");
        // the mean of sum e f is a / 2 per port: the power scales by 1.1 with the flows.
        assert!((e.port_power - 0.1).abs() < 1e-12, "{e:?}");
    }

    #[test]
    fn a_phase_shifted_copy_reads_its_chord() {
        // a quarter-period shift moves a sin to a cos: max|cos - sin| = sqrt(2) of the amplitude.
        let c = Leg::new(3, 400, 2.0, 0.25, 0.0);
        let r = Leg::new(3, 400, 2.0, 0.0, 0.0);
        let e = errors(&c, &r, (2.0, 3.0), (2.0, 3.0));
        assert!((e.flow - 2.0_f64.sqrt()).abs() < 1e-4, "{e:?}");
        assert!(e.flow_harmonic.abs() < 1e-12, "{e:?}");
    }

    #[test]
    fn a_malformed_input_is_refused() {
        let leg = Leg::new(3, 200, 2.0, 0.0, 0.1);
        let r = leg.record();
        assert!(matches!(
            last_period_errors(&r, &r, 3, (2.0, 3.0), (2.0, 3.0), 1.0, 7),
            Err(StatisticsError::Input(_))
        ));
        assert!(matches!(
            last_period_errors(&r, &r, 2, (3.0, 2.0), (2.0, 3.0), 1.0, 7),
            Err(StatisticsError::Input(_))
        ));
        assert!(matches!(
            last_period_errors(&r, &r, 2, (5.0, 6.0), (2.0, 3.0), 1.0, 7),
            Err(StatisticsError::Insufficient(_))
        ));
        assert!(matches!(
            last_period_errors(&r, &r, 2, (2.0, 3.0), (2.0, 3.0), 0.0, 7),
            Err(StatisticsError::Input(_))
        ));
        assert_eq!(ratio(0.0, 0.0), 0.0);
        assert!(ratio(1.0, 0.0).is_infinite());
    }

    #[test]
    fn periodic_interpolation_is_numpys() {
        let xp = [0.75, 0.25, 0.5, 0.0];
        let fp = [3.0, 1.0, 2.0, 0.0];
        let got = periodic_interp(&[0.125, 0.875, 1.25, -0.125], &xp, &fp, 1.0);
        assert_eq!(got, vec![0.5, 1.5, 1.0, 1.5]);
    }
}
