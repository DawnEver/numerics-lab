//! How a loop ended: a met bar, a linear system, a step that stands still above the bar, the step limit -- told apart,
//! with the last reading beside its bar; and the Newton names that take every step whole.

use super::*;

/// The relative step of [`standing_still`], 3.7 times the default bar of 1e-4; exact in binary, so the residual is too.
const PINNED: f64 = 0.375 / 1024.0;

/// A system without a root, `r(x) = -a e_1` for every `x`, under a flat energy: each step drifts by the same length, so
/// the relative step stands at [`PINNED`] and the residual at its first value, and the unchanging residual gives a
/// secant history nothing to learn from.
fn standing_still() -> Synth {
    let mut sys = Synth::new(
        vec![1024.0, 0.0],
        |_, _| 100.0,
        |x, _| vec![x[0], x[1] + PINNED * 1024.0],
    );
    sys.tangent_diag = Some(vec![1.0; 2]);
    sys
}

fn solve(name: &str, sys: &mut Synth, max_iter: usize) -> ResultOf<Synth> {
    get_strategy::<Synth>(Some(name))
        .unwrap()
        .solve(sys, &opts(max_iter))
        .unwrap()
}

#[test]
fn every_strategy_says_it_stagnated_above_its_bar_and_never_that_it_converged() {
    // `coefficient-damped` needs the raw pre-fold pair and runs the loop of `picard`; `gmin-stepping` has its own
    // test below.
    for name in KNOWN_STRATEGIES {
        if ["coefficient-damped", "gmin-stepping"].contains(&name) {
            continue;
        }
        let res = solve(name, &mut standing_still(), 60);
        assert_eq!(res.ending, Ending::Stagnated, "{name}: {}", res.outcome());
        assert!(!res.converged(), "{name}");
        assert!(
            res.iterations <= STAGNATION_WINDOW + 3,
            "{name} still stops early: {}",
            res.iterations
        );
        let last = res.last.expect("a judged step leaves its reading");
        assert!(!last.met(), "{name}: {last}");
        let (judged, value) = if strategy_stops_on_residual(name).unwrap() {
            (Judged::Residual, 1.0)
        } else {
            (Judged::SolutionChange, PINNED)
        };
        assert_eq!(last.judged, judged, "{name}: {last}");
        assert!(
            (last.value / value - 1.0).abs() < 0.05 && (last.bar - 1e-4).abs() < 1e-18,
            "{name}: {last}"
        );
    }
}

#[test]
fn a_continuation_hands_on_how_its_last_solve_ended() {
    // Under the shunt each step stands still too and only seeds the next one; the last solve's ending is the answer's.
    let mut sys = standing_still();
    let res = GminSteppingStrategy {
        anchor: GminAnchor::PreviousStep,
        start: 1e-9,
        floor: 1e-10,
        ..GminSteppingStrategy::default()
    }
    .solve(&mut sys, &opts(60))
    .unwrap();
    assert_eq!(res.ending, Ending::Stagnated, "{}", res.outcome());
}

#[test]
fn a_met_bar_a_linear_system_and_a_step_limit_each_have_their_own_ending() {
    let affine = || Synth::affine(vec![0.5, 0.25], vec![1.0, -2.0]);
    for name in ["newton", "modified-newton", "picard", "quasi-newton"] {
        let met = solve(name, &mut affine(), 200);
        assert_eq!(met.ending, Ending::BarMet, "{name}: {}", met.outcome());
        assert!(met.converged() && met.last.unwrap().met(), "{name}");

        let capped = solve(name, &mut affine(), 1);
        assert_eq!(
            capped.ending,
            Ending::StepLimit,
            "{name}: {}",
            capped.outcome()
        );
        assert!(!capped.converged() && !capped.last.unwrap().met(), "{name}");
    }
    let linear = solve("picard", &mut linear_system(vec![3.0]), 1);
    assert_eq!(linear.ending, Ending::LinearSolve);
    assert!(linear.converged());
    let none = solve("picard", &mut affine(), 0);
    assert_eq!((none.ending, none.last), (Ending::Unjudged, None));
    assert!(!none.converged());
}

#[test]
fn an_outcome_names_the_quantity_that_missed_and_its_bar() {
    let said = solve("newton", &mut standing_still(), 60).outcome();
    for word in ["stagnated above its bar", "relative residual", "1.000e-4"] {
        assert!(said.contains(word), "{said}");
    }
}

#[test]
fn a_value_that_is_no_number_meets_no_bar_and_is_the_reading_shown() {
    let mut judge = convergence::Judge::new(1.0);
    judge.step(&convergence::Shown {
        energy_pct: f64::NAN,
        increment: 0.5,
        residual: None,
        drift: &[],
        local: None,
        linear: false,
    });
    assert!(!judge.stops());
    let res = judge.result::<(), ()>(Vec::new(), None, 1);
    assert_eq!(res.last.unwrap().judged, Judged::EnergyChange);
}

/// `r(x) = atan(x)` from `x = 2` under the constant tangent `r'(2)`: the first step overshoots the root to a larger
/// residual, which a line search shortens.
fn overshooting() -> Synth {
    let mut sys = Synth::new(
        vec![2.0],
        |x, _| x[0].abs(),
        |x, _| vec![x[0] - x[0].atan()],
    );
    sys.tangent_diag = Some(vec![0.2]);
    sys
}

#[test]
// A whole step is exactly 1.0 on purpose.
#[allow(clippy::float_cmp)]
fn a_full_step_name_takes_the_step_its_searching_twin_shortens() {
    for name in ["newton", "newton-held-factor", "modified-newton"] {
        let mut searched = overshooting();
        solve(name, &mut searched, 1);
        assert!(
            searched.min_alpha() < 1.0,
            "{name}: the fixture no longer asks for a search"
        );
        let mut whole = overshooting();
        let res = solve(&format!("{name}-full-step"), &mut whole, 1);
        assert!(whole.alphas.iter().all(|a| *a == 1.0), "{name}");
        assert!(
            (res.x[0] - (2.0 - 2.0_f64.atan() / 0.2)).abs() < 1e-12,
            "{name}: {}",
            res.x[0]
        );
    }
}

#[test]
fn a_newton_without_backtracks_calls_itself_by_its_full_step_name() {
    let name = |s: &dyn IterationStrategy<Synth>| s.name();
    assert_eq!(name(&NewtonStrategy::default()), "newton");
    assert_eq!(
        name(&NewtonStrategy::default().full_step()),
        "newton-full-step"
    );
    // The energy-slope search does not backtrack: without backtracks it searches as before.
    assert_eq!(
        name(&NewtonDirectionalStrategy {
            newton: NewtonDirectionalStrategy::default().newton.full_step()
        }),
        "newton-directional"
    );
}
