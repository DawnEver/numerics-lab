//! `nonlinear::roots::bisect_batch`: many brackets halved together on one batched boolean test.

use numerics::nonlinear::roots::bisect_batch;

#[test]
fn each_bracket_closes_on_its_own_crossing_in_one_call_per_step() {
    let crossings = [0.25_f64, 0.5, 0.9, 1.0 / 3.0];
    let mut calls = 0;
    let (low, high) = bisect_batch(vec![0.0; 4], vec![1.0; 4], 60, |mid: &[f64]| {
        calls += 1;
        Ok::<_, ()>(mid.iter().zip(&crossings).map(|(m, c)| m < c).collect())
    })
    .unwrap();
    assert_eq!(calls, 60);
    for ((lo, hi), c) in low.iter().zip(&high).zip(&crossings) {
        assert!(lo <= c && c <= hi, "{lo} <= {c} <= {hi}");
        assert!(
            hi - lo <= 1e-17_f64.max(f64::EPSILON * c.abs()),
            "width {}",
            hi - lo
        );
    }
}

#[test]
fn the_width_halves_exactly_per_step() {
    let (low, high) = bisect_batch(vec![-2.0], vec![6.0], 10, |m: &[f64]| {
        Ok::<_, ()>(vec![m[0] < 1.234])
    })
    .unwrap();
    assert_eq!(high[0] - low[0], 8.0 / 1024.0);
}

#[test]
fn no_brackets_ask_nothing_and_an_error_stops_at_once() {
    let (low, high) = bisect_batch(
        Vec::new(),
        Vec::new(),
        5,
        |_: &[f64]| -> Result<Vec<bool>, ()> { panic!("never asked") },
    )
    .unwrap();
    assert!(low.is_empty() && high.is_empty());
    let mut calls = 0;
    let out = bisect_batch(vec![0.0], vec![1.0], 9, |_: &[f64]| {
        calls += 1;
        Err::<Vec<bool>, _>("hull query failed")
    });
    assert_eq!(out, Err("hull query failed"));
    assert_eq!(calls, 1);
}
