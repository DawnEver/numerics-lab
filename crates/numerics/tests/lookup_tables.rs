//! `interp::lookup`: multilinear exactness on non-uniform 1-D/2-D/3-D grids, node values, every out-of-range
//! option and refusal; the breakpoint table on intervals, single and repeated breakpoints.

// Test fixtures: indices and counts are small, so every cast is exact.
#![allow(clippy::cast_precision_loss)]

use numerics::interp::{
    Between, BreakpointTable, LookupError, OutOfRange, RegularGrid, Side, TableOrder,
};

/// A multilinear function: `c + sum_S a_S prod_{k in S} x_k` over every axis subset `S`.
fn multilinear(p: &[f64]) -> f64 {
    (0..(1usize << p.len()))
        .map(|s| {
            let coef = 0.5 + 0.37 * s as f64 - 0.11 * (s * s) as f64;
            coef * p
                .iter()
                .enumerate()
                .filter(|(k, _)| s >> k & 1 == 1)
                .map(|(_, x)| x)
                .product::<f64>()
        })
        .sum()
}

fn axes(d: usize) -> Vec<Vec<f64>> {
    let all = [
        vec![-1.0, -0.3, 0.2, 1.5, 4.0],
        vec![0.0, 0.1, 0.7, 2.0],
        vec![-2.0, 0.5, 0.75],
    ];
    all[..d].to_vec()
}

/// Every node, in `order` (the table's memory order).
fn nodes(ax: &[Vec<f64>], order: TableOrder) -> Vec<Vec<f64>> {
    let total: usize = ax.iter().map(Vec::len).product();
    (0..total)
        .map(|mut flat| {
            let mut p = vec![0.0; ax.len()];
            let dims: Vec<usize> = match order {
                TableOrder::LastFastest => (0..ax.len()).rev().collect(),
                TableOrder::FirstFastest => (0..ax.len()).collect(),
            };
            for k in dims {
                p[k] = ax[k][flat % ax[k].len()];
                flat /= ax[k].len();
            }
            p
        })
        .collect()
}

fn grid(d: usize, order: TableOrder, out: OutOfRange) -> RegularGrid {
    let ax = axes(d);
    let values = nodes(&ax, order).iter().map(|p| multilinear(p)).collect();
    RegularGrid::new(ax, values, order, out).unwrap()
}

#[test]
fn multilinear_is_reproduced_exactly_inside_and_under_linear_extrapolation() {
    for d in 1..=3 {
        for order in [TableOrder::LastFastest, TableOrder::FirstFastest] {
            let g = grid(d, order, OutOfRange::Linear);
            for s in 0..200 {
                let p: Vec<f64> = (0..d)
                    .map(|k| -2.5 + 6.0 * (((s * 7 + k * 13) % 97) as f64 / 96.0))
                    .collect();
                let got = g.eval(&p).unwrap();
                assert!(
                    (got - multilinear(&p)).abs() <= 1e-14 * (1.0 + got.abs()),
                    "d={d} {p:?}"
                );
            }
        }
    }
}

#[test]
fn every_node_returns_its_table_value_exactly() {
    for d in 1..=3 {
        for order in [TableOrder::LastFastest, TableOrder::FirstFastest] {
            let g = grid(d, order, OutOfRange::Refuse);
            for (p, &v) in nodes(&axes(d), order).iter().zip(g.values()) {
                assert_eq!(g.eval(p).unwrap(), v, "d={d} {p:?}");
            }
        }
    }
}

#[test]
fn row_major_layout_is_last_axis_fastest() {
    let g = RegularGrid::new(
        vec![vec![0.0, 1.0], vec![0.0, 1.0, 2.0]],
        vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
        TableOrder::LastFastest,
        OutOfRange::Refuse,
    )
    .unwrap();
    assert_eq!(g.eval(&[1.0, 2.0]).unwrap(), 12.0);
    assert_eq!(g.eval(&[0.5, 1.5]).unwrap(), 6.5);
    let f = RegularGrid::new(
        vec![vec![0.0, 1.0], vec![0.0, 1.0, 2.0]],
        vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0],
        TableOrder::FirstFastest,
        OutOfRange::Refuse,
    )
    .unwrap();
    assert_eq!(f.eval(&[0.5, 1.5]).unwrap(), 6.5);
}

#[test]
fn clamp_holds_the_edge_and_refuse_names_the_axis() {
    let c = grid(2, TableOrder::LastFastest, OutOfRange::Clamp);
    assert_eq!(c.eval(&[9.0, -5.0]).unwrap(), c.eval(&[4.0, 0.0]).unwrap());
    assert_eq!(c.eval(&[0.2, 5.0]).unwrap(), c.eval(&[0.2, 2.0]).unwrap());
    let r = grid(2, TableOrder::LastFastest, OutOfRange::Refuse);
    assert_eq!(
        r.eval(&[0.0, 2.5]),
        Err(LookupError::OutOfRange {
            axis: 1,
            value: 2.5,
            lower: 0.0,
            upper: 2.0
        })
    );
    assert!(r.eval(&[4.0, 2.0]).is_ok());
}

#[test]
fn grid_refusals_are_named() {
    let o = (TableOrder::LastFastest, OutOfRange::Clamp);
    let new = |a: Vec<Vec<f64>>, v: Vec<f64>| RegularGrid::new(a, v, o.0, o.1).unwrap_err();
    assert_eq!(new(vec![], vec![1.0]), LookupError::NoAxis);
    assert_eq!(
        new(vec![vec![0.0]], vec![1.0]),
        LookupError::ShortAxis { axis: 0 }
    );
    assert_eq!(
        new(vec![vec![0.0, 1.0], vec![0.0, 2.0, 1.0]], vec![0.0; 6]),
        LookupError::Decreasing { axis: 1, index: 2 }
    );
    assert_eq!(
        new(vec![vec![0.0, 0.0]], vec![0.0; 2]),
        LookupError::Repeated { axis: 0, index: 1 }
    );
    assert_eq!(
        new(vec![vec![0.0, 1.0]], vec![0.0; 3]),
        LookupError::TableShape {
            expected: 2,
            found: 3
        }
    );
    assert_eq!(
        new(vec![vec![0.0, f64::NAN]], vec![0.0; 2]),
        LookupError::NonFinite {
            what: "breakpoints"
        }
    );
    assert_eq!(
        new(vec![vec![0.0, 1.0]], vec![0.0, f64::INFINITY]),
        LookupError::NonFinite { what: "values" }
    );
    let g = grid(2, o.0, o.1);
    assert_eq!(
        g.eval(&[0.0]),
        Err(LookupError::Dimension {
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        g.eval(&[0.0, f64::NAN]),
        Err(LookupError::NonFinite { what: "inputs" })
    );
}

/// `x = [0, 1, 1, 2]`, `y = [0, 10, 20, 30]`: a jump 10 -> 20 at 1.
fn step(between: Between, side: Side, out: OutOfRange) -> BreakpointTable {
    BreakpointTable::new(
        &[0.0, 1.0, 1.0, 2.0],
        &[0.0, 10.0, 20.0, 30.0],
        between,
        side,
        out,
    )
    .unwrap()
}

#[test]
fn hold_is_piecewise_constant_with_the_side_choosing_at_breakpoints() {
    let r = step(Between::Hold, Side::Right, OutOfRange::Clamp);
    assert_eq!(r.eval(0.5).unwrap(), 0.0);
    assert_eq!(r.eval(1.5).unwrap(), 20.0);
    assert_eq!(r.eval(1.0).unwrap(), 20.0);
    assert_eq!(r.eval(0.0).unwrap(), 0.0);
    assert_eq!(r.eval(2.0).unwrap(), 30.0);
    let l = step(Between::Hold, Side::Left, OutOfRange::Clamp);
    assert_eq!(l.eval(1.0).unwrap(), 10.0);
    assert_eq!(l.eval(1.5).unwrap(), 20.0);
    // A single (unrepeated) breakpoint: Left returns its own value, Right too; Hold jumps there.
    let s = BreakpointTable::new(
        &[0.0, 1.0, 2.0],
        &[5.0, 6.0, 7.0],
        Between::Hold,
        Side::Left,
        OutOfRange::Clamp,
    )
    .unwrap();
    assert_eq!(s.eval(1.0).unwrap(), 6.0);
    assert_eq!(s.eval(1.0 - 1e-12).unwrap(), 5.0);
    assert_eq!(s.eval(-1.0).unwrap(), 5.0);
    assert_eq!(s.eval(3.0).unwrap(), 7.0);
    // Linear extrapolation of a hold table holds.
    let h = step(Between::Hold, Side::Right, OutOfRange::Linear);
    assert_eq!(h.eval(-1.0).unwrap(), 0.0);
    assert_eq!(h.eval(5.0).unwrap(), 30.0);
}

#[test]
fn linear_interpolates_each_side_of_a_jump() {
    let t = step(Between::Linear, Side::Right, OutOfRange::Linear);
    assert_eq!(t.eval(0.25).unwrap(), 2.5);
    assert_eq!(t.eval(1.5).unwrap(), 25.0);
    assert_eq!(t.eval(1.0).unwrap(), 20.0);
    assert_eq!(
        step(Between::Linear, Side::Left, OutOfRange::Linear)
            .eval(1.0)
            .unwrap(),
        10.0
    );
    assert_eq!(t.eval(-1.0).unwrap(), -10.0);
    assert_eq!(t.eval(3.0).unwrap(), 40.0);
    let c = step(Between::Linear, Side::Right, OutOfRange::Clamp);
    assert_eq!(c.eval(-1.0).unwrap(), 0.0);
    assert_eq!(c.eval(3.0).unwrap(), 30.0);
}

#[test]
fn a_triple_run_keeps_first_and_last_values() {
    let t = BreakpointTable::new(
        &[0.0, 1.0, 1.0, 1.0, 2.0],
        &[0.0, 1.0, 99.0, 3.0, 4.0],
        Between::Hold,
        Side::Left,
        OutOfRange::Refuse,
    )
    .unwrap();
    assert_eq!(t.eval(1.0).unwrap(), 1.0);
    assert_eq!(t.eval(1.5).unwrap(), 3.0);
}

#[test]
fn breakpoint_table_refusals_are_named() {
    let new = |x: &[f64], y: &[f64]| {
        BreakpointTable::new(x, y, Between::Hold, Side::Right, OutOfRange::Refuse).unwrap_err()
    };
    assert_eq!(
        new(&[0.0, 2.0, 1.0], &[0.0; 3]),
        LookupError::Decreasing { axis: 0, index: 2 }
    );
    assert_eq!(
        new(&[1.0, 1.0], &[0.0; 2]),
        LookupError::ShortAxis { axis: 0 }
    );
    assert_eq!(
        new(&[0.0, 1.0], &[0.0]),
        LookupError::TableShape {
            expected: 2,
            found: 1
        }
    );
    let t = step(Between::Hold, Side::Right, OutOfRange::Refuse);
    assert_eq!(
        t.eval(2.5),
        Err(LookupError::OutOfRange {
            axis: 0,
            value: 2.5,
            lower: 0.0,
            upper: 2.0
        })
    );
    assert_eq!(
        t.eval(f64::NAN),
        Err(LookupError::NonFinite { what: "inputs" })
    );
}
