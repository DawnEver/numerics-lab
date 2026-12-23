//! `numerics::elementary::exp` is correctly rounded: on `fixtures/exp_correctly_rounded.jsonl` (4017 inputs written
//! by `scripts/exp_reference.py` from Python's `decimal`, correctly rounded at 80 digits and confirmed at 120) every
//! result is the reference's bits exactly, on every platform. The first three rows are the arguments the expm
//! triangular recompute meets where a platform `exp` (Windows ucrt) is one ulp off.

use numerics::elementary::exp;

fn rows() -> Vec<(f64, f64)> {
    let hex = |v: &serde_json::Value| {
        f64::from_bits(u64::from_str_radix(v.as_str().expect("hex"), 16).expect("a u64"))
    };
    include_str!("fixtures/exp_correctly_rounded.jsonl")
        .lines()
        .map(|line| {
            let r: serde_json::Value = serde_json::from_str(line).expect("one row per line");
            (hex(&r["x"]), hex(&r["e"]))
        })
        .collect()
}

#[test]
fn the_three_expm_arguments_a_platform_exp_misrounds_are_correctly_rounded() {
    for (x, want) in [
        (2.105_664_273_251_763_4, 0x4020_6cd4_374c_f989_u64),
        (-0.134_652_168_126_992_66, 0x3feb_f7f8_8523_2835),
        (-35.454_657_584_343_05, 0x3cbc_d5b8_5afa_473f),
    ] {
        assert_eq!(exp(x).to_bits(), want, "exp({x:e})");
    }
}

#[test]
fn every_reference_exponential_is_matched_bit_for_bit() {
    let rows = rows();
    assert!(rows.len() > 4000, "{}", rows.len());
    let misses: Vec<String> = rows
        .iter()
        .filter(|(x, e)| exp(*x).to_bits() != e.to_bits())
        .map(|(x, e)| format!("exp({x:e}) = {:e}, want {e:e}", exp(*x)))
        .collect();
    assert!(
        misses.is_empty(),
        "{} misses: {}",
        misses.len(),
        misses.join("; ")
    );
}

#[test]
fn planted_a_one_ulp_move_of_the_reference_is_seen() {
    let rows = rows();
    let (x, e) = rows[0];
    assert_ne!(exp(x).to_bits(), e.to_bits() + 1);
}
