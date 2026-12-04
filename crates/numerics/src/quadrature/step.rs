//! Accumulate the quadrature of an accepted trajectory in step order.

pub fn integrate(start: &[f64], steps: &[(f64, &[f64])]) -> Result<Vec<f64>, &'static str> {
    let mut total = start.to_vec();
    for &(step, value) in steps {
        if value.len() != total.len() {
            return Err("each step value must match the accumulator width");
        }
        for (total, &sample) in total.iter_mut().zip(value) {
            *total += step * sample;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_result_keeps_the_order_of_the_accepted_steps() {
        let steps = [
            (1.0, &[1.0e16][..]),
            (1.0, &[1.0][..]),
            (0.5, &[-2.0e16][..]),
        ];
        assert_eq!(super::integrate(&[0.0], &steps).unwrap(), [0.0]);
    }
}
