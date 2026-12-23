//! Euclidean projection of an oriented edge load off the admitted nodal gradients.

use super::solve_linear_system;
use crate::sparse::Coo;

/// `load - G phi`, with `G` the oriented edge-node gradient (`end - start`) and `phi` the least-squares potential on
/// the `free_nodes`, zero on the others: what is left has no net flux at a free node.
///
/// # Errors
/// Mismatched lengths, an endpoint outside the nodes, too many free nodes, or a refused direct solve (a floating
/// component of free nodes).
#[allow(clippy::cast_possible_truncation)] // the free-node count is checked against u32 first
pub fn project_edge_load(
    load: &[f64],
    edges: &[[usize; 2]],
    free_nodes: &[bool],
) -> Result<Vec<f64>, String> {
    if load.len() != edges.len() || edges.iter().flatten().any(|&i| i >= free_nodes.len()) {
        return Err("gradient projection needs one load per edge and valid endpoint nodes".into());
    }
    let mut count = 0usize;
    let nodes: Vec<_> = free_nodes
        .iter()
        .map(|&free| {
            free.then(|| {
                let i = count;
                count += 1;
                i
            })
        })
        .collect();
    if count == 0 {
        return Ok(load.to_vec());
    }
    if count > u32::MAX as usize {
        return Err("gradient projection exceeds sparse node index capacity".into());
    }
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut values = Vec::new();
    let mut rhs = vec![0.0; count];
    let mut diagonal = vec![0.0; count];
    for (&[start, end], &force) in edges.iter().zip(load) {
        if start == end {
            continue;
        }
        let [a, b] = [nodes[start], nodes[end]];
        if let Some(i) = a {
            diagonal[i] += 1.0;
            rhs[i] -= force;
        }
        if let Some(i) = b {
            diagonal[i] += 1.0;
            rhs[i] += force;
        }
        if let (Some(i), Some(j)) = (a, b) {
            rows.extend([i as u32, j as u32]);
            cols.extend([j as u32, i as u32]);
            values.extend([-1.0, -1.0]);
        }
    }
    for (i, value) in diagonal.into_iter().enumerate() {
        rows.push(i as u32);
        cols.push(i as u32);
        values.push(value);
    }
    let normal = Coo::from_triplets(count, count, rows, cols, values)
        .and_then(|matrix| matrix.to_csr())
        .map_err(|error| error.to_string())?;
    let phi = solve_linear_system(&normal, &rhs, Some("direct"), None, None)
        .map_err(|error| error.to_string())?;
    let potential = |node: usize| nodes[node].map_or(0.0, |i| phi[i]);
    Ok(edges
        .iter()
        .zip(load)
        .map(|(&[a, b], &f)| f - (potential(b) - potential(a)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::project_edge_load;

    #[test]
    fn projection_removes_only_endpoint_gradients() {
        let edges = [[0, 1], [1, 2], [0, 2]];
        let result = project_edge_load(&[3.0, -2.0, 4.0], &edges, &[false, true, true]).unwrap();
        for (actual, expected) in result.iter().zip([-1.0, -1.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }
}
