//! Modal participation factors of a descriptor pencil.
//!
//! For `A r = lambda E r`, `lᴴ A = lambda lᴴ E`, the Perez-Arriaga participation of state `i` in a mode is
//! `p_i = Re(conj(l_i) (E r)_i / (lᴴ E r))`: it sums to one over the states and is invariant to how a state is
//! scaled. The paired left and right vectors come from the QZ of [`crate::dense::pencil::generalized_modes`]; an
//! infinite mode (an algebraic tie, `beta = 0`) is not a mode and is left out. A defective eigenvalue (`lᴴ E r = 0`,
//! a Jordan block) is refused with its cause: its participation needs the spectral projector of its chain.

use faer::c64;

use crate::dense::pencil::generalized_modes;
/// Below this `|lᴴ E r| / (|l| |E r|)` a mode is read as defective.
const DEFECTIVE: f64 = 1e-10;
/// Below this `|beta| / |alpha|` a mode is infinite.
const INFINITE: f64 = 1e-12;

/// One finite mode of a pencil and the participation of every state in it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModalParticipation {
    pub eigenvalue: c64,
    pub factors: Vec<f64>,
}

fn norm(v: &[c64]) -> f64 {
    v.iter().map(c64::norm_sqr).sum::<f64>().sqrt()
}

/// Participation factors of one mode from its `left` and `right` vectors and the row-major `n x n` mass `e`.
///
/// # Errors
/// Refuses mismatched sizes and a defective mode (`lᴴ E r` vanishes relative to `|l| |E r|`).
pub fn participation_factors(
    left: &[c64],
    right: &[c64],
    e: &[f64],
    n: usize,
) -> Result<Vec<f64>, String> {
    if left.len() != n || right.len() != n || e.len() != n * n {
        return Err(format!(
            "participation needs vectors of length {n} and an {n}x{n} mass matrix"
        ));
    }
    let er: Vec<c64> = (0..n)
        .map(|i| (0..n).map(|j| right[j] * e[i * n + j]).sum())
        .collect();
    let terms: Vec<c64> = left.iter().zip(&er).map(|(l, x)| l.conj() * x).collect();
    let pairing: c64 = terms.iter().sum();
    if pairing.norm() <= DEFECTIVE * norm(left) * norm(&er) {
        return Err("a defective mode (left and right vectors E-orthogonal, a Jordan block): its participation \
                    needs the spectral projector of its chain"
            .into());
    }
    Ok(terms.iter().map(|t| (t / pairing).re).collect())
}

/// Finite modes of the row-major `n x n` pencil `(A, E)` with the participation of every state.
///
/// # Errors
/// Refuses what `generalized_modes` refuses and any defective finite mode.
pub fn modal_participation(
    a: &[f64],
    e: &[f64],
    n: usize,
) -> Result<Vec<ModalParticipation>, String> {
    let c = |v: [f64; 2]| c64::new(v[0], v[1]);
    let mut modes = Vec::new();
    for mode in generalized_modes(a, e, n)? {
        let (alpha, beta) = (c(mode.alpha), c(mode.beta));
        if beta.norm() <= INFINITE * alpha.norm() {
            continue;
        }
        let left: Vec<c64> = mode.left.into_iter().map(c).collect();
        let right: Vec<c64> = mode.right.into_iter().map(c).collect();
        modes.push(ModalParticipation {
            eigenvalue: alpha / beta,
            factors: participation_factors(&left, &right, e, n)?,
        });
    }
    Ok(modes)
}
