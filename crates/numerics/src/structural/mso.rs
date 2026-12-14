//! Minimally Structurally Overdetermined (MSO) sets, minimal additional sensor placement, and
//! cost-vs-diagnosability sensor-set Pareto fronts on sparse bipartite structural models.
//!
//! * [`mso_sets`]: enumerates every Minimally Structurally Overdetermined equation subset
//!   (Krysander, Aslund & Nyberg 2008) using an iterative Dulmage-Mendelsohn branch-and-prune search.
//! * [`structural_diagnosability`]: evaluates structural fault detectability (`M+`) and pairwise
//!   isolability (`(M \ E_fj)+`) directly from [`dulmage_mendelsohn`].
//! * [`minimal_additional_sensors`]: finds all inclusion-minimal subsets of candidate measured
//!   unknowns achieving full structural detectability (or full detectability and pairwise isolability;
//!   Krysander & Frisk 2008).
//! * [`sensor_pareto_front`]: computes the exact non-dominated Pareto front minimizing total sensor
//!   cost while maximizing `(detectable_count, isolable_pairs)`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use super::dm::dulmage_mendelsohn;
use super::graph::{Bipartite, StructureError};

/// Default upper bound on MSO equation sets enumerated by [`mso_sets`].
pub const DEFAULT_MAX_MSO_SETS: usize = 100_000;

/// Maximum exact sensor-subset evaluations admitted by [`sensor_pareto_front`] and [`minimal_additional_sensors`].
pub const MAX_EXACT_SENSOR_SUBSETS: usize = 1 << 18;

/// Compute `sum_{k=0..=cap} C(n, k)`, returning `None` if it exceeds `limit`.
fn bounded_subset_count(n: usize, cap: usize, limit: usize) -> Option<usize> {
    let mut total = 1usize; // k = 0 (empty subset)
    if total > limit {
        return None;
    }
    let mut binom = 1u128;
    let limit_u128 = limit as u128;
    for k in 1..=cap.min(n) {
        binom = binom.checked_mul((n - k + 1) as u128)? / (k as u128);
        let next = (total as u128).checked_add(binom)?;
        if next > limit_u128 {
            return None;
        }
        total = usize::try_from(next).ok()?;
    }
    Some(total)
}

/// Structural fault detectability and pairwise isolability summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosabilitySummary {
    /// `detectable[f]` is `true` iff at least one equation affected by fault `f` lies in `M+`.
    pub detectable: Vec<bool>,
    /// `isolable[i][j]` is `true` iff fault `i` is structurally isolable from fault `j`.
    pub isolable: Vec<Vec<bool>>,
    /// Number of structurally detectable faults.
    pub detectable_count: usize,
    /// Number of ordered distinct fault pairs `(i, j)` (`i != j`) where `i` is isolable from `j`.
    pub isolable_pairs: usize,
}

/// One candidate sensor measuring unknown column `unknown` at non-negative `cost`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorCandidate {
    /// Unknown (column) index measured by this sensor.
    pub unknown: usize,
    /// Non-negative finite sensor cost.
    pub cost: f64,
}

/// One non-dominated point on the sensor-set cost vs. diagnosability Pareto front.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorFrontPoint {
    /// Sorted measured unknown indices selected in this sensor set.
    pub sensors: Vec<usize>,
    /// Total cost of the selected sensors.
    pub total_cost: f64,
    /// Number of structurally detectable faults achieved.
    pub detectable_count: usize,
    /// Number of ordered distinct isolable fault pairs achieved.
    pub isolable_pairs: usize,
}

/// Reason a sensor-selection or Pareto-front request was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum SensorSelectionError {
    /// Underlying bipartite or index refusal.
    Structure(StructureError),
    /// A candidate sensor has a negative or non-finite cost.
    InvalidCost {
        /// Unknown index of the candidate.
        unknown: usize,
        /// The rejected cost value.
        cost: f64,
    },
    /// The same unknown index appears more than once in `candidates`.
    DuplicateCandidate {
        /// Repeated unknown index.
        unknown: usize,
    },
}

impl fmt::Display for SensorSelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Structure(err) => write!(f, "{err}"),
            Self::InvalidCost { unknown, cost } => {
                write!(f, "sensor candidate for unknown {unknown} has invalid cost {cost} (must be finite and >= 0)")
            }
            Self::DuplicateCandidate { unknown } => {
                write!(f, "duplicate sensor candidate for unknown {unknown}")
            }
        }
    }
}

impl std::error::Error for SensorSelectionError {}

impl From<StructureError> for SensorSelectionError {
    fn from(err: StructureError) -> Self {
        Self::Structure(err)
    }
}

/// Extract the overdetermined equation rows `M+` of the induced subgraph over `subset`, sorted ascending.
fn overdetermined_rows(graph: &Bipartite, subset: &[usize]) -> Vec<usize> {
    if subset.is_empty() {
        return Vec::new();
    }
    let mut col_map: HashMap<usize, usize> = HashMap::new();
    let mut sub_rows = Vec::new();
    let mut sub_cols = Vec::new();
    for (local_r, &orig_r) in subset.iter().enumerate() {
        for &orig_c in graph.row(orig_r) {
            let next_id = col_map.len();
            let local_c = *col_map.entry(orig_c).or_insert(next_id);
            sub_rows.push(local_r);
            sub_cols.push(local_c);
        }
    }
    let Ok(sub) = Bipartite::from_incidence(subset.len(), col_map.len(), &sub_rows, &sub_cols)
    else {
        return Vec::new();
    };
    let dm = dulmage_mendelsohn(&sub);
    let over_end = dm.row_bounds[1];
    let mut out: Vec<usize> = dm.row_order[..over_end]
        .iter()
        .map(|&local_r| subset[local_r])
        .collect();
    out.sort_unstable();
    out
}

/// Count distinct unknown columns touched by equation rows `subset`.
fn touched_col_count(graph: &Bipartite, subset: &[usize]) -> usize {
    let mut seen: HashSet<usize> = HashSet::new();
    for &row in subset {
        for &col in graph.row(row) {
            seen.insert(col);
        }
    }
    seen.len()
}

/// Enumerate all Minimally Structurally Overdetermined (MSO) equation subsets of `graph`, sorted ascending.
///
/// Every returned subset `M` satisfies `M = M+`, structural redundancy `|M| - |V(M)| == 1`, and has no
/// proper non-empty overdetermined subset (Krysander, Aslund & Nyberg 2008). Enumeration stops with
/// [`StructureError::SearchLimitExceeded`] if more than `limit = max_sets.unwrap_or(DEFAULT_MAX_MSO_SETS)` distinct
/// MSO sets would be collected, or if the branch-and-prune stack visits more than `limit.saturating_mul(64).max(16)`
/// PSO frames (bounding exponential search on high-redundancy blocks even before MSOs are emitted).
///
/// # Errors
/// Returns [`StructureError::SearchLimitExceeded`] when the MSO count or visited-frame budget exceeds its cap.
pub fn mso_sets(
    graph: &Bipartite,
    max_sets: Option<usize>,
) -> Result<Vec<Vec<usize>>, StructureError> {
    const VISITS_PER_SET: usize = 64;
    const MIN_VISIT_BUDGET: usize = 16;

    let limit = max_sets.unwrap_or(DEFAULT_MAX_MSO_SETS);
    let visit_limit = limit.saturating_mul(VISITS_PER_SET).max(MIN_VISIT_BUDGET);
    let all_rows: Vec<usize> = (0..graph.n_rows()).collect();
    let root = overdetermined_rows(graph, &all_rows);
    if root.is_empty() {
        return Ok(Vec::new());
    }

    let mut found: BTreeSet<Vec<usize>> = BTreeSet::new();
    // Iterative stack frames: (current PSO equation set M, required rows R that must stay in M).
    let mut stack: Vec<(Vec<usize>, HashSet<usize>)> = vec![(root, HashSet::new())];
    let mut visited: usize = 0;

    while let Some((current, mut required)) = stack.pop() {
        visited += 1;
        if visited > visit_limit {
            return Err(StructureError::SearchLimitExceeded {
                search: "mso_sets",
                limit: visit_limit,
                door: "pass a larger max_sets cap or decompose the overdetermined block",
            });
        }
        let cols = touched_col_count(graph, &current);
        let redundancy = current.len().saturating_sub(cols);
        if redundancy == 0 {
            continue;
        }
        if redundancy == 1 {
            if found.insert(current) && found.len() > limit {
                return Err(StructureError::SearchLimitExceeded {
                    search: "mso_sets",
                    limit,
                    door: "pass a larger max_sets cap or decompose the overdetermined block",
                });
            }
            continue;
        }
        let removable: Vec<usize> = current
            .iter()
            .copied()
            .filter(|row| !required.contains(row))
            .collect();
        for eq in removable {
            let reduced: Vec<usize> = current.iter().copied().filter(|&row| row != eq).collect();
            let next_pso = overdetermined_rows(graph, &reduced);
            if !next_pso.is_empty() {
                let next_set: HashSet<usize> = next_pso.iter().copied().collect();
                if required.iter().all(|req| next_set.contains(req)) {
                    stack.push((next_pso, required.clone()));
                }
            }
            required.insert(eq);
        }
    }

    Ok(found.into_iter().collect())
}

fn validate_fault_rows(graph: &Bipartite, fault_rows: &[Vec<usize>]) -> Result<(), StructureError> {
    let bound = graph.n_rows();
    for rows in fault_rows {
        for &row in rows {
            if row >= bound {
                return Err(StructureError::IndexOutOfRange {
                    axis: "row",
                    index: row,
                    bound,
                });
            }
        }
    }
    Ok(())
}

/// Evaluate structural fault detectability and pairwise isolability on `graph` with additional sensor
/// equations measuring `sensors` (each measuring one unknown column with zero fault incidence).
fn evaluate_with_sensors(
    graph: &Bipartite,
    fault_rows: &[Vec<usize>],
    sensors: &[usize],
) -> Result<DiagnosabilitySummary, StructureError> {
    let base_rows = graph.n_rows();
    let total_rows = base_rows + sensors.len();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    for r in 0..base_rows {
        for &c in graph.row(r) {
            rows.push(r);
            cols.push(c);
        }
    }
    for (offset, &unknown) in sensors.iter().enumerate() {
        rows.push(base_rows + offset);
        cols.push(unknown);
    }
    let aug = Bipartite::from_incidence(total_rows, graph.n_cols(), &rows, &cols)?;

    let all_rows: Vec<usize> = (0..total_rows).collect();
    let over_all: HashSet<usize> = overdetermined_rows(&aug, &all_rows).into_iter().collect();
    let n_faults = fault_rows.len();
    let detectable: Vec<bool> = fault_rows
        .iter()
        .map(|eqs| eqs.iter().any(|eq| over_all.contains(eq)))
        .collect();

    let mut isolable = vec![vec![false; n_faults]; n_faults];
    let mut isolable_pairs = 0usize;
    for (fj, fj_eqs) in fault_rows.iter().enumerate() {
        let excluded: HashSet<usize> = fj_eqs.iter().copied().collect();
        let kept: Vec<usize> = (0..total_rows)
            .filter(|row| !excluded.contains(row))
            .collect();
        let over_without_fj: HashSet<usize> =
            overdetermined_rows(&aug, &kept).into_iter().collect();
        for (fi, fi_eqs) in fault_rows.iter().enumerate() {
            if fi == fj {
                isolable[fi][fj] = true;
                continue;
            }
            if fi_eqs.iter().any(|eq| over_without_fj.contains(eq)) {
                isolable[fi][fj] = true;
                isolable_pairs += 1;
            }
        }
    }
    let detectable_count = detectable.iter().filter(|&&flag| flag).count();

    Ok(DiagnosabilitySummary {
        detectable,
        isolable,
        detectable_count,
        isolable_pairs,
    })
}

/// Compute structural fault detectability and pairwise isolability of `graph` for `fault_rows`.
///
/// # Errors
/// Returns [`StructureError::IndexOutOfRange`] if any equation index in `fault_rows` is outside `0..graph.n_rows()`.
pub fn structural_diagnosability(
    graph: &Bipartite,
    fault_rows: &[Vec<usize>],
) -> Result<DiagnosabilitySummary, StructureError> {
    validate_fault_rows(graph, fault_rows)?;
    evaluate_with_sensors(graph, fault_rows, &[])
}

fn meets_goal(summary: &DiagnosabilitySummary, n_faults: usize, require_isolability: bool) -> bool {
    let full_detect = summary.detectable_count == n_faults;
    if !require_isolability {
        return full_detect;
    }
    let full_pairs = n_faults.saturating_mul(n_faults.saturating_sub(1));
    full_detect && summary.isolable_pairs == full_pairs
}

fn is_superset(candidate: &[usize], existing: &[usize]) -> bool {
    existing
        .iter()
        .all(|item| candidate.binary_search(item).is_ok())
}

/// Enumerate all inclusion-minimal subsets of `candidates` achieving full structural detectability
/// (and full pairwise isolability when `require_isolability` is `true`).
///
/// Uses an iterative level-by-level search up to `max_sensors` (default `candidates.len()`), pruning
/// supersets of any already-found minimal sensor set.
///
/// # Errors
/// Returns [`StructureError::IndexOutOfRange`] if any fault row or candidate unknown is out of bounds.
pub fn minimal_additional_sensors(
    graph: &Bipartite,
    fault_rows: &[Vec<usize>],
    candidates: &[usize],
    require_isolability: bool,
    max_sensors: Option<usize>,
) -> Result<Vec<Vec<usize>>, StructureError> {
    validate_fault_rows(graph, fault_rows)?;
    let n_cols = graph.n_cols();
    let mut unique: Vec<usize> = Vec::with_capacity(candidates.len());
    for &col in candidates {
        if col >= n_cols {
            return Err(StructureError::IndexOutOfRange {
                axis: "column",
                index: col,
                bound: n_cols,
            });
        }
        unique.push(col);
    }
    unique.sort_unstable();
    unique.dedup();

    let n_faults = fault_rows.len();
    let baseline = evaluate_with_sensors(graph, fault_rows, &[])?;
    if meets_goal(&baseline, n_faults, require_isolability) {
        return Ok(vec![Vec::new()]);
    }

    let cap = max_sensors.unwrap_or(unique.len()).min(unique.len());
    if bounded_subset_count(unique.len(), cap, MAX_EXACT_SENSOR_SUBSETS).is_none() {
        return Err(StructureError::SearchLimitExceeded {
            search: "minimal_additional_sensors",
            limit: MAX_EXACT_SENSOR_SUBSETS,
            door: "pass a smaller max_sensors cap or narrow candidates",
        });
    }
    let mut minimal: Vec<Vec<usize>> = Vec::new();
    let mut frontier: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new())];

    for _depth in 1..=cap {
        let mut next_frontier: Vec<(usize, Vec<usize>)> = Vec::new();
        for (start, prefix) in frontier {
            for (offset, &unknown) in unique[start..].iter().enumerate() {
                let mut subset = prefix.clone();
                subset.push(unknown);
                if minimal.iter().any(|found| is_superset(&subset, found)) {
                    continue;
                }
                let summary = evaluate_with_sensors(graph, fault_rows, &subset)?;
                if meets_goal(&summary, n_faults, require_isolability) {
                    minimal.push(subset);
                } else {
                    next_frontier.push((start + offset + 1, subset));
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        frontier = next_frontier;
    }

    Ok(minimal)
}

fn dominates(lhs: &SensorFrontPoint, rhs: &SensorFrontPoint) -> bool {
    let no_worse = lhs.total_cost <= rhs.total_cost
        && lhs.detectable_count >= rhs.detectable_count
        && lhs.isolable_pairs >= rhs.isolable_pairs;
    let strictly_better = lhs.total_cost < rhs.total_cost
        || lhs.detectable_count > rhs.detectable_count
        || lhs.isolable_pairs > rhs.isolable_pairs;
    no_worse && strictly_better
}

/// Compute the exact non-dominated sensor-set Pareto front minimizing `total_cost` while maximizing
/// `(detectable_count, isolable_pairs)`.
///
/// Evaluates sensor subsets up to cardinality `max_sensors` (default `candidates.len()`), including
/// the empty baseline set, and returns Pareto-optimal sets sorted by ascending `total_cost`.
///
/// # Errors
/// Returns [`SensorSelectionError`] for out-of-range row/unknown indices, duplicate candidate unknowns,
/// or negative/non-finite sensor costs.
pub fn sensor_pareto_front(
    graph: &Bipartite,
    fault_rows: &[Vec<usize>],
    candidates: &[SensorCandidate],
    max_sensors: Option<usize>,
) -> Result<Vec<SensorFrontPoint>, SensorSelectionError> {
    validate_fault_rows(graph, fault_rows)?;
    let n_cols = graph.n_cols();
    let mut seen: HashSet<usize> = HashSet::with_capacity(candidates.len());
    let mut sorted: Vec<SensorCandidate> = Vec::with_capacity(candidates.len());
    for &cand in candidates {
        if cand.unknown >= n_cols {
            return Err(StructureError::IndexOutOfRange {
                axis: "column",
                index: cand.unknown,
                bound: n_cols,
            }
            .into());
        }
        if !cand.cost.is_finite() || cand.cost < 0.0 {
            return Err(SensorSelectionError::InvalidCost {
                unknown: cand.unknown,
                cost: cand.cost,
            });
        }
        if !seen.insert(cand.unknown) {
            return Err(SensorSelectionError::DuplicateCandidate {
                unknown: cand.unknown,
            });
        }
        sorted.push(cand);
    }
    sorted.sort_by_key(|cand| cand.unknown);

    let cap = max_sensors.unwrap_or(sorted.len()).min(sorted.len());
    if bounded_subset_count(sorted.len(), cap, MAX_EXACT_SENSOR_SUBSETS).is_none() {
        return Err(StructureError::SearchLimitExceeded {
            search: "sensor_pareto_front",
            limit: MAX_EXACT_SENSOR_SUBSETS,
            door: "pass a smaller max_sensors cap or narrow candidates",
        }
        .into());
    }
    let mut evaluated: Vec<SensorFrontPoint> = Vec::new();
    // Iterative subset enumeration up to `cap`.
    let mut stack: Vec<(usize, Vec<usize>, f64)> = vec![(0, Vec::new(), 0.0)];
    while let Some((start, subset, cost)) = stack.pop() {
        let summary = evaluate_with_sensors(graph, fault_rows, &subset)?;
        evaluated.push(SensorFrontPoint {
            sensors: subset.clone(),
            total_cost: cost,
            detectable_count: summary.detectable_count,
            isolable_pairs: summary.isolable_pairs,
        });
        if subset.len() < cap {
            for idx in (start..sorted.len()).rev() {
                let mut next = subset.clone();
                next.push(sorted[idx].unknown);
                stack.push((idx + 1, next, cost + sorted[idx].cost));
            }
        }
    }

    let mut front: Vec<SensorFrontPoint> = evaluated
        .iter()
        .filter(|point| !evaluated.iter().any(|other| dominates(other, point)))
        .cloned()
        .collect();
    front.sort_by(|lhs, rhs| {
        lhs.total_cost
            .total_cmp(&rhs.total_cost)
            .then_with(|| rhs.detectable_count.cmp(&lhs.detectable_count))
            .then_with(|| rhs.isolable_pairs.cmp(&lhs.isolable_pairs))
            .then_with(|| lhs.sensors.cmp(&rhs.sensors))
    });
    Ok(front)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mso_sets_enumerates_exact_minimal_overdetermined_subsets() {
        // Four equations over two unknowns (x0, x1):
        //   e0: x0, e1: x0 + x1, e2: x1, e3: x0 + x1.
        // Every 2-equation subset has at most 2 equations in 1 or 2 unknowns (square or underdetermined),
        // and every 3-equation triple touches both unknowns with structural redundancy phi = 3 - 2 = 1
        // and no proper overdetermined subset; thus all four triples are MSO sets.
        let graph = Bipartite::from_incidence(4, 2, &[0, 1, 1, 2, 3, 3], &[0, 0, 1, 1, 0, 1])
            .expect("valid bipartite");
        let msos = mso_sets(&graph, None).expect("within MSO cap");
        assert_eq!(
            msos,
            vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 2, 3], vec![1, 2, 3]]
        );
        for mso in &msos {
            assert_eq!(mso.len() - touched_col_count(&graph, mso), 1);
            assert_eq!(overdetermined_rows(&graph, mso), *mso);
            // Minimality: dropping any single equation leaves no overdetermined part.
            for &eq in mso {
                let smaller: Vec<usize> = mso.iter().copied().filter(|&r| r != eq).collect();
                assert_eq!(overdetermined_rows(&graph, &smaller), Vec::<usize>::new());
            }
        }
        // Explicit cap refuses once more than max_sets MSO sets are encountered.
        let capped = mso_sets(&graph, Some(2)).expect_err("cap of 2 refuses 4 MSO sets");
        assert!(matches!(
            capped,
            StructureError::SearchLimitExceeded {
                search: "mso_sets",
                limit: 2,
                ..
            }
        ));
    }

    #[test]
    fn mso_sets_returns_empty_for_square_and_underdetermined_models() {
        let square = Bipartite::from_incidence(2, 2, &[0, 1], &[0, 1]).expect("valid");
        assert_eq!(
            mso_sets(&square, None).expect("valid"),
            Vec::<Vec<usize>>::new()
        );
        let under = Bipartite::from_incidence(1, 2, &[0, 0], &[0, 1]).expect("valid");
        assert_eq!(
            mso_sets(&under, None).expect("valid"),
            Vec::<Vec<usize>>::new()
        );
    }

    #[test]
    fn minimal_additional_sensors_and_pareto_front_distinguish_detectability_and_isolability() {
        // Two-state chain: e0(x0) affected by f0, e1(x0, x1) affected by f1 (square: 2 eqs, 2 unknowns).
        // Baseline: M+ is empty (0 detectable, 0 isolable pairs).
        // Adding sensor on x0 (cost 1.0): M+ = {e0, s0}; f0 is detectable AND isolable from f1
        // because e1 is outside {e0, s0}, while f1 is not detectable -> (1 det, 1 iso pair).
        // Adding sensor on x1 (cost 2.0): {e0, e1, s1} is M+ -> both f0 and f1 detectable (2 det),
        // but removing either e0 or e1 destroys M+ -> 0 isolable pairs!
        // Adding both {x0, x1} (cost 3.0): both detectable AND both mutually isolable (2 det, 2 iso pairs)!
        let graph = Bipartite::from_incidence(2, 2, &[0, 1, 1], &[0, 0, 1]).expect("valid");
        let faults = vec![vec![0], vec![1]];

        let base = structural_diagnosability(&graph, &faults).expect("valid");
        assert_eq!(base.detectable_count, 0);
        assert_eq!(base.isolable_pairs, 0);

        let det_sets =
            minimal_additional_sensors(&graph, &faults, &[0, 1], false, None).expect("det");
        assert_eq!(det_sets, vec![vec![1]]);

        let iso_sets =
            minimal_additional_sensors(&graph, &faults, &[0, 1], true, None).expect("iso");
        assert_eq!(iso_sets, vec![vec![0, 1]]);

        let front = sensor_pareto_front(
            &graph,
            &faults,
            &[
                SensorCandidate {
                    unknown: 0,
                    cost: 1.0,
                },
                SensorCandidate {
                    unknown: 1,
                    cost: 2.0,
                },
            ],
            None,
        )
        .expect("front");
        assert_eq!(front.len(), 4);
        assert_eq!(front[0].sensors, Vec::<usize>::new());
        assert_eq!((front[0].detectable_count, front[0].isolable_pairs), (0, 0));
        assert_eq!(front[1].sensors, vec![0]);
        assert_eq!((front[1].detectable_count, front[1].isolable_pairs), (1, 1));
        assert_eq!(front[2].sensors, vec![1]);
        assert_eq!((front[2].detectable_count, front[2].isolable_pairs), (2, 0));
        assert_eq!(front[3].sensors, vec![0, 1]);
        assert_eq!((front[3].detectable_count, front[3].isolable_pairs), (2, 2));

        // On a symmetric 2x2 fully coupled block e0(x0, x1), e1(x0, x1), measuring x0 or x1 alone
        // yields identical (2 det, 0 iso), so the more expensive single sensor {0} (cost 5.0)
        // is strictly dominated by {1} (cost 2.0) and excluded from the Pareto front.
        let symmetric =
            Bipartite::from_incidence(2, 2, &[0, 0, 1, 1], &[0, 1, 0, 1]).expect("valid");
        let dominated_front = sensor_pareto_front(
            &symmetric,
            &faults,
            &[
                SensorCandidate {
                    unknown: 0,
                    cost: 5.0,
                },
                SensorCandidate {
                    unknown: 1,
                    cost: 2.0,
                },
            ],
            None,
        )
        .expect("dominated front");
        // Non-dominated sets are [] (cost 0, det 0, iso 0), [1] (cost 2.0, det 2, iso 0), and
        // [0, 1] (cost 7.0, det 2, iso 2: removing either equation still leaves the remaining equation
        // plus both sensors overdetermined). Single sensor [0] (cost 5.0, det 2, iso 0) is dominated by [1].
        assert_eq!(dominated_front.len(), 3);
        assert!(dominated_front.iter().all(|pt| pt.sensors != vec![0]));
        assert_eq!(dominated_front[0].sensors, Vec::<usize>::new());
        assert_eq!(dominated_front[1].sensors, vec![1]);
        assert_eq!(dominated_front[2].sensors, vec![0, 1]);
        assert_eq!(
            (
                dominated_front[2].detectable_count,
                dominated_front[2].isolable_pairs
            ),
            (2, 2)
        );
    }

    #[test]
    fn sensor_pareto_front_refuses_invalid_candidates() {
        let graph = Bipartite::from_incidence(1, 1, &[0], &[0]).expect("valid");
        assert!(matches!(
            sensor_pareto_front(
                &graph,
                &[vec![0]],
                &[SensorCandidate {
                    unknown: 0,
                    cost: -1.0
                }],
                None
            ),
            Err(SensorSelectionError::InvalidCost { unknown: 0, .. })
        ));
        assert!(matches!(
            sensor_pareto_front(
                &graph,
                &[vec![0]],
                &[
                    SensorCandidate {
                        unknown: 0,
                        cost: 1.0
                    },
                    SensorCandidate {
                        unknown: 0,
                        cost: 2.0
                    },
                ],
                None
            ),
            Err(SensorSelectionError::DuplicateCandidate { unknown: 0 })
        ));
        assert!(matches!(
            sensor_pareto_front(
                &graph,
                &[vec![0]],
                &[SensorCandidate {
                    unknown: 2,
                    cost: 1.0
                }],
                None
            ),
            Err(SensorSelectionError::Structure(
                StructureError::IndexOutOfRange {
                    axis: "column",
                    index: 2,
                    bound: 1
                }
            ))
        ));
        // Unbounded enumeration over 20 candidates (2^20 > MAX_EXACT_SENSOR_SUBSETS) refuses naming max_sensors.
        let wide_rows: Vec<usize> = (0..20).collect();
        let wide_cols: Vec<usize> = (0..20).collect();
        let wide = Bipartite::from_incidence(20, 20, &wide_rows, &wide_cols).expect("valid");
        let wide_cands: Vec<SensorCandidate> = (0..20)
            .map(|u| SensorCandidate {
                unknown: u,
                cost: 1.0,
            })
            .collect();
        let err = sensor_pareto_front(&wide, &[vec![0]], &wide_cands, None)
            .expect_err("2^20 subsets exceeds exact search cap");
        assert!(matches!(
            err,
            SensorSelectionError::Structure(StructureError::SearchLimitExceeded {
                search: "sensor_pareto_front",
                ..
            })
        ));
        assert!(err.to_string().contains("max_sensors"));
    }
}
