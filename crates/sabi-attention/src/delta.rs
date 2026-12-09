//! Additive linear delta engine, 2-pass rename-safe pairing, and closed-loop trajectory
//! classification (`CLEAN`, `CONVERGING`, `STEADY`, `OSCILLATING`, `BALLOON_SQUEEZE`,
//! `OBJECTIVE_ESCALATION`, `BUDGET_REGRESSION`).

use std::collections::{BTreeMap, BTreeSet};

use crate::dual_head::{AttentionVerdict, DualHeadModel, VerdictAction};
use crate::schema::FeatureBag;

/// Threshold above which `added_energy / resolved_energy` signals a balloon squeeze.
pub const BALLOON_SQUEEZE_RATIO: f64 = 1.5;

/// Snapshot of a single symbol's extracted 4-scale feature bag at a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolSnapshot {
    /// Stable frame identifier (for example `sync:demo_actor::Vault`).
    pub frame_id: String,
    /// Owning crate name.
    pub crate_name: String,
    /// Canonical symbol path (for example `turn::asked::Asked`).
    pub symbol: String,
    /// Four-scale feature bag (`body`, `type`, `graph`, `cost`).
    pub features: FeatureBag,
}

/// High-level closed-loop trajectory verdict between two checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajectoryVerdict {
    /// Zero open hazards in the current checkpoint and no budget regressions.
    Clean,
    /// Total additive energy decreased strictly without objective escalation or budget regressions.
    Converging,
    /// No net increase in additive energy and zero regressions.
    Steady,
    /// Energy reversed direction across consecutive checkpoints (agent thrashing).
    Oscillating,
    /// Resolving existing warnings spawned >= 1.5x new additive energy elsewhere.
    BalloonSqueeze,
    /// Frozen objective safety-floor energy increased strictly.
    ObjectiveEscalation,
    /// One or more explicit Seam Budgets were newly violated.
    BudgetRegression,
}

impl TrajectoryVerdict {
    /// Returns the canonical wire label for this trajectory verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "CLEAN",
            Self::Converging => "CONVERGING",
            Self::Steady => "STEADY",
            Self::Oscillating => "OSCILLATING",
            Self::BalloonSqueeze => "BALLOON_SQUEEZE",
            Self::ObjectiveEscalation => "OBJECTIVE_ESCALATION",
            Self::BudgetRegression => "BUDGET_REGRESSION",
        }
    }
}

/// Per-symbol delta between `before` and `after` checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct SymbolDelta {
    pub frame_id: String,
    pub symbol: String,
    pub before_objective_energy: f64,
    pub after_objective_energy: f64,
    pub before_taste_energy: f64,
    pub after_taste_energy: f64,
    pub after_verdict: Option<AttentionVerdict>,
}

/// Complete additive linear delta report between two checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaReport {
    pub before_objective_energy: f64,
    pub after_objective_energy: f64,
    pub before_taste_energy: f64,
    pub after_taste_energy: f64,
    pub resolved_energy: f64,
    pub added_energy: f64,
    pub squeeze_ratio: Option<f64>,
    pub budget_regressions: usize,
    pub open_block_count: usize,
    pub open_ask_count: usize,
    pub open_novel_count: usize,
    pub verdict: TrajectoryVerdict,
    pub symbol_deltas: Vec<SymbolDelta>,
}

fn leaf_symbol(symbol: &str) -> &str {
    symbol.rsplit("::").next().unwrap_or(symbol)
}

/// Pairs `before` and `after` snapshots in two deterministic passes:
/// 1. Exact `(crate_name, frame_id)` matches first.
/// 2. Unmatched entries with a unique `(crate_name, leaf_symbol)` pair (handling submodule moves
///    like `turn::Asked -> turn::asked::Asked` without creating fake energy churn).
fn pair_snapshots<'a>(
    before: &'a [SymbolSnapshot],
    after: &'a [SymbolSnapshot],
) -> Vec<(Option<&'a SymbolSnapshot>, Option<&'a SymbolSnapshot>)> {
    let mut pairs = Vec::new();
    let mut matched_before = vec![false; before.len()];
    let mut matched_after = vec![false; after.len()];

    let mut after_by_exact: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    for (idx, item) in after.iter().enumerate() {
        after_by_exact
            .entry((item.crate_name.as_str(), item.frame_id.as_str()))
            .or_default()
            .push(idx);
    }

    for (b_idx, b_item) in before.iter().enumerate() {
        if let Some(candidates) = after_by_exact.get(&(b_item.crate_name.as_str(), b_item.frame_id.as_str()))
            && let Some(&a_idx) = candidates.iter().find(|&&i| !matched_after[i])
        {
            matched_before[b_idx] = true;
            matched_after[a_idx] = true;
            pairs.push((Some(b_item), Some(&after[a_idx])));
        }
    }

    // Pass 2: pair unmatched unique `(crate_name, leaf_symbol)` renames/moves.
    let mut unmatched_before_by_leaf: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    for (b_idx, b_item) in before.iter().enumerate() {
        if !matched_before[b_idx] {
            unmatched_before_by_leaf
                .entry((b_item.crate_name.as_str(), leaf_symbol(&b_item.symbol)))
                .or_default()
                .push(b_idx);
        }
    }
    let mut unmatched_after_by_leaf: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    for (a_idx, a_item) in after.iter().enumerate() {
        if !matched_after[a_idx] {
            unmatched_after_by_leaf
                .entry((a_item.crate_name.as_str(), leaf_symbol(&a_item.symbol)))
                .or_default()
                .push(a_idx);
        }
    }

    for (key, b_indices) in &unmatched_before_by_leaf {
        if b_indices.len() == 1
            && let Some(a_indices) = unmatched_after_by_leaf.get(key)
            && a_indices.len() == 1
        {
            let b_idx = b_indices[0];
            let a_idx = a_indices[0];
            matched_before[b_idx] = true;
            matched_after[a_idx] = true;
            pairs.push((Some(&before[b_idx]), Some(&after[a_idx])));
        }
    }

    for (b_idx, b_item) in before.iter().enumerate() {
        if !matched_before[b_idx] {
            pairs.push((Some(b_item), None));
        }
    }
    for (a_idx, a_item) in after.iter().enumerate() {
        if !matched_after[a_idx] {
            pairs.push((None, Some(a_item)));
        }
    }

    pairs
}

fn detects_oscillation(history_totals: &[f64], current_total: f64) -> bool {
    if history_totals.len() < 2 {
        return false;
    }
    let mut series = Vec::with_capacity(history_totals.len() + 1);
    series.extend_from_slice(history_totals);
    series.push(current_total);

    let mut sign_flips = 0usize;
    let mut prev_sign: i8 = 0;
    for window in series.windows(2) {
        let diff = window[1] - window[0];
        if diff.abs() < 0.25 {
            continue;
        }
        let sign = if diff > 0.0 { 1 } else { -1 };
        if prev_sign != 0 && sign != prev_sign {
            sign_flips += 1;
        }
        prev_sign = sign;
    }
    sign_flips >= 2
}

#[allow(clippy::too_many_arguments)]
fn classify_trajectory(
    budget_regressions: usize,
    obj_delta: f64,
    total_delta: f64,
    squeeze_ratio: Option<f64>,
    history_totals: &[f64],
    after_total: f64,
    after_obj_total: f64,
    open_count: usize,
) -> TrajectoryVerdict {
    if budget_regressions > 0 {
        TrajectoryVerdict::BudgetRegression
    } else if obj_delta > 0.25 {
        TrajectoryVerdict::ObjectiveEscalation
    } else if squeeze_ratio.is_some_and(|ratio| ratio >= BALLOON_SQUEEZE_RATIO) && total_delta > 0.25
    {
        TrajectoryVerdict::BalloonSqueeze
    } else if detects_oscillation(history_totals, after_total) {
        TrajectoryVerdict::Oscillating
    } else if open_count == 0 && after_obj_total <= 0.01 {
        TrajectoryVerdict::Clean
    } else if total_delta < -0.25 {
        TrajectoryVerdict::Converging
    } else {
        TrajectoryVerdict::Steady
    }
}

/// Computes an additive, rename-safe [`DeltaReport`] between `before` and `after` snapshots.
///
/// `history_totals` optionally supplies total `(objective + taste)` energies from prior compiling
/// checkpoints to detect oscillation across turns (`v0 -> v1 -> v2 -> v3`).
#[must_use]
pub fn compute_delta(
    model: &DualHeadModel,
    before: &[SymbolSnapshot],
    after: &[SymbolSnapshot],
    history_totals: &[f64],
    budget_failed_frames: &BTreeSet<String>,
) -> DeltaReport {
    let paired = pair_snapshots(before, after);

    let mut before_obj_total = 0.0;
    let mut after_obj_total = 0.0;
    let mut before_taste_total = 0.0;
    let mut after_taste_total = 0.0;
    let mut resolved_energy = 0.0;
    let mut added_energy = 0.0;
    let mut open_block_count = 0usize;
    let mut open_ask_count = 0usize;
    let mut open_novel_count = 0usize;
    let mut symbol_deltas = Vec::with_capacity(paired.len());

    for (b_opt, a_opt) in paired {
        let (b_obj, b_taste) = b_opt.map_or((0.0, 0.0), |snap| {
            (
                model.objective.hazard_energy(&snap.features),
                model.taste.evaluate(&snap.features).energy,
            )
        });
        let (a_obj, a_taste, a_verdict) = a_opt.map_or((0.0, 0.0, None), |snap| {
            let budget_fail = budget_failed_frames.contains(&snap.frame_id);
            let verdict = model.evaluate(&snap.features, budget_fail);
            let taste_energy = model.taste.evaluate(&snap.features).energy;
            match verdict.action {
                VerdictAction::Block => open_block_count += 1,
                VerdictAction::Ask => open_ask_count += 1,
                VerdictAction::Novel => open_novel_count += 1,
                VerdictAction::BudgetFail | VerdictAction::Silent => {}
            }
            (verdict.objective_energy, taste_energy, Some(verdict))
        });

        before_obj_total += b_obj;
        after_obj_total += a_obj;
        before_taste_total += b_taste;
        after_taste_total += a_taste;

        let b_sum = b_obj + b_taste;
        let a_sum = a_obj + a_taste;
        if a_sum > b_sum {
            added_energy += a_sum - b_sum;
        } else {
            resolved_energy += b_sum - a_sum;
        }

        let (frame_id, symbol) = match (a_opt, b_opt) {
            (Some(a), _) => (a.frame_id.clone(), a.symbol.clone()),
            (None, Some(b)) => (b.frame_id.clone(), b.symbol.clone()),
            (None, None) => continue,
        };
        symbol_deltas.push(SymbolDelta {
            frame_id,
            symbol,
            before_objective_energy: b_obj,
            after_objective_energy: a_obj,
            before_taste_energy: b_taste,
            after_taste_energy: a_taste,
            after_verdict: a_verdict,
        });
    }

    let budget_regressions = budget_failed_frames.len();
    let squeeze_ratio = if resolved_energy > 0.05 && added_energy > 0.05 {
        Some(added_energy / resolved_energy)
    } else {
        None
    };

    let before_total = before_obj_total + before_taste_total;
    let after_total = after_obj_total + after_taste_total;
    let verdict = classify_trajectory(
        budget_regressions,
        after_obj_total - before_obj_total,
        after_total - before_total,
        squeeze_ratio,
        history_totals,
        after_total,
        after_obj_total,
        open_block_count + open_ask_count + open_novel_count,
    );

    DeltaReport {
        before_objective_energy: before_obj_total,
        after_objective_energy: after_obj_total,
        before_taste_energy: before_taste_total,
        after_taste_energy: after_taste_total,
        resolved_energy,
        added_energy,
        squeeze_ratio,
        budget_regressions,
        open_block_count,
        open_ask_count,
        open_novel_count,
        verdict,
        symbol_deltas,
    }
}
