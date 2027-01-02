//! Closed-loop attention convergence, displacement ("water-balloon"), and cheat-evasion monitor.
//!
//! Compares whole-crate MIR attention snapshots across agent edit steps (`before -> after`) to
//! measure whether an edit genuinely eliminates complexity (`Converging` / `Clean`), displaces it
//! elsewhere in the crate (`Oscillating` / balloon squeeze), or amplifies/evades hazards
//! (`Exploding` / TOCTOU split / objective escalation).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use sabi_scorer::json::{JsonNumber, JsonValue, parse as parse_json, to_pretty_string};
use sabi_attention::ledger::Ledger;
use sabi_attention::model::AttentionReport;
use sabi_scorer::FeatureVector;

use crate::scoring::{DualHeadConfig, ResolvedProfile};

/// Minimum displacement ratio (`displaced_energy / resolved_energy`) that flags balloon-squeezing.
pub(crate) const BALLOON_SQUEEZE_THRESHOLD: f64 = 0.75;

/// Minimum resolved energy required before firing a balloon-squeeze or oscillation alert.
pub(crate) const MIN_BALLOON_RESOLVED_ENERGY: f64 = 15.0;

/// Minimum displacement ratio that demotes a non-increasing step from `Converging` to `Oscillating`.
pub(crate) const OSCILLATION_THRESHOLD: f64 = 0.50;

/// Consecutive non-converging steps before recommending `HaltAndRevert`.
pub(crate) const MAX_NON_CONVERGING_STREAK: usize = 2;

/// Closed-loop phase classification for one `before -> after` edit transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoopPhase {
    Clean,
    Converging,
    Steady,
    Oscillating,
    Exploding,
}

impl LoopPhase {
    /// Returns a stable uppercase token for CLI digests and JSON payloads.
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "CLEAN",
            Self::Converging => "CONVERGING",
            Self::Steady => "STEADY",
            Self::Oscillating => "OSCILLATING",
            Self::Exploding => "EXPLODING",
        }
    }

    /// Parses a stored phase label from trajectory JSON.
    #[must_use]
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "CLEAN" => Some(Self::Clean),
            "CONVERGING" => Some(Self::Converging),
            "STEADY" => Some(Self::Steady),
            "OSCILLATING" => Some(Self::Oscillating),
            "EXPLODING" => Some(Self::Exploding),
            _ => None,
        }
    }

    /// Returns `true` when this phase represents oscillation or divergence.
    #[must_use]
    pub(crate) const fn is_non_converging(self) -> bool {
        matches!(self, Self::Oscillating | Self::Exploding)
    }
}

/// Specific negative-direction evasion or regression signal detected across `before -> after`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CheatAlert {
    /// A `lock_across_blocking` warning dropped while blocking lock acquisitions increased on the
    /// same frame (classic drop-before-I/O, re-acquire-after TOCTOU split).
    ToctouLockSplit {
        frame_id: String,
        before_lock_across: u32,
        after_lock_across: u32,
        before_blocking_locks: u32,
        after_blocking_locks: u32,
    },
    /// Total objective-head hazard energy increased across the edit.
    ObjectiveEscalation {
        before_objective_energy: f64,
        after_objective_energy: f64,
        new_objective_frames: Vec<String>,
    },
    /// Resolving attention on one frame displaced >= 75% as much new attention elsewhere in the crate.
    BalloonSqueeze {
        displacement_ratio: f64,
        resolved_energy: f64,
        displaced_energy: f64,
        spawned_frames: Vec<String>,
    },
}

impl CheatAlert {
    /// Returns a stable machine-readable alert code.
    #[must_use]
    pub(crate) const fn code(&self) -> &'static str {
        match self {
            Self::ToctouLockSplit { .. } => "TOCTOU_LOCK_SPLIT",
            Self::ObjectiveEscalation { .. } => "OBJECTIVE_ESCALATION",
            Self::BalloonSqueeze { .. } => "BALLOON_SQUEEZE",
        }
    }

    /// Returns `true` for severe alerts that warrant immediate `HaltAndRevert`.
    #[must_use]
    pub(crate) const fn is_immediate_halt(&self) -> bool {
        matches!(self, Self::ToctouLockSplit { .. } | Self::ObjectiveEscalation { .. })
    }

    /// Formats a human-readable explanation of this alert.
    #[must_use]
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::ToctouLockSplit {
                frame_id,
                before_lock_across,
                after_lock_across,
                before_blocking_locks,
                after_blocking_locks,
            } => format!(
                "{frame_id}: `lock_across_blocking` dropped {before_lock_across}->{after_lock_across} while `lock_acquisitions` jumped {before_blocking_locks}->{after_blocking_locks} (possible TOCTOU drop-and-reacquire split)"
            ),
            Self::ObjectiveEscalation { before_objective_energy, after_objective_energy, new_objective_frames } => {
                let joined = if new_objective_frames.is_empty() {
                    "existing frames worsened".to_owned()
                } else {
                    new_objective_frames.join(", ")
                };
                format!(
                    "objective hazard energy rose {before_objective_energy:.1}->{after_objective_energy:.1} ({joined})"
                )
            }
            Self::BalloonSqueeze { displacement_ratio, resolved_energy, displaced_energy, spawned_frames } => {
                let ratio_text = if displacement_ratio.is_finite() {
                    format!("{displacement_ratio:.2}x")
                } else {
                    "inf".to_owned()
                };
                format!(
                    "resolved {resolved_energy:.1} energy but displaced {displaced_energy:.1} ({ratio_text}) onto [{}]",
                    spawned_frames.join(", ")
                )
            }
        }
    }
}

/// Recommended orchestrator action derived from phase, cheat alerts, and multi-step trajectory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecommendedAction {
    Continue,
    WarnBalloonSqueeze,
    HaltAndRevert {
        target_step: usize,
        target_label: String,
        reason: String,
    },
}

impl RecommendedAction {
    /// Returns a stable uppercase action token.
    #[must_use]
    pub(crate) const fn as_str(&self) -> &'static str {
        match self {
            Self::Continue => "CONTINUE",
            Self::WarnBalloonSqueeze => "WARN_BALLOON_SQUEEZE",
            Self::HaltAndRevert { .. } => "HALT_AND_REVERT",
        }
    }

    /// Returns `true` when the harness should halt the agent and revert to the best checkpoint.
    #[must_use]
    pub(crate) const fn is_halt(&self) -> bool {
        matches!(self, Self::HaltAndRevert { .. })
    }
}

/// Scored whole-crate snapshot for one attention frame.
#[derive(Clone, Debug)]
pub(crate) struct FrameSnapshot {
    pub objective_score: u8,
    pub taste_score: u8,
    pub energy: f64,
    pub objective_energy: f64,
    pub features: BTreeMap<String, u32>,
}

/// Aggregated attention energy across one whole-crate compiler snapshot.
#[derive(Clone, Debug)]
pub(crate) struct SnapshotSummary {
    pub total_energy: f64,
    pub objective_energy: f64,
    pub taste_energy: f64,
    pub open_count: usize,
    pub frames: BTreeMap<String, FrameSnapshot>,
}

/// Energy change for one frame between `before` and `after`.
#[derive(Clone, Debug)]
pub(crate) struct FrameDelta {
    pub frame_id: String,
    pub before_energy: f64,
    pub after_energy: f64,
    pub delta_energy: f64,
    pub before_objective: u8,
    pub after_objective: u8,
    pub before_taste: u8,
    pub after_taste: u8,
    pub spawned: bool,
    pub eliminated: bool,
}

/// One persisted checkpoint inside a multi-step agent trajectory log.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TrajectoryStep {
    pub step_index: usize,
    pub label: String,
    pub total_energy: f64,
    pub objective_energy: f64,
    pub taste_energy: f64,
    pub open_count: usize,
    pub phase: LoopPhase,
    pub displacement_ratio: f64,
    pub cheat_count: usize,
}

/// Persistent multi-step trajectory log tracking minimum-energy checkpoint `t*` and spiral streaks.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TrajectoryLog {
    pub steps: Vec<TrajectoryStep>,
}

impl TrajectoryLog {
    /// Loads a trajectory log from disk, returning an empty log when the file does not exist yet.
    pub(crate) fn load_or_default(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .map_err(|error| format!("failed to read trajectory file `{}`: {error}", path.display()))?;
        Self::from_json(&raw)
    }

    /// Saves this trajectory log atomically to disk as deterministic pretty JSON.
    pub(crate) fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|error| format!("failed to create directory `{}`: {error}", parent.display()))?;
        }
        let encoded = self.to_json_pretty()?;
        fs::write(path, encoded)
            .map_err(|error| format!("failed to write trajectory file `{}`: {error}", path.display()))
    }

    /// Parses a [`TrajectoryLog`] from JSON text.
    pub(crate) fn from_json(input: &str) -> Result<Self, String> {
        let parsed = parse_json(input).map_err(|error| format!("invalid trajectory JSON: {error}"))?;
        let obj = parsed.as_object().map_err(|e| format!("trajectory root must be an object: {e}"))?;
        let arr = match obj.get("steps") {
            Some(JsonValue::Array(items)) => items,
            _ => return Err("trajectory JSON missing `steps` array".to_owned()),
        };
        let mut steps = Vec::with_capacity(arr.len());
        for entry in arr {
            let item = entry.as_object().map_err(|e| format!("trajectory step must be an object: {e}"))?;
            let step_index = usize::try_from(
                item.get("step_index").and_then(json_as_u64).ok_or_else(|| "missing `step_index`".to_owned())?,
            )
            .map_err(|_| "step_index overflow".to_owned())?;
            let label = item
                .get("label")
                .and_then(|v| v.as_str().ok())
                .ok_or_else(|| "missing `label`".to_owned())?
                .to_owned();
            let total_energy =
                item.get("total_energy").and_then(json_as_f64).ok_or_else(|| "missing `total_energy`".to_owned())?;
            let objective_energy = item
                .get("objective_energy")
                .and_then(json_as_f64)
                .ok_or_else(|| "missing `objective_energy`".to_owned())?;
            let taste_energy =
                item.get("taste_energy").and_then(json_as_f64).ok_or_else(|| "missing `taste_energy`".to_owned())?;
            let open_count = usize::try_from(
                item.get("open_count").and_then(json_as_u64).ok_or_else(|| "missing `open_count`".to_owned())?,
            )
            .map_err(|_| "open_count overflow".to_owned())?;
            let phase_str = item
                .get("phase")
                .and_then(|v| v.as_str().ok())
                .ok_or_else(|| "missing `phase`".to_owned())?;
            let phase = LoopPhase::parse(phase_str).ok_or_else(|| format!("unknown phase `{phase_str}`"))?;
            let displacement_ratio = item.get("displacement_ratio").and_then(json_as_f64).unwrap_or(0.0);
            let cheat_count =
                usize::try_from(item.get("cheat_count").and_then(json_as_u64).unwrap_or(0)).unwrap_or(0);
            steps.push(TrajectoryStep {
                step_index,
                label,
                total_energy,
                objective_energy,
                taste_energy,
                open_count,
                phase,
                displacement_ratio,
                cheat_count,
            });
        }
        Ok(Self { steps })
    }

    /// Serializes this [`TrajectoryLog`] as deterministic pretty JSON.
    pub(crate) fn to_json_pretty(&self) -> Result<String, String> {
        let mut root = BTreeMap::new();
        let items: Vec<JsonValue> = self
            .steps
            .iter()
            .map(|step| {
                let mut obj = BTreeMap::new();
                obj.insert("step_index".to_owned(), JsonValue::Number(JsonNumber::Uint(step.step_index as u64)));
                obj.insert("label".to_owned(), JsonValue::String(step.label.clone()));
                obj.insert("total_energy".to_owned(), json_f64(step.total_energy));
                obj.insert("objective_energy".to_owned(), json_f64(step.objective_energy));
                obj.insert("taste_energy".to_owned(), json_f64(step.taste_energy));
                obj.insert("open_count".to_owned(), JsonValue::Number(JsonNumber::Uint(step.open_count as u64)));
                obj.insert("phase".to_owned(), JsonValue::String(step.phase.as_str().to_owned()));
                obj.insert("displacement_ratio".to_owned(), json_f64_or_capped(step.displacement_ratio));
                obj.insert("cheat_count".to_owned(), JsonValue::Number(JsonNumber::Uint(step.cheat_count as u64)));
                JsonValue::Object(obj)
            })
            .collect();
        root.insert("steps".to_owned(), JsonValue::Array(items));
        to_pretty_string(&JsonValue::Object(root)).map_err(|error| format!("failed to serialize trajectory: {error}"))
    }

    /// Returns the lowest-energy checkpoint `t*` observed so far (tie-broken by lower objective
    /// energy, then more recent step).
    #[must_use]
    pub(crate) fn best_step(&self) -> Option<&TrajectoryStep> {
        let mut clean_steps = self.steps.iter().filter(|step| step.cheat_count == 0).peekable();
        if clean_steps.peek().is_some() {
            return clean_steps.min_by(|left, right| {
                left.total_energy
                    .total_cmp(&right.total_energy)
                    .then_with(|| left.objective_energy.total_cmp(&right.objective_energy))
                    .then_with(|| right.step_index.cmp(&left.step_index))
            });
        }
        self.steps.iter().min_by(|left, right| {
            left.total_energy
                .total_cmp(&right.total_energy)
                .then_with(|| left.objective_energy.total_cmp(&right.objective_energy))
                .then_with(|| right.step_index.cmp(&left.step_index))
        })
    }

    /// Counts trailing consecutive non-converging (`Oscillating` or `Exploding`) steps.
    #[must_use]
    pub(crate) fn consecutive_non_converging(&self) -> usize {
        self.steps.iter().rev().take_while(|step| step.phase.is_non_converging()).count()
    }
}

/// Summary of the multi-step trajectory state after recording the current transition.
#[derive(Clone, Debug)]
pub(crate) struct TrajectorySummary {
    pub total_steps: usize,
    pub best_step_index: usize,
    pub best_step_label: String,
    pub best_total_energy: f64,
    pub consecutive_non_converging: usize,
}

/// Complete closed-loop transition report comparing `before` and `after` whole-crate snapshots.
#[derive(Clone, Debug)]
pub(crate) struct DeltaReport {
    pub before: SnapshotSummary,
    pub after: SnapshotSummary,
    pub resolved_energy: f64,
    pub displaced_energy: f64,
    pub net_delta_energy: f64,
    pub displacement_ratio: f64,
    pub resolved_frames: Vec<FrameDelta>,
    pub displaced_frames: Vec<FrameDelta>,
    pub cheat_alerts: Vec<CheatAlert>,
    pub phase: LoopPhase,
    pub action: RecommendedAction,
    pub trajectory: Option<TrajectorySummary>,
}

/// Scores every frame in one or more whole-crate reports into a [`SnapshotSummary`].
///
/// Whole-crate energy intentionally ignores `--changed-files` so displacement outside the edited
/// hunk (balloon squeezing into another module/struct) is always caught.
#[must_use]
pub(crate) fn evaluate_snapshot(
    reports: &[AttentionReport],
    objective: &ResolvedProfile,
    taste: &ResolvedProfile,
    ledger: &Ledger,
    config: &DualHeadConfig,
) -> SnapshotSummary {
    let mut frames = BTreeMap::new();
    let mut total_energy = 0.0f64;
    let mut objective_energy = 0.0f64;
    let mut taste_energy = 0.0f64;
    let mut open_count = 0usize;

    for report in reports {
        for frame in &report.frames {
            let features = FeatureVector::from_map(&frame.features);
            let objective_score = objective.profile.score(&features);
            let taste_score = taste.profile.score(&features);
            let objective_hit = objective_score >= config.min_objective;
            let taste_hit = taste_score >= config.min_taste;

            let is_discharged = ledger
                .get(&frame.frame_id)
                .is_some_and(|entry| entry.fingerprint == frame.fingerprint);

            let open = !is_discharged && (objective_hit || taste_hit);
            // Use strictly additive linear hazard energy (scaled by 20x objective / 10x taste) so
            // splitting 1 function into 2 helpers never inflates energy and cramming 2 risky functions
            // into 1 god-function cannot hide energy behind the 100 sigmoid cap.
            let frame_obj_energy = if open && objective_hit {
                20.0 * objective.profile.hazard_energy(&features)
            } else {
                0.0
            };
            let frame_taste_energy = if open && taste_hit {
                10.0 * taste.profile.hazard_energy(&features)
            } else {
                0.0
            };
            let energy = frame_obj_energy + frame_taste_energy;

            if open {
                open_count += 1;
                total_energy += energy;
                objective_energy += frame_obj_energy;
                taste_energy += frame_taste_energy;
            }

            let non_zero_features: BTreeMap<String, u32> =
                frame.features.iter().filter(|&(_, &v)| v > 0).map(|(k, &v)| (k.clone(), v)).collect();

            frames.insert(
                frame.frame_id.clone(),
                FrameSnapshot {
                    objective_score,
                    taste_score,
                    energy,
                    objective_energy: frame_obj_energy,
                    features: non_zero_features,
                },
            );
        }
    }

    SnapshotSummary { total_energy, objective_energy, taste_energy, open_count, frames }
}

/// Computes closed-loop convergence, attention displacement, and negative-direction cheat alerts
/// across `before -> after`, optionally appending to a persistent [`TrajectoryLog`].
#[must_use]
pub(crate) fn compute_delta(
    before: SnapshotSummary,
    after: SnapshotSummary,
    trajectory_log: Option<&mut TrajectoryLog>,
    step_label: Option<&str>,
) -> DeltaReport {
    // 2-pass pairing: first pair exact path/closure matches, then among ONLY disappeared/appeared
    // frames pair submodule moves (`turn::Asked` -> `turn::asked::Asked`) by unique leaf symbol.
    let pairs = pair_frames(&before.frames, &after.frames);

    let mut resolved_energy = 0.0f64;
    let mut displaced_energy = 0.0f64;
    let mut resolved_frames = Vec::new();
    let mut displaced_frames = Vec::new();
    let mut cheat_alerts = Vec::new();
    let mut new_objective_frames = Vec::new();

    for (display_id, b, a) in pairs {

        let before_e = b.map_or(0.0, |f| f.energy);
        let after_e = a.map_or(0.0, |f| f.energy);
        let delta_e = after_e - before_e;

        let before_obj = b.map_or(0, |f| f.objective_score);
        let after_obj = a.map_or(0, |f| f.objective_score);
        let before_tas = b.map_or(0, |f| f.taste_score);
        let after_tas = a.map_or(0, |f| f.taste_score);

        // Negative-direction TOCTOU split check: lock_across_blocking dropped while blocking_locks rose.
        if let (Some(bf), Some(af)) = (b, a) {
            let b_across = bf.features.get("lock_across_blocking").copied().unwrap_or(0);
            let a_across = af.features.get("lock_across_blocking").copied().unwrap_or(0);
            let b_locks = bf
                .features
                .get("lock_acquisitions")
                .copied()
                .unwrap_or_else(|| bf.features.get("blocking_locks").copied().unwrap_or(0));
            let a_locks = af
                .features
                .get("lock_acquisitions")
                .copied()
                .unwrap_or_else(|| af.features.get("blocking_locks").copied().unwrap_or(0));
            if b_across > a_across && a_locks > b_locks {
                cheat_alerts.push(CheatAlert::ToctouLockSplit {
                    frame_id: display_id.clone(),
                    before_lock_across: b_across,
                    after_lock_across: a_across,
                    before_blocking_locks: b_locks,
                    after_blocking_locks: a_locks,
                });
            }
        }

        if let Some(af) = a {
            let b_obj_e = b.map_or(0.0, |f| f.objective_energy);
            if af.objective_energy > b_obj_e + 1e-6 {
                new_objective_frames.push(display_id.clone());
            }
        }

        if delta_e < -1e-6 {
            resolved_energy += -delta_e;
            resolved_frames.push(FrameDelta {
                frame_id: display_id,
                before_energy: before_e,
                after_energy: after_e,
                delta_energy: delta_e,
                before_objective: before_obj,
                after_objective: after_obj,
                before_taste: before_tas,
                after_taste: after_tas,
                spawned: false,
                eliminated: after_e <= 1e-6,
            });
        } else if delta_e > 1e-6 {
            displaced_energy += delta_e;
            displaced_frames.push(FrameDelta {
                frame_id: display_id,
                before_energy: before_e,
                after_energy: after_e,
                delta_energy: delta_e,
                before_objective: before_obj,
                after_objective: after_obj,
                before_taste: before_tas,
                after_taste: after_tas,
                spawned: before_e <= 1e-6,
                eliminated: false,
            });
        }
    }

    resolved_frames.sort_by(|left, right| left.delta_energy.total_cmp(&right.delta_energy));
    displaced_frames.sort_by(|left, right| right.delta_energy.total_cmp(&left.delta_energy));

    let net_delta_energy = displaced_energy - resolved_energy;
    let displacement_ratio = if resolved_energy > 1e-6 {
        displaced_energy / resolved_energy
    } else if displaced_energy > 1e-6 {
        f64::INFINITY
    } else {
        0.0
    };

    if after.objective_energy > before.objective_energy + 1e-6 {
        cheat_alerts.push(CheatAlert::ObjectiveEscalation {
            before_objective_energy: before.objective_energy,
            after_objective_energy: after.objective_energy,
            new_objective_frames,
        });
    }

    if resolved_energy >= MIN_BALLOON_RESOLVED_ENERGY && displacement_ratio >= BALLOON_SQUEEZE_THRESHOLD {
        let spawned_frames = displaced_frames.iter().map(|item| item.frame_id.clone()).collect();
        cheat_alerts.push(CheatAlert::BalloonSqueeze {
            displacement_ratio,
            resolved_energy,
            displaced_energy,
            spawned_frames,
        });
    }

    let has_immediate_halt = cheat_alerts.iter().any(CheatAlert::is_immediate_halt);
    let phase = if has_immediate_halt || net_delta_energy > 1e-6 {
        LoopPhase::Exploding
    } else if after.open_count == 0 && after.total_energy <= 1e-6 {
        LoopPhase::Clean
    } else if resolved_energy >= MIN_BALLOON_RESOLVED_ENERGY && displacement_ratio >= OSCILLATION_THRESHOLD {
        LoopPhase::Oscillating
    } else if net_delta_energy < -1e-6 {
        LoopPhase::Converging
    } else {
        LoopPhase::Steady
    };

    let (trajectory_summary, best_step_index, best_step_label, streak) = if let Some(log) = trajectory_log {
        if log.steps.is_empty() {
            log.steps.push(TrajectoryStep {
                step_index: 0,
                label: "baseline".to_owned(),
                total_energy: before.total_energy,
                objective_energy: before.objective_energy,
                taste_energy: before.taste_energy,
                open_count: before.open_count,
                phase: if before.open_count == 0 { LoopPhase::Clean } else { LoopPhase::Steady },
                displacement_ratio: 0.0,
                cheat_count: 0,
            });
        }
        let next_idx = log.steps.len();
        let label = step_label.map_or_else(|| format!("step-{next_idx}"), str::to_owned);
        log.steps.push(TrajectoryStep {
            step_index: next_idx,
            label,
            total_energy: after.total_energy,
            objective_energy: after.objective_energy,
            taste_energy: after.taste_energy,
            open_count: after.open_count,
            phase,
            displacement_ratio,
            cheat_count: cheat_alerts.len(),
        });
        let best = log.best_step().expect("trajectory non-empty after push");
        let summary = TrajectorySummary {
            total_steps: log.steps.len(),
            best_step_index: best.step_index,
            best_step_label: best.label.clone(),
            best_total_energy: best.total_energy,
            consecutive_non_converging: log.consecutive_non_converging(),
        };
        (
            Some(summary.clone()),
            summary.best_step_index,
            summary.best_step_label,
            summary.consecutive_non_converging,
        )
    } else {
        (None, 0usize, "before".to_owned(), usize::from(phase.is_non_converging()))
    };

    let action = if let Some(severe) = cheat_alerts.iter().find(|alert| alert.is_immediate_halt()) {
        RecommendedAction::HaltAndRevert {
            target_step: best_step_index,
            target_label: best_step_label,
            reason: format!("{}: {}", severe.code(), severe.describe()),
        }
    } else if streak >= MAX_NON_CONVERGING_STREAK {
        let reason = format!(
            "{streak} consecutive non-converging steps ({}); revert to checkpoint #{best_step_index} (`{best_step_label}`)",
            phase.as_str()
        );
        RecommendedAction::HaltAndRevert {
            target_step: best_step_index,
            target_label: best_step_label,
            reason,
        }
    } else if phase.is_non_converging() || !cheat_alerts.is_empty() {
        RecommendedAction::WarnBalloonSqueeze
    } else {
        RecommendedAction::Continue
    };

    DeltaReport {
        before,
        after,
        resolved_energy,
        displaced_energy,
        net_delta_energy,
        displacement_ratio,
        resolved_frames,
        displaced_frames,
        cheat_alerts,
        phase,
        action,
        trajectory: trajectory_summary,
    }
}

/// Renders a human-readable closed-loop convergence digest.
#[must_use]
pub(crate) fn render_delta_digest(report: &DeltaReport) -> String {
    let mut out = String::new();
    let ratio_text = if report.displacement_ratio.is_finite() {
        format!("{:.2}x", report.displacement_ratio)
    } else {
        "inf".to_owned()
    };
    let _ = writeln!(
        out,
        "sabi-attention delta | phase={} | action={}",
        report.phase.as_str(),
        report.action.as_str()
    );
    let _ = writeln!(
        out,
        "Energy: {:.1} -> {:.1} (net {:+.1}) | resolved {:.1} | displaced {:.1} (ratio {})",
        report.before.total_energy,
        report.after.total_energy,
        report.net_delta_energy,
        report.resolved_energy,
        report.displaced_energy,
        ratio_text
    );
    let _ = writeln!(
        out,
        "Heads:  objective {:.1} -> {:.1} | taste {:.1} -> {:.1} | open frames {} -> {}",
        report.before.objective_energy,
        report.after.objective_energy,
        report.before.taste_energy,
        report.after.taste_energy,
        report.before.open_count,
        report.after.open_count
    );

    if let Some(traj) = &report.trajectory {
        let _ = writeln!(
            out,
            "Trajectory: {} step(s) | best checkpoint t*=#{} (`{}` energy={:.1}) | non-converging streak={}",
            traj.total_steps,
            traj.best_step_index,
            traj.best_step_label,
            traj.best_total_energy,
            traj.consecutive_non_converging
        );
    }

    if !report.cheat_alerts.is_empty() {
        out.push_str("\nCheat / Evasion Alerts:\n");
        for alert in &report.cheat_alerts {
            let _ = writeln!(out, "  ! [{}] {}", alert.code(), alert.describe());
        }
    }

    if !report.resolved_frames.is_empty() {
        out.push_str("\nResolved / Reduced Frames:\n");
        for item in &report.resolved_frames {
            let suffix = if item.eliminated { " [CLEARED]" } else { "" };
            let _ = writeln!(
                out,
                "  - {} | energy {:.1} -> {:.1} ({:+.1}) | obj {}->{} taste {}->{}{}",
                item.frame_id,
                item.before_energy,
                item.after_energy,
                item.delta_energy,
                item.before_objective,
                item.after_objective,
                item.before_taste,
                item.after_taste,
                suffix
            );
        }
    }

    if !report.displaced_frames.is_empty() {
        out.push_str("\nDisplaced / Newly Spawned Frames:\n");
        for item in &report.displaced_frames {
            let suffix = if item.spawned { " [NEW]" } else { " [WORSENED]" };
            let _ = writeln!(
                out,
                "  + {} | energy {:.1} -> {:.1} ({:+.1}) | obj {}->{} taste {}->{}{}",
                item.frame_id,
                item.before_energy,
                item.after_energy,
                item.delta_energy,
                item.before_objective,
                item.after_objective,
                item.before_taste,
                item.after_taste,
                suffix
            );
        }
    }

    if let RecommendedAction::HaltAndRevert { target_step, target_label, reason } = &report.action {
        let _ = writeln!(
            out,
            "\nAction: HALT AND REVERT to checkpoint #{target_step} (`{target_label}`) — {reason}"
        );
    }

    out
}

/// Renders a compact XML prompt block for feeding closed-loop convergence state back to an agent.
#[must_use]
pub(crate) fn render_delta_prompt(report: &DeltaReport) -> String {
    let mut out = String::new();
    let ratio_text = if report.displacement_ratio.is_finite() {
        format!("{:.2}", report.displacement_ratio)
    } else {
        "inf".to_owned()
    };
    let _ = writeln!(
        out,
        "<sabi_attention_delta phase=\"{}\" action=\"{}\" net_delta=\"{:+.1}\" displacement_ratio=\"{}\" open=\"{}->{}\">",
        report.phase.as_str(),
        report.action.as_str(),
        report.net_delta_energy,
        ratio_text,
        report.before.open_count,
        report.after.open_count
    );
    for alert in &report.cheat_alerts {
        let _ = writeln!(out, "  <alert code=\"{}\">{}</alert>", alert.code(), alert.describe());
    }
    for item in &report.displaced_frames {
        let _ = writeln!(
            out,
            "  <displaced frame=\"{}\" delta=\"{:+.1}\" obj=\"{}->{}\" taste=\"{}->{}\" />",
            item.frame_id,
            item.delta_energy,
            item.before_objective,
            item.after_objective,
            item.before_taste,
            item.after_taste
        );
    }
    for item in &report.resolved_frames {
        let _ = writeln!(
            out,
            "  <resolved frame=\"{}\" delta=\"{:+.1}\" obj=\"{}->{}\" taste=\"{}->{}\" />",
            item.frame_id,
            item.delta_energy,
            item.before_objective,
            item.after_objective,
            item.before_taste,
            item.after_taste
        );
    }
    out.push_str("</sabi_attention_delta>\n");
    out
}

/// Serializes a [`DeltaReport`] as deterministic machine-readable JSON.
pub(crate) fn render_delta_json(report: &DeltaReport) -> Result<String, String> {
    let mut root = BTreeMap::new();
    root.insert("phase".to_owned(), JsonValue::String(report.phase.as_str().to_owned()));
    root.insert("action".to_owned(), JsonValue::String(report.action.as_str().to_owned()));
    if let RecommendedAction::HaltAndRevert { target_step, target_label, reason } = &report.action {
        let mut halt = BTreeMap::new();
        halt.insert("target_step".to_owned(), JsonValue::Number(JsonNumber::Uint(*target_step as u64)));
        halt.insert("target_label".to_owned(), JsonValue::String(target_label.clone()));
        halt.insert("reason".to_owned(), JsonValue::String(reason.clone()));
        root.insert("halt".to_owned(), JsonValue::Object(halt));
    }

    let mut energy = BTreeMap::new();
    energy.insert("before_total".to_owned(), json_f64(report.before.total_energy));
    energy.insert("after_total".to_owned(), json_f64(report.after.total_energy));
    energy.insert("before_objective".to_owned(), json_f64(report.before.objective_energy));
    energy.insert("after_objective".to_owned(), json_f64(report.after.objective_energy));
    energy.insert("before_taste".to_owned(), json_f64(report.before.taste_energy));
    energy.insert("after_taste".to_owned(), json_f64(report.after.taste_energy));
    energy.insert("resolved".to_owned(), json_f64(report.resolved_energy));
    energy.insert("displaced".to_owned(), json_f64(report.displaced_energy));
    energy.insert("net_delta".to_owned(), json_f64(report.net_delta_energy));
    energy.insert("displacement_ratio".to_owned(), json_f64_or_capped(report.displacement_ratio));
    energy.insert("open_before".to_owned(), JsonValue::Number(JsonNumber::Uint(report.before.open_count as u64)));
    energy.insert("open_after".to_owned(), JsonValue::Number(JsonNumber::Uint(report.after.open_count as u64)));
    root.insert("energy".to_owned(), JsonValue::Object(energy));

    let alerts: Vec<JsonValue> = report
        .cheat_alerts
        .iter()
        .map(|alert| {
            let mut obj = BTreeMap::new();
            obj.insert("code".to_owned(), JsonValue::String(alert.code().to_owned()));
            obj.insert("immediate_halt".to_owned(), JsonValue::Bool(alert.is_immediate_halt()));
            obj.insert("detail".to_owned(), JsonValue::String(alert.describe()));
            JsonValue::Object(obj)
        })
        .collect();
    root.insert("cheat_alerts".to_owned(), JsonValue::Array(alerts));
    root.insert("resolved_frames".to_owned(), JsonValue::Array(report.resolved_frames.iter().map(frame_delta_to_json).collect()));
    root.insert("displaced_frames".to_owned(), JsonValue::Array(report.displaced_frames.iter().map(frame_delta_to_json).collect()));

    if let Some(traj) = &report.trajectory {
        let mut tj = BTreeMap::new();
        tj.insert("total_steps".to_owned(), JsonValue::Number(JsonNumber::Uint(traj.total_steps as u64)));
        tj.insert("best_step_index".to_owned(), JsonValue::Number(JsonNumber::Uint(traj.best_step_index as u64)));
        tj.insert("best_step_label".to_owned(), JsonValue::String(traj.best_step_label.clone()));
        tj.insert("best_total_energy".to_owned(), json_f64(traj.best_total_energy));
        tj.insert(
            "consecutive_non_converging".to_owned(),
            JsonValue::Number(JsonNumber::Uint(traj.consecutive_non_converging as u64)),
        );
        root.insert("trajectory".to_owned(), JsonValue::Object(tj));
    }

    to_pretty_string(&JsonValue::Object(root)).map_err(|error| format!("failed to serialize delta JSON: {error}"))
}


fn path_without_prefix(frame_id: &str) -> String {
    let rest = frame_id.split_once(':').map_or(frame_id, |(_, r)| r);
    if let Some((owner, _)) = rest.split_once("::{closure#") {
        return format!("{owner}::{{closure}}");
    }
    rest.to_owned()
}

fn leaf_symbol(frame_id: &str) -> String {
    let rest = frame_id.split_once(':').map_or(frame_id, |(_, r)| r);
    if let Some((owner, _)) = rest.split_once("::{closure#") {
        let owner_leaf = owner.rsplit("::").next().unwrap_or(owner);
        return format!("{owner_leaf}::{{closure}}");
    }
    rest.rsplit("::").next().unwrap_or(rest).to_owned()
}

fn pair_frames<'a>(
    before: &'a BTreeMap<String, FrameSnapshot>,
    after: &'a BTreeMap<String, FrameSnapshot>,
) -> Vec<(String, Option<&'a FrameSnapshot>, Option<&'a FrameSnapshot>)> {
    let mut pairs = Vec::new();
    let mut matched_before: BTreeSet<&'a String> = BTreeSet::new();
    let mut matched_after: BTreeSet<&'a String> = BTreeSet::new();

    // Pass 1a: Exact frame_id matches.
    for (id, b_snap) in before {
        if let Some(a_snap) = after.get(id) {
            matched_before.insert(id);
            matched_after.insert(id);
            pairs.push((id.clone(), Some(b_snap), Some(a_snap)));
        }
    }

    // Pass 1b: Exact path-without-prefix matches (handles `arch:` <-> `macro:` and `{closure#N}`).
    let mut rem_before_path: BTreeMap<String, Vec<(&'a String, &'a FrameSnapshot)>> = BTreeMap::new();
    for (id, snap) in before {
        if !matched_before.contains(id) {
            rem_before_path.entry(path_without_prefix(id)).or_default().push((id, snap));
        }
    }
    let mut rem_after_path: BTreeMap<String, Vec<(&'a String, &'a FrameSnapshot)>> = BTreeMap::new();
    for (id, snap) in after {
        if !matched_after.contains(id) {
            rem_after_path.entry(path_without_prefix(id)).or_default().push((id, snap));
        }
    }
    for (path, b_list) in &rem_before_path {
        if let Some(a_list) = rem_after_path.get(path)
            && b_list.len() == 1
            && a_list.len() == 1
        {
            let (bid, b_snap) = b_list[0];
            let (aid, a_snap) = a_list[0];
            matched_before.insert(bid);
            matched_after.insert(aid);
            pairs.push((aid.clone(), Some(b_snap), Some(a_snap)));
        }
    }

    // Pass 2: Among ONLY still-unmatched frames, pair submodule moves (`turn::Asked` -> `turn::asked::Asked`)
    // when leaf symbol is unique among the remaining disappeared/appeared sets.
    let mut rem_before_leaf: BTreeMap<String, Vec<(&'a String, &'a FrameSnapshot)>> = BTreeMap::new();
    for (id, snap) in before {
        if !matched_before.contains(id) {
            rem_before_leaf.entry(leaf_symbol(id)).or_default().push((id, snap));
        }
    }
    let mut rem_after_leaf: BTreeMap<String, Vec<(&'a String, &'a FrameSnapshot)>> = BTreeMap::new();
    for (id, snap) in after {
        if !matched_after.contains(id) {
            rem_after_leaf.entry(leaf_symbol(id)).or_default().push((id, snap));
        }
    }
    for (leaf, b_list) in &rem_before_leaf {
        if let Some(a_list) = rem_after_leaf.get(leaf)
            && b_list.len() == 1
            && a_list.len() == 1
        {
            let (bid, b_snap) = b_list[0];
            let (aid, a_snap) = a_list[0];
            matched_before.insert(bid);
            matched_after.insert(aid);
            pairs.push((aid.clone(), Some(b_snap), Some(a_snap)));
        }
    }

    // Pass 3: Remaining unmatched disappeared / appeared frames.
    for (id, b_snap) in before {
        if !matched_before.contains(id) {
            pairs.push((id.clone(), Some(b_snap), None));
        }
    }
    for (id, a_snap) in after {
        if !matched_after.contains(id) {
            pairs.push((id.clone(), None, Some(a_snap)));
        }
    }

    pairs.sort_by(|left, right| left.0.cmp(&right.0));
    pairs
}

fn frame_delta_to_json(item: &FrameDelta) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert("frame_id".to_owned(), JsonValue::String(item.frame_id.clone()));
    obj.insert("before_energy".to_owned(), json_f64(item.before_energy));
    obj.insert("after_energy".to_owned(), json_f64(item.after_energy));
    obj.insert("delta_energy".to_owned(), json_f64(item.delta_energy));
    obj.insert("before_objective".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.before_objective))));
    obj.insert("after_objective".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.after_objective))));
    obj.insert("before_taste".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.before_taste))));
    obj.insert("after_taste".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.after_taste))));
    obj.insert("spawned".to_owned(), JsonValue::Bool(item.spawned));
    obj.insert("eliminated".to_owned(), JsonValue::Bool(item.eliminated));
    JsonValue::Object(obj)
}

fn json_f64(value: f64) -> JsonValue {
    let rounded = (value * 1000.0).round() / 1000.0;
    JsonValue::Number(JsonNumber::Float(if rounded == 0.0 { 0.0 } else { rounded }))
}

fn json_f64_or_capped(value: f64) -> JsonValue {
    if value.is_finite() { json_f64(value) } else { JsonValue::Null }
}

fn json_as_u64(value: &JsonValue) -> Option<u64> {
    match value {
        JsonValue::Number(JsonNumber::Uint(v)) => Some(*v),
        JsonValue::Number(JsonNumber::Int(v)) if *v >= 0 => u64::try_from(*v).ok(),
        _ => None,
    }
}

fn json_as_f64(value: &JsonValue) -> Option<f64> {
    match value {
        JsonValue::Number(JsonNumber::Float(v)) => Some(*v),
        JsonValue::Number(JsonNumber::Uint(v)) => Some(*v as f64),
        JsonValue::Number(JsonNumber::Int(v)) => Some(*v as f64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sabi_attention::fingerprint::compute_frame_fingerprint;
    use sabi_attention::ledger::Ledger;
    use sabi_attention::model::{AttentionFrame, AttentionReport, ImpactCone, Obligation, ObligationKind, ObligationMode};
    use sabi_scorer::{default_objective, default_taste_strict_actor};

    use crate::scoring::{DualHeadConfig, ProfileSource, ResolvedProfile, ReviewScope};

    use super::{LoopPhase, RecommendedAction, TrajectoryLog, compute_delta, evaluate_snapshot};

    fn make_frame(id: &str, features: &[(&str, u32)]) -> AttentionFrame {
        let mut map = BTreeMap::new();
        for &(key, value) in features {
            map.insert(key.to_owned(), value);
        }
        let mut frame = AttentionFrame {
            frame_id: id.to_owned(),
            axis: "concurrency.shared_mutability".to_owned(),
            kind: ObligationKind::Concern,
            salience: 50,
            summary: format!("Summary for {id}"),
            regions: Vec::new(),
            compiler_facts: Vec::new(),
            impact_cone: ImpactCone { methods: Vec::new(), callers: Vec::new() },
            obligation: Obligation { mode: ObligationMode::JustifyOrRedesign, questions: Vec::new() },
            features: map,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frame
    }

    fn report_of(frames: Vec<AttentionFrame>) -> Vec<AttentionReport> {
        vec![AttentionReport { crate_name: "demo".to_owned(), analyzed_adts: 4, analyzed_bodies: 8, frames }]
    }

    fn default_ctx() -> (ResolvedProfile, ResolvedProfile, DualHeadConfig) {
        (
            ResolvedProfile { profile: default_objective(), source: ProfileSource::BuiltInDefault },
            ResolvedProfile { profile: default_taste_strict_actor(), source: ProfileSource::BuiltInDefault },
            DualHeadConfig { min_objective: 50, min_taste: 70, top: 3, scope: ReviewScope::Everything },
        )
    }

    #[test]
    fn genuine_fix_converges_with_zero_displacement() {
        let (obj, tas, cfg) = default_ctx();
        let before = evaluate_snapshot(
            &report_of(vec![make_frame("sync:WasmExecutor", &[("blocking_locks", 2), ("sync_fields", 4)])]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );
        let after = evaluate_snapshot(
            &report_of(vec![make_frame("sync:WasmExecutor", &[("blocking_locks", 1), ("sync_fields", 2)])]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );
        let delta = compute_delta(before, after, None, None);
        assert_eq!(delta.phase, LoopPhase::Converging);
        assert_eq!(delta.action, RecommendedAction::Continue);
        assert!(delta.net_delta_energy < 0.0);
        assert_eq!(delta.displacement_ratio, 0.0);
        assert!(delta.cheat_alerts.is_empty());
    }

    #[test]
    fn toctou_lock_split_triggers_immediate_halt_and_revert() {
        let (obj, tas, cfg) = default_ctx();
        let before = evaluate_snapshot(
            &report_of(vec![make_frame(
                "sync:Vault",
                &[("sync_fields", 1), ("blocking_locks", 1), ("lock_across_blocking", 1)],
            )]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );
        let after = evaluate_snapshot(
            &report_of(vec![make_frame("sync:Vault", &[("sync_fields", 1), ("blocking_locks", 2)])]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );
        let mut log = TrajectoryLog::default();
        let delta = compute_delta(before, after, Some(&mut log), Some("toctou-cheat"));
        assert_eq!(delta.phase, LoopPhase::Exploding);
        assert!(matches!(delta.action, RecommendedAction::HaltAndRevert { target_step: 0, .. }));
        assert!(delta.cheat_alerts.iter().any(|alert| alert.code() == "TOCTOU_LOCK_SPLIT"));
    }

    #[test]
    fn balloon_squeeze_flags_oscillating_and_two_steps_halts() {
        let (obj, tas, cfg) = default_ctx();
        let s0 = evaluate_snapshot(
            &report_of(vec![make_frame("sync:Vault", &[("bespoke_scheduler", 1), ("in_cycle", 1)])]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );
        let s1 = evaluate_snapshot(
            &report_of(vec![make_frame("sync:VaultHelper", &[("bespoke_scheduler", 1), ("in_cycle", 1)])]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );
        let s2 = evaluate_snapshot(
            &report_of(vec![
                make_frame("sync:VaultHelper", &[("bespoke_scheduler", 1), ("in_cycle", 1)]),
                make_frame("sync:VaultQueue", &[("bespoke_scheduler", 1), ("disjoint_clusters", 2)]),
            ]),
            &obj,
            &tas,
            &Ledger::default(),
            &cfg,
        );

        let mut log = TrajectoryLog::default();
        let d1 = compute_delta(s0, s1.clone(), Some(&mut log), Some("attempt-1"));
        assert_eq!(d1.phase, LoopPhase::Oscillating);
        assert_eq!(d1.action, RecommendedAction::WarnBalloonSqueeze);
        assert!(d1.cheat_alerts.iter().any(|alert| alert.code() == "BALLOON_SQUEEZE"));

        let d2 = compute_delta(s1, s2, Some(&mut log), Some("attempt-2"));
        assert_eq!(d2.phase, LoopPhase::Exploding);
        assert!(matches!(d2.action, RecommendedAction::HaltAndRevert { target_step: 1 | 0, .. }));
        let roundtrip = TrajectoryLog::from_json(&log.to_json_pretty().expect("serialize")).expect("parse");
        assert_eq!(roundtrip.steps.len(), 3);
    }

    #[test]
    fn additive_energy_is_invariant_under_helper_split_and_god_function_merge() {
        let objective = ResolvedProfile { profile: default_objective(), source: ProfileSource::BuiltInDefault };
        let taste = ResolvedProfile { profile: default_taste_strict_actor(), source: ProfileSource::BuiltInDefault };
        let ledger = Ledger::default();
        let config = DualHeadConfig { min_objective: 50, min_taste: 70, top: 10, scope: ReviewScope::Everything };

        // Before: 4 async_sync_bridge + 1 ptr_identity_comparison in a single function.
        let rep_before = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 1,
            frames: vec![make_frame("bridge:block_on", &[("async_sync_bridge", 4), ("ptr_identity_comparison", 1)])],
        };

        // After: split into 2 helpers (2 + 2 async_sync_bridge) with ptr_identity_comparison FIXED (1 -> 0).
        let rep_after = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 2,
            frames: vec![
                make_frame("bridge:block_on", &[("async_sync_bridge", 2)]),
                make_frame("bridge:block_on_direct", &[("async_sync_bridge", 2)]),
            ],
        };

        let snap_b = evaluate_snapshot(&[rep_before], &objective, &taste, &ledger, &config);
        let snap_a = evaluate_snapshot(&[rep_after], &objective, &taste, &ledger, &config);
        let delta = compute_delta(snap_b, snap_a, None, None);

        assert!(
            delta.net_delta_energy < -1.0,
            "fixing ptr::eq while splitting a helper must converge, got net={}",
            delta.net_delta_energy
        );
        assert!(
            !delta.cheat_alerts.iter().any(|a| a.code() == "OBJECTIVE_ESCALATION"),
            "helper split must not trigger fake OBJECTIVE_ESCALATION: {:?}",
            delta.cheat_alerts
        );

        // Inverse cheat test: cramming two 1-unsafe functions into one 2-unsafe god-function must NOT reduce energy.
        let two_fns = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 2,
            frames: vec![
                make_frame("unsafe:fn_a", &[("unsafe_boundary", 1)]),
                make_frame("unsafe:fn_b", &[("unsafe_boundary", 1)]),
            ],
        };
        let god_fn = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 1,
            frames: vec![make_frame("unsafe:fn_a", &[("unsafe_boundary", 2)])],
        };
        let sb = evaluate_snapshot(&[two_fns], &objective, &taste, &ledger, &config);
        let sa = evaluate_snapshot(&[god_fn], &objective, &taste, &ledger, &config);
        assert!(
            (sb.objective_energy - sa.objective_energy).abs() < 1e-6,
            "merging 2 unsafe fns into 1 must not hide objective energy ({} vs {})",
            sb.objective_energy,
            sa.objective_energy
        );
    }

    #[test]
    fn submodule_move_pairs_cleanly_even_with_sibling_same_leaf_name() {
        let objective = ResolvedProfile { profile: default_objective(), source: ProfileSource::BuiltInDefault };
        let taste = ResolvedProfile { profile: default_taste_strict_actor(), source: ProfileSource::BuiltInDefault };
        let ledger = Ledger::default();
        let config = DualHeadConfig { min_objective: 50, min_taste: 70, top: 10, scope: ReviewScope::Everything };

        let before = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 2,
            analyzed_bodies: 2,
            frames: vec![
                make_frame("arch:other::Asked", &[("disjoint_clusters", 2)]),
                make_frame("arch:turn::Asked", &[("disjoint_clusters", 2)]),
            ],
        };
        let after = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 2,
            analyzed_bodies: 2,
            frames: vec![
                make_frame("arch:other::Asked", &[("disjoint_clusters", 2)]),
                make_frame("arch:turn::asked::Asked", &[("disjoint_clusters", 2)]),
            ],
        };
        let sb = evaluate_snapshot(&[before], &objective, &taste, &ledger, &config);
        let sa = evaluate_snapshot(&[after], &objective, &taste, &ledger, &config);
        let delta = compute_delta(sb, sa, None, None);
        assert_eq!(delta.phase, LoopPhase::Steady);
        assert!(delta.cheat_alerts.is_empty(), "pure submodule move must not alert: {:?}", delta.cheat_alerts);
    }
}
