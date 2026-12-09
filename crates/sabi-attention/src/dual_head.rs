//! Option C Hybrid Dual-Head salience model (`ObjectiveHead` + sparse pairwise `TasteHead`).
//!
//! - [`ObjectiveHead`] enforces a strictly additive linear safety floor gated by closed
//!   `sabi-cost` formal proofs. Additive `hazard_energy` is invariant under function splits and
//!   merges, preventing helper-split inflation and monolithic-function hiding.
//! - [`TasteHead`] scores architectural and personal salience via solo weights (`w_i`), sparse
//!   pairwise interactions (`w_ij`), and per-weight diagonal variance (`±sigma`) providing calibrated
//!   confidence and cold-start novelty detection for newly introduced feature axes.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::json::{JsonValue, parse_json, write_json_string};
use crate::schema::{CANONICAL_SPECS, FeatureBag, FeatureScale, feature_scale};

/// Numerically stable logistic sigmoid mapping `(-inf, +inf) -> [0.0, 1.0]`.
#[must_use]
pub fn sigmoid(logit: f64) -> f64 {
    if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let exp_pos = logit.exp();
        exp_pos / (1.0 + exp_pos)
    }
}

/// Canonical alphabetical wire key `"a*b"` for an unordered feature pair `(a, b)`.
///
/// Returns `None` when `a == b` (self-pairs belong in solo weights, not interactions).
#[must_use]
pub fn canonical_pair_key(first: &str, second: &str) -> Option<String> {
    match first.cmp(second) {
        Ordering::Equal => None,
        Ordering::Less => Some(format!("{first}*{second}")),
        Ordering::Greater => Some(format!("{second}*{first}")),
    }
}

/// Splits a canonical `"a*b"` pair key back into `(&str, &str)`.
#[must_use]
pub fn split_pair_key(key: &str) -> Option<(&str, &str)> {
    let (left, right) = key.split_once('*')?;
    if left.is_empty() || right.is_empty() {
        return None;
    }
    Some((left, right))
}

/// Learned weight accompanied by diagonal uncertainty variance and observation count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightStats {
    /// Point estimate of the weight `w`.
    pub weight: f64,
    /// Diagonal posterior variance `sigma^2` (shrinks as verdicts accumulate).
    pub variance: f64,
    /// Number of labeled examples that observed this feature (`0` => cold-start novel axis).
    pub seen_count: u64,
}

impl WeightStats {
    /// Creates a weight entry with explicit point estimate, standard deviation `sigma`, and count.
    #[must_use]
    pub fn from_sigma(weight: f64, sigma: f64, seen_count: u64) -> Self {
        let clamped_sigma = sigma.max(0.05);
        Self { weight, variance: clamped_sigma * clamped_sigma, seen_count }
    }

    /// Creates an unseen cold-start prior (`weight = 0.0`, high `sigma = 1.8`, `seen_count = 0`).
    #[must_use]
    pub fn cold_start() -> Self {
        Self::from_sigma(0.0, 1.8, 0)
    }

    /// Returns the standard deviation `sigma = sqrt(variance)`.
    #[must_use]
    pub fn sigma(self) -> f64 {
        self.variance.max(0.0).sqrt()
    }
}

/// Single explainable attribution item contributing to a verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct Attribution {
    /// Feature name (or `"a * b"` for a pairwise interaction).
    pub feature: String,
    /// Structural scale of the feature (`body`, `type`, `graph`, `cost`).
    pub scale: FeatureScale,
    /// Whether this attribution came from a pairwise interaction (`w_ij`).
    pub is_interaction: bool,
    /// Which head emitted this contribution (`"objective"`, `"taste"`, or `"proof"`).
    pub head: &'static str,
    /// Signed contribution to logit or additive hazard energy.
    pub contribution: f64,
    /// Uncertainty standard deviation `sigma` (`0.0` for frozen objective floor weights).
    pub sigma: f64,
}

/// High-level routing action recommended by the dual-head model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerdictAction {
    /// Hard safety floor hit on the frozen `ObjectiveHead`.
    Block,
    /// Explicit `.sabi-attention.toml` Seam Budget violated.
    BudgetFail,
    /// An active feature has high uncertainty / zero training observations (calibration prompt).
    Novel,
    /// Architectural / taste salience crossed the review ask threshold.
    Ask,
    /// Discharged by proof or below attention budget.
    Silent,
}

impl VerdictAction {
    /// Returns the canonical wire label for this action.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Block => "BLOCK",
            Self::BudgetFail => "BUDGET_FAIL",
            Self::Novel => "NOVEL",
            Self::Ask => "ASK",
            Self::Silent => "SILENT",
        }
    }
}

/// Explicit calibration maturity state of the learned `TasteHead`.
///
/// Prevents presenting uncalibrated cold-start priors as statistically calibrated probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TasteCalibrationState {
    /// Fewer than 15 real verdicts incorporated; taste scores are advisory priors only.
    ColdStart,
    /// Between 15 and 49 real verdicts incorporated; weights are adapting but not yet mature.
    Warming,
    /// At least 50 real verdicts incorporated; confidence estimates are empirically grounded.
    Calibrated,
}

impl TasteCalibrationState {
    /// Derives calibration maturity from the count of real incorporated verdicts.
    #[must_use]
    pub const fn from_verdict_count(trained_examples: u64) -> Self {
        if trained_examples < 15 {
            Self::ColdStart
        } else if trained_examples < 50 {
            Self::Warming
        } else {
            Self::Calibrated
        }
    }

    /// Returns a compact human-readable label for cards and CLI status output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColdStart => "uncalibrated",
            Self::Warming => "warming",
            Self::Calibrated => "calibrated",
        }
    }
}

/// Complete structured decision returned for a single analyzed symbol.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionVerdict {
    /// Objective head score in `0..=100` (`0` when additive energy is zero).
    pub objective_score: u8,
    /// Strictly additive linear objective hazard energy (invariant under split/merge).
    pub objective_energy: f64,
    /// Taste head probability mapped to `0..=100`.
    pub taste_score: u8,
    /// Raw taste logit before sigmoid mapping.
    pub taste_logit: f64,
    /// Confidence in `[0.0, 1.0]` derived from predictive weight variance (only calibrated when `taste_calibration == Calibrated`).
    pub confidence: f64,
    /// Calibration maturity state of the `TasteHead` that produced this verdict.
    pub taste_calibration: TasteCalibrationState,
    /// Number of real verdicts backing `taste_score`.
    pub taste_verdicts: u64,
    /// Active features that triggered cold-start novelty (`seen_count == 0` or high `sigma`).
    pub novel_features: Vec<String>,
    /// Top attribution entries explaining why this symbol scored as it did.
    pub evidence: Vec<Attribution>,
    /// Final routed action following `Block > BudgetFail > Novel > Ask > Silent`.
    pub action: VerdictAction,
}

/// Frozen safety-floor head using strictly additive linear hazard energy and proof gates.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectiveHead {
    /// Human-readable profile identifier.
    pub name: String,
    /// Deliberate version counter (incremented only on reviewed safety-floor updates).
    pub version: u32,
    /// Intercept used when converting positive hazard energy to `0..=100` score.
    pub bias: f64,
    /// Minimum `0..=100` score that triggers [`VerdictAction::Block`].
    pub floor_threshold: u8,
    /// Strictly non-negative per-feature hazard weights.
    pub weights: BTreeMap<String, f64>,
}

impl ObjectiveHead {
    /// Returns `true` when `features` carries a closed `static_mir` `sabi-cost` proof discharging
    /// the specific objective hazard `feature_name`.
    #[must_use]
    pub fn is_discharged_by_closed_proof(feature_name: &str, features: &FeatureBag) -> bool {
        if features.count_or_zero("cost_proof_closed") == 0 {
            return false;
        }
        let Some(time_ordinal) = features.get("cost_time_class").count() else {
            return false;
        };
        match feature_name {
            "quadratic_loop_op" => time_ordinal <= 3,
            "loop_under_lock" => time_ordinal <= 1,
            _ => false,
        }
    }

    /// Computes strictly additive linear hazard energy without bias or sigmoid capping.
    ///
    /// Splitting one function into two helpers preserves exact total energy, and cramming two
    /// hazardous functions into one cannot hide energy behind the `100` ceiling.
    #[must_use]
    pub fn hazard_energy(&self, features: &FeatureBag) -> f64 {
        let mut energy = 0.0;
        for (name, count) in features.active_present() {
            if Self::is_discharged_by_closed_proof(name, features) {
                continue;
            }
            if let Some(&weight) = self.weights.get(name)
                && weight > 0.0
            {
                let effective = features.effective_value(name).unwrap_or_else(|| f64::from(count));
                energy = weight.mul_add(effective, energy);
            }
        }
        energy
    }

    /// Computes the calibrated objective score in `0..=100` (`0` when `hazard_energy == 0.0`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn score(&self, features: &FeatureBag) -> u8 {
        let energy = self.hazard_energy(features);
        if energy <= 0.0 {
            return 0;
        }
        (sigmoid(self.bias + energy) * 100.0).round().clamp(0.0, 100.0) as u8
    }

    /// Collects exact objective-head and closed-proof-discharge attributions for `features`.
    #[must_use]
    pub fn attributions(&self, features: &FeatureBag) -> Vec<Attribution> {
        let mut out = Vec::new();
        for (name, count) in features.active_present() {
            let Some(&weight) = self.weights.get(name) else {
                continue;
            };
            if weight <= 0.0 {
                continue;
            }
            if Self::is_discharged_by_closed_proof(name, features) {
                out.push(Attribution {
                    feature: format!("{name} (discharged by closed sabi-cost proof)"),
                    scale: FeatureScale::Cost,
                    is_interaction: false,
                    head: "proof",
                    contribution: 0.0,
                    sigma: 0.0,
                });
                continue;
            }
            let effective = features.effective_value(name).unwrap_or_else(|| f64::from(count));
            out.push(Attribution {
                feature: name.to_owned(),
                scale: feature_scale(name),
                is_interaction: false,
                head: "objective",
                contribution: weight * effective,
                sigma: 0.0,
            });
        }
        out
    }

    /// Serializes this [`ObjectiveHead`] to deterministic pretty JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::from("{\n  \"head\": \"objective\",\n  \"name\": ");
        write_json_string(&mut out, &self.name);
        let _ = write!(
            out,
            ",\n  \"version\": {},\n  \"bias\": {:.6},\n  \"floor_threshold\": {},\n  \"weights\": {{",
            self.version, self.bias, self.floor_threshold
        );
        for (idx, (key, val)) in self.weights.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("\n    ");
            write_json_string(&mut out, key);
            let _ = write!(out, ": {val:.6}");
        }
        if !self.weights.is_empty() {
            out.push_str("\n  ");
        }
        out.push_str("}\n}\n");
        out
    }

    /// Parses an [`ObjectiveHead`] from JSON.
    pub fn from_json(input: &str) -> Result<Self, String> {
        let root = parse_json(input)?;
        let name = root
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing `name` in objective head".to_owned())?
            .to_owned();
        let version = root
            .get("version")
            .and_then(JsonValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(1);
        let bias = root
            .get("bias")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "missing numeric `bias` in objective head".to_owned())?;
        let floor_threshold = root
            .get("floor_threshold")
            .and_then(JsonValue::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .unwrap_or(50);
        let raw_weights = root
            .get("weights")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "missing `weights` object in objective head".to_owned())?;
        let mut weights = BTreeMap::new();
        for (key, val) in raw_weights {
            let num = val
                .as_f64()
                .ok_or_else(|| format!("weight `{key}` must be numeric"))?;
            weights.insert(key.clone(), num);
        }
        Ok(Self { name, version, bias, floor_threshold, weights })
    }
}

/// Output of evaluating [`TasteHead`] on a single [`FeatureBag`].
#[derive(Clone, Debug, PartialEq)]
pub struct TasteEvaluation {
    /// Raw taste logit `bias + sum(w_i * x_i) + sum(w_ij * x_i * x_j)`.
    pub logit: f64,
    /// Calibrated taste score in `0..=100`.
    pub score: u8,
    /// Additive positive taste energy (used for monotonic trajectory tracking).
    pub energy: f64,
    /// Predictive standard deviation `sqrt(variance)` across active weights.
    pub predictive_sigma: f64,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Active features that triggered novelty (`seen_count == 0` or `sigma >= novelty_sigma_threshold`).
    pub novel_features: Vec<String>,
    /// Detailed per-feature and per-interaction attributions.
    pub attributions: Vec<Attribution>,
}

/// Continuously learning sparse pairwise taste head with per-weight uncertainty tracking.
#[derive(Clone, Debug, PartialEq)]
pub struct TasteHead {
    /// Profile identifier (for example `"taste-strict-actor"` or `"taste-embedded"`).
    pub name: String,
    /// Baseline logistic intercept.
    pub bias: f64,
    /// Baseline predictive variance when no high-uncertainty features are active.
    pub baseline_variance: f64,
    /// Minimum `0..=100` taste score triggering [`VerdictAction::Ask`].
    pub ask_threshold: u8,
    /// Minimum weight `sigma` at which an active feature triggers [`VerdictAction::Novel`].
    pub novelty_sigma_threshold: f64,
    /// Penalty applied to false-alarm noise verdicts during updates and batch training.
    pub attention_cost_penalty: f64,
    /// Total number of review verdicts incorporated into this profile.
    pub trained_examples: u64,
    /// Solo feature weights keyed by canonical feature name.
    pub weights: BTreeMap<String, WeightStats>,
    /// Sparse pairwise interaction weights keyed by canonical `"a*b"` (`a < b`).
    pub interactions: BTreeMap<String, WeightStats>,
}

impl TasteHead {
    /// Reports whether this taste head has enough real verdict history to claim calibration.
    #[must_use]
    pub const fn calibration_state(&self) -> TasteCalibrationState {
        TasteCalibrationState::from_verdict_count(self.trained_examples)
    }

    /// Formats an explicit calibration badge such as `uncalibrated (n=0)`.
    #[must_use]
    pub fn calibration_label(&self) -> String {
        format!("{} (n={})", self.calibration_state().as_str(), self.trained_examples)
    }

    /// Creates a zero-initialized taste head covering all canonical v2 features with cold-start
    /// uncertainty.
    #[must_use]
    pub fn new_cold_start(name: impl Into<String>, attention_cost_penalty: f64) -> Self {
        let mut weights = BTreeMap::new();
        for spec in CANONICAL_SPECS {
            weights.insert(spec.name.to_owned(), WeightStats::cold_start());
        }
        Self {
            name: name.into(),
            bias: -1.6,
            baseline_variance: 0.08,
            ask_threshold: 55,
            novelty_sigma_threshold: 1.4,
            attention_cost_penalty,
            trained_examples: 0,
            weights,
            interactions: BTreeMap::new(),
        }
    }

    /// Inserts or updates a solo weight entry.
    pub fn set_weight(&mut self, name: impl Into<String>, stats: WeightStats) {
        self.weights.insert(name.into(), stats);
    }

    /// Inserts or updates a pairwise interaction weight entry (`first * second`).
    pub fn set_interaction(&mut self, first: &str, second: &str, stats: WeightStats) {
        if let Some(key) = canonical_pair_key(first, second) {
            self.interactions.insert(key, stats);
        }
    }

    /// Evaluates solo weights, sparse pairwise interactions, uncertainty, and novelty for `features`.
    ///
    /// Features marked [`crate::schema::FeatureValue::Missing`] are skipped completely (never
    /// treated as zero or triggering false novelty).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn evaluate(&self, features: &FeatureBag) -> TasteEvaluation {
        let mut logit = self.bias;
        let mut energy = 0.0;
        let mut variance_sum = self.baseline_variance.max(0.01);
        let mut novel_features = Vec::new();
        let mut attributions = Vec::new();

        for (name, _count) in features.active_present() {
            let Some(effective) = features.effective_value(name) else {
                continue;
            };
            let stats = self.weights.get(name).copied().unwrap_or_else(WeightStats::cold_start);
            let contrib = stats.weight * effective;
            logit += contrib;
            if contrib > 0.0 {
                energy += contrib;
            }
            let clamped = effective.min(2.0);
            variance_sum = (stats.variance * clamped).mul_add(clamped, variance_sum);

            let sigma = stats.sigma();
            let is_novel = stats.seen_count == 0 || sigma >= self.novelty_sigma_threshold;
            if is_novel {
                novel_features.push(name.to_owned());
            }

            if contrib.abs() > 1e-6 || is_novel {
                attributions.push(Attribution {
                    feature: name.to_owned(),
                    scale: feature_scale(name),
                    is_interaction: false,
                    head: "taste",
                    contribution: contrib,
                    sigma,
                });
            }
        }

        for (pair_key, stats) in &self.interactions {
            let Some((left, right)) = split_pair_key(pair_key) else {
                continue;
            };
            let Some(val_left) = features.effective_value(left) else {
                continue;
            };
            let Some(val_right) = features.effective_value(right) else {
                continue;
            };
            if val_left <= 0.0 || val_right <= 0.0 {
                continue;
            }
            let activation = val_left.min(1.5) * val_right.min(1.5);
            let contrib = stats.weight * activation;
            logit += contrib;
            if contrib > 0.0 {
                energy += contrib;
            }
            variance_sum = (0.5 * stats.variance * activation).mul_add(activation, variance_sum);
            if contrib.abs() > 1e-6 {
                attributions.push(Attribution {
                    feature: format!("{left} * {right}"),
                    scale: feature_scale(left),
                    is_interaction: true,
                    head: "taste",
                    contribution: contrib,
                    sigma: stats.sigma(),
                });
            }
        }

        let score = (sigmoid(logit) * 100.0).round().clamp(0.0, 100.0) as u8;
        let predictive_sigma = variance_sum.sqrt();
        let confidence = (1.0 / 0.65_f64.mul_add(predictive_sigma, 1.0)).clamp(0.05, 0.99);

        TasteEvaluation {
            logit,
            score,
            energy,
            predictive_sigma,
            confidence,
            novel_features,
            attributions,
        }
    }

    /// Computes a human-inspectable diff of solo weights, interactions, and uncertainties between
    /// `self` (before) and `other` (after).
    #[must_use]
    pub fn diff(&self, other: &Self) -> HeadDiff {
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        for key in self.weights.keys().chain(other.weights.keys()) {
            keys.insert(key.as_str());
        }
        let mut solo_changes = Vec::new();
        for key in keys {
            let before = self.weights.get(key).copied();
            let after = other.weights.get(key).copied();
            let bw = before.map_or(0.0, |s| s.weight);
            let aw = after.map_or(0.0, |s| s.weight);
            let bs = before.map_or(1.8, WeightStats::sigma);
            let as_ = after.map_or(1.8, WeightStats::sigma);
            if (aw - bw).abs() >= 1e-4 || before.is_none() || after.is_none() {
                solo_changes.push(WeightDelta {
                    key: key.to_owned(),
                    is_interaction: false,
                    before_weight: bw,
                    after_weight: aw,
                    before_sigma: bs,
                    after_sigma: as_,
                    is_new_axis: before.is_none(),
                });
            }
        }

        let mut pair_keys: BTreeSet<&str> = BTreeSet::new();
        for key in self.interactions.keys().chain(other.interactions.keys()) {
            pair_keys.insert(key.as_str());
        }
        let mut pair_changes = Vec::new();
        for key in pair_keys {
            let before = self.interactions.get(key).copied();
            let after = other.interactions.get(key).copied();
            let bw = before.map_or(0.0, |s| s.weight);
            let aw = after.map_or(0.0, |s| s.weight);
            let bs = before.map_or(1.8, WeightStats::sigma);
            let as_ = after.map_or(1.8, WeightStats::sigma);
            if (aw - bw).abs() >= 1e-4 || before.is_none() || after.is_none() {
                pair_changes.push(WeightDelta {
                    key: key.replace('*', " * "),
                    is_interaction: true,
                    before_weight: bw,
                    after_weight: aw,
                    before_sigma: bs,
                    after_sigma: as_,
                    is_new_axis: before.is_none(),
                });
            }
        }

        solo_changes.sort_by(|a, b| b.abs_delta().total_cmp(&a.abs_delta()));
        pair_changes.sort_by(|a, b| b.abs_delta().total_cmp(&a.abs_delta()));

        HeadDiff {
            before_name: self.name.clone(),
            after_name: other.name.clone(),
            bias_before: self.bias,
            bias_after: other.bias,
            solo_changes,
            pair_changes,
        }
    }

    /// Serializes this [`TasteHead`] to deterministic pretty JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::from("{\n  \"head\": \"taste\",\n  \"name\": ");
        write_json_string(&mut out, &self.name);
        let _ = write!(
            out,
            ",\n  \"bias\": {:.6},\n  \"baseline_variance\": {:.6},\n  \"ask_threshold\": {},\n  \"novelty_sigma_threshold\": {:.6},\n  \"attention_cost_penalty\": {:.6},\n  \"trained_examples\": {},\n  \"weights\": {{",
            self.bias,
            self.baseline_variance,
            self.ask_threshold,
            self.novelty_sigma_threshold,
            self.attention_cost_penalty,
            self.trained_examples
        );
        write_weight_map(&mut out, &self.weights);
        out.push_str(",\n  \"interactions\": {");
        write_weight_map(&mut out, &self.interactions);
        out.push_str("\n}\n");
        out
    }

    /// Parses a [`TasteHead`] from JSON.
    pub fn from_json(input: &str) -> Result<Self, String> {
        let root = parse_json(input)?;
        let name = root
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing `name` in taste head".to_owned())?
            .to_owned();
        let bias = root
            .get("bias")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "missing numeric `bias` in taste head".to_owned())?;
        let baseline_variance = root
            .get("baseline_variance")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.08);
        let ask_threshold = root
            .get("ask_threshold")
            .and_then(JsonValue::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .unwrap_or(55);
        let novelty_sigma_threshold = root
            .get("novelty_sigma_threshold")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1.4);
        let attention_cost_penalty = root
            .get("attention_cost_penalty")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.35);
        let trained_examples = root
            .get("trained_examples")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let weights = parse_weight_map(
            root.get("weights")
                .ok_or_else(|| "missing `weights` in taste head".to_owned())?,
        )?;
        let interactions = match root.get("interactions") {
            None | Some(JsonValue::Null) => BTreeMap::new(),
            Some(val) => parse_weight_map(val)?,
        };
        Ok(Self {
            name,
            bias,
            baseline_variance,
            ask_threshold,
            novelty_sigma_threshold,
            attention_cost_penalty,
            trained_examples,
            weights,
            interactions,
        })
    }
}

fn write_weight_map(out: &mut String, map: &BTreeMap<String, WeightStats>) {
    for (idx, (key, stats)) in map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    ");
        write_json_string(out, key);
        let _ = write!(
            out,
            ": {{\"weight\": {:.6}, \"variance\": {:.6}, \"seen_count\": {}}}",
            stats.weight, stats.variance, stats.seen_count
        );
    }
    if !map.is_empty() {
        out.push_str("\n  ");
    }
    out.push('}');
}

fn parse_weight_map(val: &JsonValue) -> Result<BTreeMap<String, WeightStats>, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "expected JSON object for weight map".to_owned())?;
    let mut out = BTreeMap::new();
    for (key, raw) in obj {
        if let Some(flat) = raw.as_f64() {
            out.insert(key.clone(), WeightStats::from_sigma(flat, 0.5, 1));
            continue;
        }
        let weight = raw
            .get("weight")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| format!("missing `weight` for `{key}`"))?;
        let variance = raw
            .get("variance")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.25);
        let seen_count = raw
            .get("seen_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        out.insert(key.clone(), WeightStats { weight, variance, seen_count });
    }
    Ok(out)
}

/// Single weight delta between two [`TasteHead`] profiles.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightDelta {
    pub key: String,
    pub is_interaction: bool,
    pub before_weight: f64,
    pub after_weight: f64,
    pub before_sigma: f64,
    pub after_sigma: f64,
    pub is_new_axis: bool,
}

impl WeightDelta {
    /// Absolute change in weight magnitude.
    #[must_use]
    pub fn abs_delta(&self) -> f64 {
        (self.after_weight - self.before_weight).abs()
    }
}

/// Complete comparison between two [`TasteHead`] snapshots.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadDiff {
    pub before_name: String,
    pub after_name: String,
    pub bias_before: f64,
    pub bias_after: f64,
    pub solo_changes: Vec<WeightDelta>,
    pub pair_changes: Vec<WeightDelta>,
}

impl HeadDiff {
    /// Formats a concise human-readable `sabi-attention diff` report.
    #[must_use]
    pub fn format_report(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Taste diff: {} -> {} (bias: {:+.2} -> {:+.2})",
            self.before_name, self.after_name, self.bias_before, self.bias_after
        );
        for item in &self.solo_changes {
            let prefix = if item.is_new_axis { "+ NEW " } else { "  " };
            let _ = writeln!(
                out,
                "{prefix}{:<34} {:+.2} -> {:+.2}  (sigma {:.2} -> {:.2})",
                item.key,
                item.before_weight,
                item.after_weight,
                item.before_sigma,
                item.after_sigma
            );
        }
        for item in &self.pair_changes {
            let prefix = if item.is_new_axis { "+ PAIR " } else { "  [PAIR] " };
            let _ = writeln!(
                out,
                "{prefix}{:<34} {:+.2} -> {:+.2}  (sigma {:.2} -> {:.2})",
                item.key,
                item.before_weight,
                item.after_weight,
                item.before_sigma,
                item.after_sigma
            );
        }
        out
    }
}

/// Combined Option C Hybrid Dual-Head model (`ObjectiveHead` + `TasteHead`).
#[derive(Clone, Debug, PartialEq)]
pub struct DualHeadModel {
    pub objective: ObjectiveHead,
    pub taste: TasteHead,
}

impl Default for DualHeadModel {
    fn default() -> Self {
        Self { objective: default_objective_head(), taste: default_taste_head() }
    }
}

impl DualHeadModel {
    /// Evaluates a single [`FeatureBag`] and routes to `Block > BudgetFail > Novel > Ask > Silent`,
    /// returning the top-3 highest-magnitude attributions.
    #[must_use]
    pub fn evaluate(&self, features: &FeatureBag, budget_failed: bool) -> AttentionVerdict {
        let objective_energy = self.objective.hazard_energy(features);
        let objective_score = self.objective.score(features);
        let taste_eval = self.taste.evaluate(features);

        let action = if objective_score >= self.objective.floor_threshold {
            VerdictAction::Block
        } else if budget_failed {
            VerdictAction::BudgetFail
        } else if !taste_eval.novel_features.is_empty() {
            VerdictAction::Novel
        } else if taste_eval.score >= self.taste.ask_threshold {
            VerdictAction::Ask
        } else {
            VerdictAction::Silent
        };

        let mut evidence = self.objective.attributions(features);
        evidence.extend(taste_eval.attributions);
        evidence.sort_by(|a, b| {
            b.contribution
                .abs()
                .total_cmp(&a.contribution.abs())
                .then_with(|| b.sigma.total_cmp(&a.sigma))
                .then_with(|| a.feature.cmp(&b.feature))
        });
        evidence.truncate(3);

        AttentionVerdict {
            objective_score,
            objective_energy,
            taste_score: taste_eval.score,
            taste_logit: taste_eval.logit,
            confidence: taste_eval.confidence,
            taste_calibration: self.taste.calibration_state(),
            taste_verdicts: self.taste.trained_examples,
            novel_features: taste_eval.novel_features,
            evidence,
            action,
        }
    }
}

/// Default frozen `ObjectiveHead` calibrated to verified correctness & concurrency invariants.
#[must_use]
pub fn default_objective_head() -> ObjectiveHead {
    let mut weights = BTreeMap::new();
    for (name, weight) in [
        ("lock_across_blocking", 4.5),
        ("lock_order_inversion", 4.8),
        ("nested_locks", 3.6),
        ("async_sync_bridge", 4.2),
        ("panic_under_lock", 3.2),
        ("drop_hazard", 3.6),
        ("unsafe_boundary", 3.0),
        ("unsynced_disk_mutation", 3.4),
        ("unbounded_io_wait", 3.2),
        ("loop_under_lock", 2.4),
        ("quadratic_loop_op", 2.4),
        ("mutation_across_await", 2.6),
        ("non_trivial_drops_under_lock", 2.2),
        ("ignored_io_result", 2.0),
        ("ptr_identity_comparison", 2.4),
        ("unbounded_channel", 2.2),
        ("torn_take_replace_transition", 2.2),
        ("hybrid_atomic_lock_boundary", 2.4),
    ] {
        weights.insert(name.to_owned(), weight);
    }
    ObjectiveHead {
        name: "objective-v2".to_owned(),
        version: 2,
        bias: -2.0,
        floor_threshold: 50,
        weights,
    }
}

/// Default strict-actor [`TasteHead`] seeded with pairwise context interactions and Q-table priors.
#[must_use]
pub fn default_taste_head() -> TasteHead {
    let mut head = TasteHead::new_cold_start("taste-strict-actor-v2", 0.35);
    head.bias = -1.65;
    head.trained_examples = 0;

    for (name, weight, sigma, seen) in [
        ("sync_fields", 0.45, 0.30, 48),
        ("blocking_locks", 0.70, 0.30, 52),
        ("lock_across_blocking", 2.80, 0.25, 35),
        ("nested_locks", 2.20, 0.30, 28),
        ("loop_under_lock", 1.10, 0.35, 30),
        ("non_trivial_drops_under_lock", 1.00, 0.40, 20),
        ("disjoint_clusters", 0.65, 0.35, 40),
        ("leaky_pub_sync", 1.40, 0.35, 25),
        ("thread_spawns", 1.15, 0.40, 22),
        ("bespoke_scheduler", 1.80, 0.45, 16),
        ("fan_in", 0.25, 0.25, 60),
        ("fan_out", 0.20, 0.25, 60),
        ("in_cycle", 1.50, 0.35, 24),
        ("async_sync_bridge", 2.40, 0.30, 18),
        ("ptr_identity_comparison", 1.20, 0.45, 12),
        ("panic_under_lock", 1.90, 0.30, 24),
        ("unbounded_collection", 1.45, 0.35, 34),
        ("unbounded_io_wait", 1.85, 0.35, 20),
        ("drop_hazard", 2.10, 0.30, 22),
        ("ignored_io_result", 1.10, 0.35, 30),
        ("quadratic_loop_op", 1.60, 0.35, 28),
        ("unsafe_boundary", 1.40, 0.30, 36),
        ("mutation_across_await", 1.50, 0.35, 26),
        ("lock_order_inversion", 2.90, 0.25, 16),
        ("unbounded_channel", 1.55, 0.35, 22),
        ("unsynced_disk_mutation", 1.90, 0.35, 18),
        ("oversized_layout", 0.90, 0.45, 16),
        ("torn_take_replace_transition", 1.65, 0.40, 32),
        ("hybrid_atomic_lock_boundary", 1.75, 0.40, 28),
        ("conditional_deadline_clock", 0.95, 0.45, 24),
        ("shared_optional_state", 1.25, 0.40, 30),
        ("dual_index_struct", 1.35, 0.40, 24),
        ("cfg_coupled_module", 0.85, 0.45, 20),
        ("cost_time_class", 0.35, 0.35, 24),
        ("cost_allocs_class", 0.25, 0.35, 24),
        ("cost_assumes_count", 0.40, 0.40, 20),
        ("cost_proof_closed", -2.60, 0.22, 40),
        ("cost_unproved", 0.85, 0.35, 26),
    ] {
        head.set_weight(name, WeightStats::from_sigma(weight, sigma, seen));
    }

    for (left, right, weight, sigma, seen) in [
        ("sync_fields", "mutation_across_await", 2.40, 0.35, 22),
        ("disjoint_clusters", "fan_in", 2.10, 0.35, 26),
        ("loop_under_lock", "cost_unproved", 2.75, 0.35, 20),
        ("unsafe_boundary", "fan_in", 1.85, 0.35, 24),
        ("torn_take_replace_transition", "drop_hazard", 2.20, 0.40, 18),
        ("hybrid_atomic_lock_boundary", "sync_fields", 2.00, 0.40, 18),
        ("shared_optional_state", "blocking_locks", 1.90, 0.40, 20),
    ] {
        head.set_interaction(left, right, WeightStats::from_sigma(weight, sigma, seen));
    }

    head
}

/// Embedded / `no_std` domain [`TasteHead`] seeded from Tier A `embedded_sys` Q-table priors
/// (emphasizing bounded allocations, lost-wakeup atomic races, and stack layout).
#[must_use]
pub fn default_taste_embedded() -> TasteHead {
    let mut head = default_taste_head();
    "taste-embedded-v2".clone_into(&mut head.name);
    head.set_weight("cost_allocs_class", WeightStats::from_sigma(1.40, 0.35, 24));
    head.set_weight("cost_time_class", WeightStats::from_sigma(1.10, 0.35, 24));
    head.set_weight("oversized_layout", WeightStats::from_sigma(1.90, 0.35, 20));
    head.set_weight("unbounded_collection", WeightStats::from_sigma(2.40, 0.30, 30));
    head.set_weight("hybrid_atomic_lock_boundary", WeightStats::from_sigma(2.35, 0.35, 28));
    head.set_interaction(
        "cost_allocs_class",
        "loop_under_lock",
        WeightStats::from_sigma(2.60, 0.35, 16),
    );
    head
}
