//! Tier-1 permanent verdict log (`verdicts.jsonl`), 3-speed `TasteHead` training loop
//! (`< 1 ms` bounded online nudge + `< 50 ms` `Missing`-masked L1/L2 proximal batch re-fit with
//! diagonal Laplace uncertainty), and golden bug regression gate.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;

use crate::dual_head::{
    DualHeadModel, HeadDiff, ObjectiveHead, TasteHead, VerdictAction, WeightStats,
    canonical_pair_key, sigmoid, split_pair_key,
};
use crate::json::{JsonValue, parse_json, write_json_string};
use crate::schema::{CANONICAL_SPECS, FeatureBag};

/// Provenance source of a labeled training example.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerdictSource {
    /// Direct human PR review verdict.
    Human,
    /// Historical verified bug-fix commit from git corpus.
    BugFix,
    /// Discounted future-pain return mined forward from git history (`sabi-discover`).
    ForwardReturn,
    /// Human-merged PR where an agent's fix survived review without revert (weak confirmation).
    MergedPrConfirmation,
}

impl VerdictSource {
    /// Returns the canonical wire label for this source.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::BugFix => "bug_fix",
            Self::ForwardReturn => "forward_return",
            Self::MergedPrConfirmation => "merged_pr",
        }
    }

    /// Parses a wire label into a [`VerdictSource`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "human" => Some(Self::Human),
            "bug_fix" => Some(Self::BugFix),
            "forward_return" => Some(Self::ForwardReturn),
            "merged_pr" => Some(Self::MergedPrConfirmation),
            _ => None,
        }
    }

    /// Default training sample weight for this source.
    #[must_use]
    pub const fn default_weight(self) -> f64 {
        match self {
            Self::Human | Self::BugFix => 1.0,
            Self::ForwardReturn => 0.60,
            Self::MergedPrConfirmation => 0.25,
        }
    }
}

/// Categorical verdict recorded during PR review or batch labeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerdictKind {
    /// Genuine bug or high-value architectural catch (`target = 1.0`).
    RealCatch,
    /// False alarm / unhelpful noise (`target = 0.0`).
    Noise,
    /// Stylistic or taste-only catch (`target = 0.75`).
    TasteOnly,
    /// Ambiguous or deferred (`target = 0.5`).
    Defer,
    /// Continuous numeric target in `[0.0, 1.0]` (e.g., forward-return Q-table labels).
    Continuous,
}

impl VerdictKind {
    /// Returns the canonical wire label for this verdict kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RealCatch => "real_catch",
            Self::Noise => "noise",
            Self::TasteOnly => "taste_only",
            Self::Defer => "defer",
            Self::Continuous => "continuous",
        }
    }

    /// Parses a wire label into a [`VerdictKind`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "real_catch" | "catch" | "true_positive" => Some(Self::RealCatch),
            "noise" | "false_positive" | "dismiss" => Some(Self::Noise),
            "taste_only" | "taste" => Some(Self::TasteOnly),
            "defer" => Some(Self::Defer),
            "continuous" => Some(Self::Continuous),
            _ => None,
        }
    }

    /// Default continuous target value in `[0.0, 1.0]` for this verdict kind.
    #[must_use]
    pub const fn default_target(self) -> f64 {
        match self {
            Self::RealCatch => 1.0,
            Self::Noise => 0.0,
            Self::TasteOnly => 0.75,
            Self::Defer | Self::Continuous => 0.5,
        }
    }
}

/// Immutable source anchor enabling deterministic retroactive axis backfill (`sabi-attention backfill`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceAnchor {
    pub repo: String,
    pub commit_sha: String,
    pub crate_name: String,
    pub symbol: String,
    pub span: Option<String>,
    pub extractor_version: String,
    pub cost_driver_digest: Option<String>,
}

/// Single Tier-1 permanent record stored as one JSON line in `verdicts.jsonl`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerdictEntry {
    pub anchor: SourceAnchor,
    pub kind: VerdictKind,
    pub source: VerdictSource,
    /// Continuous target probability in `[0.0, 1.0]`.
    pub target: f64,
    /// Relative example weight (`1.0` for human, `0.25` for merged-PR confirmation, etc.).
    pub sample_weight: f64,
    pub note: String,
    pub timestamp_unix_secs: u64,
    /// Compact per-symbol 4-scale feature snapshot (`Present | Missing`).
    pub features: FeatureBag,
}

impl VerdictEntry {
    /// Serializes this entry as a single compact deterministic JSONL line (without trailing newline).
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::from("{\"repo\":");
        write_json_string(&mut out, &self.anchor.repo);
        out.push_str(",\"commit_sha\":");
        write_json_string(&mut out, &self.anchor.commit_sha);
        out.push_str(",\"crate_name\":");
        write_json_string(&mut out, &self.anchor.crate_name);
        out.push_str(",\"symbol\":");
        write_json_string(&mut out, &self.anchor.symbol);
        out.push_str(",\"span\":");
        match &self.anchor.span {
            Some(span) => write_json_string(&mut out, span),
            None => out.push_str("null"),
        }
        out.push_str(",\"extractor_version\":");
        write_json_string(&mut out, &self.anchor.extractor_version);
        out.push_str(",\"cost_driver_digest\":");
        match &self.anchor.cost_driver_digest {
            Some(digest) => write_json_string(&mut out, digest),
            None => out.push_str("null"),
        }
        out.push_str(",\"kind\":");
        write_json_string(&mut out, self.kind.as_str());
        out.push_str(",\"source\":");
        write_json_string(&mut out, self.source.as_str());
        let _ = write!(
            out,
            ",\"target\":{:.6},\"sample_weight\":{:.6},\"note\":",
            self.target.clamp(0.0, 1.0),
            self.sample_weight.max(0.0)
        );
        write_json_string(&mut out, &self.note);
        let _ = write!(out, ",\"timestamp_unix_secs\":{},\"features\":", self.timestamp_unix_secs);
        self.features.write_json(&mut out);
        out.push('}');
        out
    }

    /// Parses one JSONL line into a [`VerdictEntry`].
    pub fn from_json_line(line: &str) -> Result<Self, String> {
        let root = parse_json(line)?;
        let req_str = |key: &str| -> Result<String, String> {
            root.get(key)
                .and_then(JsonValue::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("missing string field `{key}` in verdict line"))
        };
        let opt_str = |key: &str| -> Option<String> {
            root.get(key).and_then(JsonValue::as_str).map(str::to_owned)
        };

        let kind_str = req_str("kind")?;
        let kind = VerdictKind::parse(&kind_str)
            .ok_or_else(|| format!("unknown verdict kind `{kind_str}`"))?;
        let source_str = opt_str("source").unwrap_or_else(|| "human".to_owned());
        let source = VerdictSource::parse(&source_str)
            .ok_or_else(|| format!("unknown verdict source `{source_str}`"))?;
        let target = root
            .get("target")
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| kind.default_target())
            .clamp(0.0, 1.0);
        let sample_weight = root
            .get("sample_weight")
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| source.default_weight())
            .max(0.0);
        let note = opt_str("note").unwrap_or_default();
        let timestamp_unix_secs = root
            .get("timestamp_unix_secs")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let features_val = root
            .get("features")
            .ok_or_else(|| "missing `features` in verdict line".to_owned())?;
        let features = FeatureBag::from_json_value(features_val)?;

        Ok(Self {
            anchor: SourceAnchor {
                repo: req_str("repo")?,
                commit_sha: req_str("commit_sha")?,
                crate_name: req_str("crate_name")?,
                symbol: req_str("symbol")?,
                span: opt_str("span"),
                extractor_version: opt_str("extractor_version")
                    .unwrap_or_else(|| "v2".to_owned()),
                cost_driver_digest: opt_str("cost_driver_digest"),
            },
            kind,
            source,
            target,
            sample_weight,
            note,
            timestamp_unix_secs,
            features,
        })
    }
}

/// Appends one [`VerdictEntry`] to a `verdicts.jsonl` file (creating parent directories if needed).
pub fn append_verdict_jsonl(path: &Path, entry: &VerdictEntry) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create directory {}: {err}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| format!("failed to open {}: {err}", path.display()))?;
    writeln!(file, "{}", entry.to_json_line())
        .map_err(|err| format!("failed to append verdict to {}: {err}", path.display()))
}

/// Loads all [`VerdictEntry`] records from a `verdicts.jsonl` file.
pub fn load_verdicts_jsonl(path: &Path) -> Result<Vec<VerdictEntry>, String> {
    let text = fs::read_to_string(path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    parse_verdicts_jsonl(&text)
}

/// Parses a `verdicts.jsonl` string into [`VerdictEntry`] records.
pub fn parse_verdicts_jsonl(input: &str) -> Result<Vec<VerdictEntry>, String> {
    let mut out = Vec::new();
    for (idx, raw_line) in input.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = VerdictEntry::from_json_line(trimmed)
            .map_err(|err| format!("line {}: {err}", idx + 1))?;
        out.push(parsed);
    }
    Ok(out)
}

/// Hyperparameters for bounded `< 1 ms` online `TasteHead` updates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnlineNudgeConfig {
    /// Base learning rate for one human verdict.
    pub learning_rate: f64,
    /// Hard per-click clamp so one noisy verdict cannot blow up any single weight.
    pub max_single_step: f64,
    /// Weight range clamp `[-max_abs_weight, +max_abs_weight]`.
    pub max_abs_weight: f64,
    /// Minimum posterior variance floor (prevents overconfident collapse).
    pub min_variance: f64,
}

impl Default for OnlineNudgeConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.35,
            max_single_step: 0.45,
            max_abs_weight: 4.5,
            min_variance: 0.025,
        }
    }
}

/// Applies one bounded `< 1 ms` online update to `taste` from a single [`VerdictEntry`].
///
/// Strictly skips `Missing` features (never treating them as `0`), never mutates `ObjectiveHead`,
/// and shrinks diagonal posterior variance (`sigma^2`) on every observed feature.
pub fn apply_online_nudge(
    taste: &mut TasteHead,
    entry: &VerdictEntry,
    config: OnlineNudgeConfig,
) {
    let eval = taste.evaluate(&entry.features);
    let pred = sigmoid(eval.logit);
    let mut err = entry.target - pred;
    if entry.target < 0.25 {
        err *= 1.0 + taste.attention_cost_penalty;
    }
    let scale = config.learning_rate * entry.sample_weight;
    let hess = (pred * (1.0 - pred)).max(0.05) * entry.sample_weight;

    // Gentle bias update.
    let bias_step = (scale * 0.25 * err).clamp(-0.20, 0.20);
    taste.bias = (taste.bias + bias_step).clamp(-4.0, 2.0);

    // Update active present solo weights only (Missing entries are untouched).
    let active: Vec<(String, f64)> = entry
        .features
        .active_present()
        .filter_map(|(name, _)| {
            entry
                .features
                .effective_value(name)
                .map(|val| (name.to_owned(), val))
        })
        .collect();

    for (name, val) in &active {
        let stats = taste
            .weights
            .entry(name.clone())
            .or_insert_with(WeightStats::cold_start);
        // Scale step slightly by current uncertainty so novel axes calibrate faster.
        let adaptive = (stats.sigma() / 0.8).clamp(0.4, 1.8);
        let delta = (scale * adaptive * err * val.min(2.0))
            .clamp(-config.max_single_step, config.max_single_step);
        stats.weight = (stats.weight + delta).clamp(-config.max_abs_weight, config.max_abs_weight);
        let inv_var = (1.0 / stats.variance.max(config.min_variance)) + hess * val.min(2.0).powi(2);
        stats.variance = (1.0 / inv_var).max(config.min_variance);
        stats.seen_count = stats.seen_count.saturating_add(1);
    }

    // Update existing active pairwise interactions (and seed new pairs only when both are present).
    for i in 0..active.len() {
        for j in (i + 1)..active.len() {
            let Some(pair_key) = canonical_pair_key(&active[i].0, &active[j].0) else {
                continue;
            };
            if let Some(stats) = taste.interactions.get_mut(&pair_key) {
                let act = active[i].1.min(1.5) * active[j].1.min(1.5);
                let delta = (scale * 0.8 * err * act)
                    .clamp(-config.max_single_step, config.max_single_step);
                stats.weight =
                    (stats.weight + delta).clamp(-config.max_abs_weight, config.max_abs_weight);
                let inv_var = (1.0 / stats.variance.max(config.min_variance)) + hess * act * act;
                stats.variance = (1.0 / inv_var).max(config.min_variance);
                stats.seen_count = stats.seen_count.saturating_add(1);
            }
        }
    }

    taste.trained_examples = taste.trained_examples.saturating_add(1);
}

/// Configuration for `< 50 ms` `Missing`-masked L1/L2 proximal batch re-fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchFitConfig {
    /// Number of proximal gradient epochs.
    pub epochs: usize,
    /// Gradient descent step size.
    pub learning_rate: f64,
    /// L1 sparsity strength (prunes dead/collinear features and noise pairs back to `0.0`).
    pub l1_lambda: f64,
    /// L2 ridge regularization strength (also sets Laplace prior precision).
    pub l2_lambda: f64,
    /// Minimum number of verdicts containing both `(a, b)` to consider a candidate pairwise interaction.
    pub min_pair_support: usize,
    /// Absolute magnitude below which sparse pairwise interactions are pruned cleanly.
    pub pair_prune_threshold: f64,
    /// Maximum absolute magnitude for any fitted weight.
    pub max_abs_weight: f64,
}

impl Default for BatchFitConfig {
    fn default() -> Self {
        Self {
            epochs: 220,
            learning_rate: 0.20,
            l1_lambda: 0.04,
            l2_lambda: 0.25,
            min_pair_support: 3,
            pair_prune_threshold: 0.12,
            max_abs_weight: 4.5,
        }
    }
}

/// Summary metrics emitted after a batch L1/L2 re-fit.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchFitSummary {
    pub verdicts_used: usize,
    pub active_solo_weights: usize,
    pub active_interactions: usize,
    pub pruned_interactions: usize,
    pub mean_log_loss: f64,
}

fn soft_threshold(value: f64, threshold: f64) -> f64 {
    if value > threshold {
        value - threshold
    } else if value < -threshold {
        value + threshold
    } else {
        0.0
    }
}

/// Fits a fresh [`TasteHead`] from scratch over `verdicts` using `Missing`-masked L1/L2 proximal
/// gradient descent and computes exact diagonal Laplace uncertainties (`±sigma`).
///
/// - Entries where an axis is [`crate::schema::FeatureValue::Missing`] contribute zero gradient and
///   zero Hessian curvature to that axis (and its pairs), never falsely teaching absence.
/// - Collinear proxy weights naturally shift credit onto sharper features/interactions under L1/L2.
/// - Preserves any unseen canonical axes as cold-start priors (`seen_count = 0`, `sigma = 1.8`).
#[must_use]
pub fn fit_taste_batch(
    name: impl Into<String>,
    base_template: &TasteHead,
    verdicts: &[VerdictEntry],
    config: BatchFitConfig,
) -> (TasteHead, BatchFitSummary) {
    let mut solo_keys: BTreeSet<String> = CANONICAL_SPECS
        .iter()
        .map(|spec| spec.name.to_owned())
        .collect();
    for key in base_template.weights.keys() {
        solo_keys.insert(key.clone());
    }
    for entry in verdicts {
        for key in entry.features.values.keys() {
            solo_keys.insert(key.clone());
        }
    }

    // Count pair support across verdicts (strictly where both sides are Present and > 0).
    let mut pair_support: BTreeMap<String, usize> = BTreeMap::new();
    for entry in verdicts {
        let active: Vec<&str> = entry.features.active_present().map(|(k, _)| k).collect();
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                if let Some(pk) = canonical_pair_key(active[i], active[j]) {
                    *pair_support.entry(pk).or_insert(0) += 1;
                }
            }
        }
    }

    let mut pair_keys: BTreeSet<String> = base_template.interactions.keys().cloned().collect();
    for (pk, count) in &pair_support {
        if *count >= config.min_pair_support {
            pair_keys.insert(pk.clone());
        }
    }

    let mut bias = base_template.bias;
    let mut w_solo: BTreeMap<String, f64> = solo_keys.iter().map(|k| (k.clone(), 0.0)).collect();
    let mut w_pair: BTreeMap<String, f64> = pair_keys.iter().map(|k| (k.clone(), 0.0)).collect();

    let total_weight: f64 = verdicts
        .iter()
        .map(|entry| entry.sample_weight)
        .sum::<f64>()
        .max(1.0);

    // Precompute active present solo/pair features per verdict for fast epochs.
    let mut encoded: Vec<(f64, f64, Vec<(String, f64)>, Vec<(String, f64)>)> =
        Vec::with_capacity(verdicts.len());
    let mut solo_seen: BTreeMap<String, u64> = BTreeMap::new();
    let mut pair_seen: BTreeMap<String, u64> = BTreeMap::new();

    for entry in verdicts {
        let mut s_vec = Vec::new();
        for key in &solo_keys {
            if let Some(val) = entry.features.effective_value(key) {
                *solo_seen.entry(key.clone()).or_insert(0) += 1;
                if val > 0.0 {
                    s_vec.push((key.clone(), val));
                }
            }
        }
        let mut p_vec = Vec::new();
        for pk in &pair_keys {
            if let Some((left, right)) = split_pair_key(pk)
                && let (Some(vl), Some(vr)) = (
                    entry.features.effective_value(left),
                    entry.features.effective_value(right),
                )
            {
                *pair_seen.entry(pk.clone()).or_insert(0) += 1;
                if vl > 0.0 && vr > 0.0 {
                    p_vec.push((pk.clone(), vl.min(1.5) * vr.min(1.5)));
                }
            }
        }
        let mut eff_w = entry.sample_weight;
        if entry.target < 0.25 {
            eff_w *= 1.0 + base_template.attention_cost_penalty;
        }
        encoded.push((entry.target, eff_w, s_vec, p_vec));
    }

    for _ in 0..config.epochs {
        let mut g_bias = 0.0;
        let mut g_solo: BTreeMap<&str, f64> = BTreeMap::new();
        let mut g_pair: BTreeMap<&str, f64> = BTreeMap::new();

        for (target, eff_w, s_vec, p_vec) in &encoded {
            let mut z = bias;
            for (k, val) in s_vec {
                if let Some(&w) = w_solo.get(k) {
                    z = w.mul_add(*val, z);
                }
            }
            for (pk, act) in p_vec {
                if let Some(&w) = w_pair.get(pk) {
                    z = w.mul_add(*act, z);
                }
            }
            let diff = (sigmoid(z) - target) * eff_w;
            g_bias += diff;
            for (k, val) in s_vec {
                *g_solo.entry(k.as_str()).or_insert(0.0) += diff * val;
            }
            for (pk, act) in p_vec {
                *g_pair.entry(pk.as_str()).or_insert(0.0) += diff * act;
            }
        }

        bias = (bias - config.learning_rate * (g_bias / total_weight)).clamp(-4.0, 2.0);
        let l1_step = config.learning_rate * config.l1_lambda;

        for (k, w) in &mut w_solo {
            if solo_seen.get(k).copied().unwrap_or(0) == 0 {
                continue;
            }
            let grad = g_solo.get(k.as_str()).copied().unwrap_or(0.0) / total_weight
                + config.l2_lambda * (*w) / total_weight;
            let stepped = *w - config.learning_rate * grad;
            *w = soft_threshold(stepped, l1_step)
                .clamp(-config.max_abs_weight, config.max_abs_weight);
        }

        for (pk, w) in &mut w_pair {
            if pair_seen.get(pk).copied().unwrap_or(0) == 0 {
                continue;
            }
            let grad = g_pair.get(pk.as_str()).copied().unwrap_or(0.0) / total_weight
                + config.l2_lambda * (*w) / total_weight;
            let stepped = *w - config.learning_rate * grad;
            *w = soft_threshold(stepped, l1_step)
                .clamp(-config.max_abs_weight, config.max_abs_weight);
        }
    }

    // Compute exact diagonal Laplace curvature (posterior variance) and mean log-loss.
    let mut h_solo: BTreeMap<&str, f64> = BTreeMap::new();
    let mut h_pair: BTreeMap<&str, f64> = BTreeMap::new();
    let mut log_loss_sum = 0.0;

    for (target, eff_w, s_vec, p_vec) in &encoded {
        let mut z = bias;
        for (k, val) in s_vec {
            if let Some(&w) = w_solo.get(k) {
                z = w.mul_add(*val, z);
            }
        }
        for (pk, act) in p_vec {
            if let Some(&w) = w_pair.get(pk) {
                z = w.mul_add(*act, z);
            }
        }
        let p = sigmoid(z).clamp(1e-6, 1.0 - 1e-6);
        let curv = p * (1.0 - p) * eff_w;
        log_loss_sum += -eff_w * (target * p.ln() + (1.0 - target) * (1.0 - p).ln());
        for (k, val) in s_vec {
            *h_solo.entry(k.as_str()).or_insert(0.0) += curv * val * val;
        }
        for (pk, act) in p_vec {
            *h_pair.entry(pk.as_str()).or_insert(0.0) += curv * act * act;
        }
    }

    let mut fitted = TasteHead {
        name: name.into(),
        bias,
        baseline_variance: base_template.baseline_variance,
        ask_threshold: base_template.ask_threshold,
        novelty_sigma_threshold: base_template.novelty_sigma_threshold,
        attention_cost_penalty: base_template.attention_cost_penalty,
        trained_examples: verdicts.len() as u64,
        weights: BTreeMap::new(),
        interactions: BTreeMap::new(),
    };

    let mut active_solo_weights = 0usize;
    for (k, w) in w_solo {
        let seen = solo_seen.get(&k).copied().unwrap_or(0);
        if seen == 0 {
            fitted.weights.insert(k, WeightStats::cold_start());
            continue;
        }
        if w.abs() > 1e-4 {
            active_solo_weights += 1;
        }
        let precision = config.l2_lambda + h_solo.get(k.as_str()).copied().unwrap_or(0.0);
        let variance = (1.0 / precision.max(0.30)).clamp(0.025, 3.24);
        fitted.weights.insert(k, WeightStats { weight: w, variance, seen_count: seen });
    }

    let mut active_interactions = 0usize;
    let mut pruned_interactions = 0usize;
    for (pk, w) in w_pair {
        let seen = pair_seen.get(&pk).copied().unwrap_or(0);
        if w.abs() < config.pair_prune_threshold {
            pruned_interactions += 1;
            continue;
        }
        active_interactions += 1;
        let precision = config.l2_lambda + h_pair.get(pk.as_str()).copied().unwrap_or(0.0);
        let variance = (1.0 / precision.max(0.30)).clamp(0.03, 3.24);
        fitted
            .interactions
            .insert(pk, WeightStats { weight: w, variance, seen_count: seen });
    }

    let summary = BatchFitSummary {
        verdicts_used: verdicts.len(),
        active_solo_weights,
        active_interactions,
        pruned_interactions,
        mean_log_loss: log_loss_sum / total_weight,
    };

    (fitted, summary)
}

/// Golden regression case locking recall on verified real bugs and quietness on clean controls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenCase {
    pub id: String,
    /// `true` => must alert (`Block`, `Ask`, or `Novel`); `false` => must remain `Silent`.
    pub expect_alert: bool,
    pub features: FeatureBag,
}

/// Result of running the golden regression gate before accepting a profile update.
#[derive(Clone, Debug, PartialEq)]
pub struct GoldenGateResult {
    pub passed: bool,
    pub bug_recall: f64,
    pub clean_quiet_rate: f64,
    pub failures: Vec<String>,
}

/// Built-in golden regression suite anchored to verified real bugs (`revm`, `tokio`, `example_app`)
/// and clean controls (`sabi-cost` closed proofs, small leaf mutexes).
#[must_use]
pub fn default_golden_suite() -> Vec<GoldenCase> {
    let mut async_deadlock = FeatureBag::new_zeroed_without_cost();
    async_deadlock.set_present("lock_across_blocking", 1);
    async_deadlock.set_present("async_sync_bridge", 1);

    let mut dns_unbounded = FeatureBag::new_zeroed_without_cost();
    dns_unbounded.set_present("unbounded_io_wait", 1);
    dns_unbounded.set_present("unbounded_channel", 1);

    let mut store_durability = FeatureBag::new_zeroed_without_cost();
    store_durability.set_present("unsynced_disk_mutation", 1);

    let mut unproved_lock_loop = FeatureBag::new_zeroed_without_cost();
    unproved_lock_loop.set_present("loop_under_lock", 1);
    unproved_lock_loop.set_present("cost_unproved", 1);

    let mut clean_proved_loop = FeatureBag::new_zeroed_without_cost();
    clean_proved_loop.set_present("quadratic_loop_op", 1);
    clean_proved_loop.set_present("cost_proof_closed", 1);
    clean_proved_loop.set_present("cost_time_class", 2);

    let mut clean_leaf_mutex = FeatureBag::new_zeroed_without_cost();
    clean_leaf_mutex.set_present("sync_fields", 1);

    vec![
        GoldenCase {
            id: "revm_async_db_deadlock".to_owned(),
            expect_alert: true,
            features: async_deadlock,
        },
        GoldenCase {
            id: "example_app_dns_deadline".to_owned(),
            expect_alert: true,
            features: dns_unbounded,
        },
        GoldenCase {
            id: "example_app_store_durability".to_owned(),
            expect_alert: true,
            features: store_durability,
        },
        GoldenCase {
            id: "unproved_loop_under_lock".to_owned(),
            expect_alert: true,
            features: unproved_lock_loop,
        },
        GoldenCase {
            id: "closed_proof_subquadratic_control".to_owned(),
            expect_alert: false,
            features: clean_proved_loop,
        },
        GoldenCase {
            id: "leaf_solo_mutex_control".to_owned(),
            expect_alert: false,
            features: clean_leaf_mutex,
        },
    ]
}

/// Evaluates `(objective, candidate_taste)` against a golden regression suite.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn check_golden_regression(
    objective: &ObjectiveHead,
    candidate_taste: &TasteHead,
    suite: &[GoldenCase],
) -> GoldenGateResult {
    let model = DualHeadModel { objective: objective.clone(), taste: candidate_taste.clone() };
    let mut bug_total = 0usize;
    let mut bug_hits = 0usize;
    let mut clean_total = 0usize;
    let mut clean_quiet = 0usize;
    let mut failures = Vec::new();

    for case in suite {
        let verdict = model.evaluate(&case.features, false);
        let alerted = !matches!(verdict.action, VerdictAction::Silent);
        if case.expect_alert {
            bug_total += 1;
            if alerted {
                bug_hits += 1;
            } else {
                failures.push(format!(
                    "MISSED golden bug `{}` (obj={}, taste={}, action={})",
                    case.id,
                    verdict.objective_score,
                    verdict.taste_score,
                    verdict.action.as_str()
                ));
            }
        } else {
            clean_total += 1;
            if !alerted {
                clean_quiet += 1;
            } else {
                failures.push(format!(
                    "FALSE ALARM on golden control `{}` (obj={}, taste={}, action={})",
                    case.id,
                    verdict.objective_score,
                    verdict.taste_score,
                    verdict.action.as_str()
                ));
            }
        }
    }

    let bug_recall = if bug_total == 0 { 1.0 } else { bug_hits as f64 / bug_total as f64 };
    let clean_quiet_rate =
        if clean_total == 0 { 1.0 } else { clean_quiet as f64 / clean_total as f64 };

    GoldenGateResult {
        passed: failures.is_empty(),
        bug_recall,
        clean_quiet_rate,
        failures,
    }
}

/// Runs a complete gated batch re-fit: fits `candidate`, evaluates the golden regression gate, and
/// returns the human-readable [`HeadDiff`] preview alongside the gate outcome.
#[must_use]
pub fn gated_retrain_taste(
    objective: &ObjectiveHead,
    previous_taste: &TasteHead,
    verdicts: &[VerdictEntry],
    fit_config: BatchFitConfig,
    golden_suite: &[GoldenCase],
) -> (TasteHead, BatchFitSummary, HeadDiff, GoldenGateResult) {
    let (candidate, summary) =
        fit_taste_batch(previous_taste.name.clone(), previous_taste, verdicts, fit_config);
    let diff = previous_taste.diff(&candidate);
    let gate = check_golden_regression(objective, &candidate, golden_suite);
    (candidate, summary, diff, gate)
}
