//! Named attention scoring profiles (`objective` vs `taste`) with interpretable linear-logistic scoring.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::error::ScorerError;
use crate::features::{CANONICAL_FEATURES, FeatureVector};
use crate::json::{self, JsonNumber, JsonValue};

/// Head classification distinguishing objective correctness hazards from architectural taste.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileKind {
    /// High-precision head focused on objective concurrency bugs (deadlocks, blocking under lock).
    Objective,
    /// Opinionated head encoding team or personal architectural taste (e.g., strict actor isolation).
    Taste,
}

impl ProfileKind {
    /// Returns the canonical wire string for this profile kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Objective => "objective",
            Self::Taste => "taste",
        }
    }

    /// Parses a profile kind from its wire string (`"objective"` or `"taste"`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "objective" => Some(Self::Objective),
            "taste" => Some(Self::Taste),
            _ => None,
        }
    }
}

/// Inspectable linear-logistic salience model over MIR/HIR features.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionProfile {
    /// Human-readable identifier (for example, `"objective"` or `"taste-strict-actor"`).
    pub name: String,
    /// Whether this profile scores objective hazards or architectural taste.
    pub kind: ProfileKind,
    /// Logistic intercept controlling baseline salience when all features are zero.
    pub bias: f64,
    /// Per-feature weights stored in deterministic alphabetical key order.
    pub weights: BTreeMap<String, f64>,
    /// Penalty applied to discharged false alarms during online RL updates and batch training.
    pub attention_cost_penalty: f64,
    /// Total number of labeled or bandit feedback examples incorporated into this profile.
    pub trained_examples: u64,
}

impl AttentionProfile {
    /// Creates a deterministically zero-initialized profile covering all canonical MIR features.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: ProfileKind, attention_cost_penalty: f64) -> Self {
        let mut weights = BTreeMap::new();
        for feature in CANONICAL_FEATURES {
            weights.insert(feature.to_owned(), 0.0);
        }
        Self { name: name.into(), kind, bias: 0.0, weights, attention_cost_penalty, trained_examples: 0 }
    }

    /// Computes the raw linear logit `bias + sum_i (weight_i * scaled(feature_i))`.
    ///
    /// Unbounded graph counts (`fan_in`, `fan_out`) use sublinear `ln(1 + x)` scaling so widely
    /// shared leaf error/value types do not linearly drown out real concurrency hazards.
    #[must_use]
    pub fn logit(&self, features: &FeatureVector) -> f64 {
        let mut total = self.bias;
        for (name, value) in features.entries() {
            if value == 0 {
                continue;
            }
            if let Some(&weight) = self.weights.get(&name) {
                total = weight.mul_add(effective_feature_value(&name, value), total);
            }
        }
        total
    }

    /// Computes strictly additive linear hazard energy `sum_i max(0, weight_i * effective_value_i)`
    /// without bias or sigmoid saturation capping.
    ///
    /// Additive energy is invariant under function splits and merges: extracting a helper function
    /// cannot artificially inflate energy, and cramming two risky functions into one monolithic
    /// function cannot hide energy behind the `100` sigmoid ceiling.
    #[must_use]
    pub fn hazard_energy(&self, features: &FeatureVector) -> f64 {
        let mut total = 0.0f64;
        for (name, value) in features.entries() {
            if value == 0 {
                continue;
            }
            if let Some(&weight) = self.weights.get(&name)
                && weight > 0.0
            {
                let contribution = weight * effective_feature_value(&name, value);
                if contribution > 0.0 {
                    total += contribution;
                }
            }
        }
        total
    }

    /// Computes the calibrated salience probability `sigmoid(logit)` in `[0.0, 1.0]`.
    #[must_use]
    pub fn probability(&self, features: &FeatureVector) -> f64 {
        sigmoid(self.logit(features))
    }

    /// Maps the deterministic sigmoid probability to an integer salience score in `0..=100`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn score(&self, features: &FeatureVector) -> u8 {
        let scaled = (self.probability(features) * 100.0).round().clamp(0.0, 100.0);
        scaled as u8
    }

    /// Returns active feature contributions `(feature_name, weight * value)` ranked by descending
    /// absolute magnitude so every salience score is directly inspectable.
    ///
    /// Features with zero count or zero weight are omitted because they do not shift the logit.
    /// Equal absolute contributions break ties alphabetically by feature name.
    #[must_use]
    pub fn explain(&self, features: &FeatureVector) -> Vec<(String, f64)> {
        let mut contributions = Vec::new();
        for (name, value) in features.entries() {
            if value == 0 {
                continue;
            }
            let Some(&weight) = self.weights.get(&name) else {
                continue;
            };
            let contribution = weight * effective_feature_value(&name, value);
            if contribution.abs() > 0.0 {
                contributions.push((name, contribution));
            }
        }
        contributions.sort_by(|left, right| right.1.abs().total_cmp(&left.1.abs()).then_with(|| left.0.cmp(&right.0)));
        contributions
    }

    /// Validates that all numeric fields in this profile are finite and non-negative where required.
    pub fn validate(&self) -> Result<(), ScorerError> {
        if self.name.trim().is_empty() {
            return Err(ScorerError::InvalidProfile("profile name must not be empty".to_owned()));
        }
        if !self.bias.is_finite() {
            return Err(ScorerError::InvalidProfile("profile bias must be finite".to_owned()));
        }
        if !self.attention_cost_penalty.is_finite() || self.attention_cost_penalty < 0.0 {
            return Err(ScorerError::InvalidProfile(
                "attention_cost_penalty must be a finite non-negative number".to_owned(),
            ));
        }
        for (feature, &weight) in &self.weights {
            if !weight.is_finite() {
                return Err(ScorerError::InvalidProfile(format!("weight for feature '{feature}' must be finite")));
            }
        }
        Ok(())
    }

    /// Serializes this profile into a [`JsonValue::Object`].
    pub fn to_json_value(&self) -> Result<JsonValue, ScorerError> {
        self.validate()?;
        let mut weights_object = BTreeMap::new();
        for (feature, &weight) in &self.weights {
            weights_object.insert(feature.clone(), JsonValue::Number(JsonNumber::Float(normalize_zero(weight))));
        }

        let mut root = BTreeMap::new();
        root.insert("name".to_owned(), JsonValue::String(self.name.clone()));
        root.insert("kind".to_owned(), JsonValue::String(self.kind.as_str().to_owned()));
        root.insert("bias".to_owned(), JsonValue::Number(JsonNumber::Float(normalize_zero(self.bias))));
        root.insert(
            "attention_cost_penalty".to_owned(),
            JsonValue::Number(JsonNumber::Float(normalize_zero(self.attention_cost_penalty))),
        );
        root.insert("trained_examples".to_owned(), JsonValue::Number(JsonNumber::Uint(self.trained_examples)));
        root.insert("weights".to_owned(), JsonValue::Object(weights_object));
        Ok(JsonValue::Object(root))
    }

    /// Serializes this profile as deterministic pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, ScorerError> {
        let value = self.to_json_value()?;
        json::to_pretty_string(&value)
    }

    /// Parses an [`AttentionProfile`] from JSON text.
    pub fn from_json(input: &str) -> Result<Self, ScorerError> {
        let value = json::parse(input)?;
        Self::from_json_value(&value)
    }

    /// Parses an [`AttentionProfile`] from an already-parsed [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, ScorerError> {
        let object = value.as_object()?;
        let name = required_field(object, "name")?.as_str()?.to_owned();
        let kind_raw = required_field(object, "kind")?.as_str()?;
        let kind = ProfileKind::parse(kind_raw).ok_or_else(|| {
            ScorerError::InvalidProfile(format!("unknown profile kind '{kind_raw}' (expected 'objective' or 'taste')"))
        })?;
        let bias = required_field(object, "bias")?.as_f64()?;
        let attention_cost_penalty = required_field(object, "attention_cost_penalty")?.as_f64()?;
        let trained_examples = required_field(object, "trained_examples")?.as_u64()?;
        let weights_map = required_field(object, "weights")?.as_object()?;

        let mut weights = BTreeMap::new();
        for (feature, raw_weight) in weights_map {
            let weight = raw_weight
                .as_f64()
                .map_err(|err| ScorerError::InvalidProfile(format!("invalid weight for feature '{feature}': {err}")))?;
            weights.insert(feature.clone(), weight);
        }

        let profile = Self { name, kind, bias, weights, attention_cost_penalty, trained_examples };
        profile.validate()?;
        Ok(profile)
    }
}

/// Numerically stable logistic sigmoid mapping `(-inf, +inf)` into `[0.0, 1.0]`.
#[must_use]
pub fn sigmoid(logit: f64) -> f64 {
    if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let exp_pos = logit.exp();
        exp_pos / (1.0 + exp_pos)
    }
}

/// Returns the calibrated default `objective` profile prioritizing compiler-verified lock hazards.
#[must_use]
pub fn default_objective() -> AttentionProfile {
    let mut weights = BTreeMap::new();
    let calibrated = [
        ("sync_fields", 0.25),
        ("blocking_locks", 0.80),
        ("lock_across_blocking", 3.20),
        ("nested_locks", 2.80),
        ("loop_under_lock", 2.20),
        ("non_trivial_drops_under_lock", 1.90),
        ("disjoint_clusters", 0.00),
        ("leaky_pub_sync", 0.15),
        ("thread_spawns", 0.35),
        ("bespoke_scheduler", 0.40),
        ("fan_in", 0.00),
        ("fan_out", 0.00),
        ("in_cycle", 0.60),
        ("async_sync_bridge", 2.60),
        ("ptr_identity_comparison", 2.10),
        ("panic_under_lock", 1.60),
        ("unbounded_collection", 0.90),
        ("unbounded_io_wait", 2.30),
        ("drop_hazard", 2.60),
        ("ignored_io_result", 2.40),
        ("quadratic_loop_op", 2.25),
        ("unsafe_boundary", 2.35),
        ("mutation_across_await", 2.45),
        ("lock_order_inversion", 4.20),
        ("unbounded_channel", 1.20),
        ("unsynced_disk_mutation", 2.25),
        ("oversized_layout", 0.80),
    ];
    for (feature, weight) in calibrated {
        weights.insert(feature.to_owned(), weight);
    }

    AttentionProfile {
        name: "objective".to_owned(),
        kind: ProfileKind::Objective,
        bias: -2.20,
        weights,
        attention_cost_penalty: 0.55,
        trained_examples: 0,
    }
}

/// Returns the calibrated default `taste-strict-actor` profile favoring message-passing isolation.
#[must_use]
pub fn default_taste_strict_actor() -> AttentionProfile {
    let mut weights = BTreeMap::new();
    let calibrated = [
        ("sync_fields", 0.35),
        ("blocking_locks", 2.20),
        ("lock_across_blocking", 3.00),
        ("nested_locks", 2.70),
        ("loop_under_lock", 2.10),
        ("non_trivial_drops_under_lock", 1.70),
        ("disjoint_clusters", 2.30),
        ("leaky_pub_sync", 2.60),
        ("thread_spawns", 2.10),
        ("bespoke_scheduler", 2.90),
        ("fan_in", 0.20),
        ("fan_out", 0.35),
        ("in_cycle", 2.00),
        ("async_sync_bridge", 2.40),
        ("ptr_identity_comparison", 1.80),
        ("panic_under_lock", 1.50),
        ("unbounded_collection", 2.45),
        ("unbounded_io_wait", 2.10),
        ("drop_hazard", 2.50),
        ("ignored_io_result", 2.30),
        ("quadratic_loop_op", 2.40),
        ("unsafe_boundary", 2.60),
        ("mutation_across_await", 2.30),
        ("lock_order_inversion", 4.00),
        ("unbounded_channel", 2.50),
        ("unsynced_disk_mutation", 2.10),
        ("oversized_layout", 2.45),
    ];
    for (feature, weight) in calibrated {
        weights.insert(feature.to_owned(), weight);
    }

    AttentionProfile {
        name: "taste-strict-actor".to_owned(),
        kind: ProfileKind::Taste,
        bias: -1.50,
        weights,
        attention_cost_penalty: 0.25,
        trained_examples: 0,
    }
}

/// Deterministic float comparator treating `NaN` via `f64::total_cmp`.
#[must_use]
pub fn compare_f64(left: f64, right: f64) -> Ordering {
    left.total_cmp(&right)
}

fn required_field<'a>(object: &'a BTreeMap<String, JsonValue>, field: &str) -> Result<&'a JsonValue, ScorerError> {
    object.get(field).ok_or_else(|| ScorerError::InvalidProfile(format!("missing required field '{field}'")))
}

fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}


/// Transforms raw integer MIR feature counts into model input values.
///
/// Fan-in and fan-out are log-scaled (`ln(1 + x)`) so high-reuse vocabulary/error types do not
/// linearly saturate the logistic score.
#[must_use]
pub fn effective_feature_value(name: &str, value: u32) -> f64 {
    let raw = f64::from(value);
    if matches!(name, "fan_in" | "fan_out") {
        raw.ln_1p()
    } else {
        raw
    }
}
