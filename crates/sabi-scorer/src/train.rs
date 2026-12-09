//! Batch L2-regularized logistic regression and online reward-weighted bandit updates.

use std::collections::BTreeMap;

use crate::error::ScorerError;
use crate::features::{CANONICAL_FEATURES, FeatureVector};
use crate::json;
use crate::profile::{AttentionProfile, ProfileKind, sigmoid};

/// Binary supervision label for a training example.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExampleLabel {
    /// The frame merited engineering attention or refactor.
    Positive,
    /// The frame was benign or a false alarm.
    Negative,
}

impl ExampleLabel {
    /// Returns the canonical wire string (`"positive"` or `"negative"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Positive => "positive",
            Self::Negative => "negative",
        }
    }

    /// Parses a label from `"positive"` or `"negative"`.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "positive" => Some(Self::Positive),
            "negative" => Some(Self::Negative),
            _ => None,
        }
    }

    /// Numeric target (`1.0` for positive, `0.0` for negative).
    #[must_use]
    pub const fn target(self) -> f64 {
        match self {
            Self::Positive => 1.0,
            Self::Negative => 0.0,
        }
    }
}

/// Realized review outcome used to compute reward-weighted online bandit updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewOutcome {
    /// The frame prompted a refactor that passed verification (`+1.0`).
    RefactoredAndVerified,
    /// The frame prompted an accepted refactor (`+0.4`).
    AcceptedRefactor,
    /// The frame was discharged as a false alarm (`-attention_cost_penalty`).
    DischargedFalseAlarm,
    /// The suggestion broke checks or was ignored (`-0.3`).
    BrokenOrIgnored,
}

impl ReviewOutcome {
    /// Maps this review outcome to its scalar reward given the profile's false-alarm penalty.
    #[must_use]
    pub fn reward(self, attention_cost_penalty: f64) -> f64 {
        match self {
            Self::RefactoredAndVerified => 1.0,
            Self::AcceptedRefactor => 0.4,
            Self::DischargedFalseAlarm => -attention_cost_penalty.abs(),
            Self::BrokenOrIgnored => -0.3,
        }
    }
}

/// One labeled and reward-weighted MIR training example.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingExample {
    /// Extracted MIR/HIR feature vector for this attention frame.
    pub features: FeatureVector,
    /// Scalar reward signal indicating importance or outcome strength.
    pub reward: f64,
    /// Binary supervision label (`positive` vs `negative`).
    pub label: ExampleLabel,
}

/// Hyperparameters for deterministic batch L2-regularized logistic regression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    /// Maximum number of full-batch gradient descent iterations.
    pub epochs: usize,
    /// Gradient descent step size.
    pub learning_rate: f64,
    /// L2 weight decay coefficient (`lambda`), applied to feature weights but not the bias.
    pub l2_regularization: f64,
    /// Cost multiplier for negative/false-alarm examples stored on the resulting profile.
    pub attention_cost_penalty: f64,
    /// Early-stopping threshold on the infinity norm of the gradient vector.
    pub convergence_tolerance: f64,
}

impl TrainConfig {
    /// Returns calibrated default training hyperparameters for the given head kind.
    #[must_use]
    pub fn for_kind(kind: ProfileKind) -> Self {
        let attention_cost_penalty = match kind {
            ProfileKind::Objective => 0.55,
            ProfileKind::Taste => 0.25,
        };
        Self {
            epochs: 500,
            learning_rate: 0.25,
            l2_regularization: 0.01,
            attention_cost_penalty,
            convergence_tolerance: 1e-7,
        }
    }

    fn validate(self) -> Result<(), ScorerError> {
        if self.epochs == 0 {
            return Err(ScorerError::InvalidTrainingData("epochs must be greater than zero".to_owned()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(ScorerError::InvalidTrainingData("learning_rate must be finite and positive".to_owned()));
        }
        if !self.l2_regularization.is_finite() || self.l2_regularization < 0.0 {
            return Err(ScorerError::InvalidTrainingData(
                "l2_regularization must be finite and non-negative".to_owned(),
            ));
        }
        if !self.attention_cost_penalty.is_finite() || self.attention_cost_penalty < 0.0 {
            return Err(ScorerError::InvalidTrainingData(
                "attention_cost_penalty must be finite and non-negative".to_owned(),
            ));
        }
        if !self.convergence_tolerance.is_finite() || self.convergence_tolerance < 0.0 {
            return Err(ScorerError::InvalidTrainingData(
                "convergence_tolerance must be finite and non-negative".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Hyperparameters for a single online reward-weighted bandit update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BanditConfig {
    /// Step size applied to the reward-weighted policy gradient.
    pub learning_rate: f64,
    /// Gentle L2 weight decay keeping weights bounded across long online feedback streams.
    pub l2_regularization: f64,
}

impl Default for BanditConfig {
    fn default() -> Self {
        Self { learning_rate: 0.35, l2_regularization: 0.005 }
    }
}

/// Diagnostic summary returned after batch training completes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainSummary {
    /// Number of gradient descent epochs executed before reaching limit or tolerance.
    pub epochs_run: usize,
    /// Regularized weighted log-loss at deterministic zero initialization.
    pub initial_loss: f64,
    /// Regularized weighted log-loss after training.
    pub final_loss: f64,
    /// Fraction of training examples classified correctly at the `0.5` probability boundary.
    pub training_accuracy: f64,
    /// Number of examples consumed during training.
    pub examples_used: usize,
}

/// Parses a JSONL dataset of `{ "features": {...}, "reward": 1.0, "label": "positive"|"negative" }` lines.
///
/// Blank lines are skipped. If `"label"` is omitted it is inferred from `"reward" > 0.0`; if
/// `"reward"` is omitted it defaults to `+1.0` for positive and `-1.0` for negative labels.
pub fn parse_jsonl(input: &str) -> Result<Vec<TrainingExample>, ScorerError> {
    let mut examples = Vec::new();
    for (zero_based_line, raw_line) in input.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_number = zero_based_line + 1;
        let value = json::parse(trimmed)
            .map_err(|err| ScorerError::InvalidTrainingData(format!("line {line_number}: {err}")))?;
        let object =
            value.as_object().map_err(|err| ScorerError::InvalidTrainingData(format!("line {line_number}: {err}")))?;

        let features_value = object.get("features").ok_or_else(|| {
            ScorerError::InvalidTrainingData(format!("line {line_number}: missing 'features' object"))
        })?;
        let features = FeatureVector::from_json_value(features_value)
            .map_err(|err| ScorerError::InvalidTrainingData(format!("line {line_number}: {err}")))?;

        let parsed_label = match object.get("label") {
            Some(label_value) => {
                let raw_label = label_value.as_str().map_err(|err| {
                    ScorerError::InvalidTrainingData(format!("line {line_number}: invalid 'label': {err}"))
                })?;
                let parsed = ExampleLabel::parse(raw_label).ok_or_else(|| {
                    ScorerError::InvalidTrainingData(format!(
                        "line {line_number}: unknown label '{raw_label}' (expected 'positive' or 'negative')"
                    ))
                })?;
                Some(parsed)
            }
            None => None,
        };

        let parsed_reward = match object.get("reward") {
            Some(reward_value) => {
                let reward = reward_value.as_f64().map_err(|err| {
                    ScorerError::InvalidTrainingData(format!("line {line_number}: invalid 'reward': {err}"))
                })?;
                Some(reward)
            }
            None => None,
        };

        let (label, reward) = match (parsed_label, parsed_reward) {
            (Some(label), Some(reward)) => (label, reward),
            (Some(label), None) => (
                label,
                match label {
                    ExampleLabel::Positive => 1.0,
                    ExampleLabel::Negative => -1.0,
                },
            ),
            (None, Some(reward)) => (
                if reward > 0.0 {
                    ExampleLabel::Positive
                } else {
                    ExampleLabel::Negative
                },
                reward,
            ),
            (None, None) => {
                return Err(ScorerError::InvalidTrainingData(format!(
                    "line {line_number}: example must specify 'label', 'reward', or both"
                )));
            }
        };

        examples.push(TrainingExample { features, reward, label });
    }
    Ok(examples)
}

/// Trains an [`AttentionProfile`] from labeled MIR examples using L2-regularized logistic regression.
///
/// Initialization is strictly deterministic (all weights and bias start at `0.0`). Negative examples
/// are weighted by `reward.abs() * config.attention_cost_penalty` so increasing the attention cost
/// penalty suppresses false-alarm features more aggressively.
pub fn train_profile(
    name: impl Into<String>,
    kind: ProfileKind,
    examples: &[TrainingExample],
    config: &TrainConfig,
) -> Result<(AttentionProfile, TrainSummary), ScorerError> {
    config.validate()?;
    if examples.is_empty() {
        return Err(ScorerError::InvalidTrainingData("cannot train a profile on an empty dataset".to_owned()));
    }

    let mut profile = AttentionProfile::new(name, kind, config.attention_cost_penalty);
    for example in examples {
        if !example.reward.is_finite() {
            return Err(ScorerError::InvalidTrainingData("training example reward must be finite".to_owned()));
        }
        for feature_name in example.features.extra.keys() {
            profile.weights.entry(feature_name.clone()).or_insert(0.0);
        }
    }

    let feature_names: Vec<String> = profile.weights.keys().cloned().collect();
    let sample_weights: Vec<f64> =
        examples.iter().map(|example| effective_sample_weight(example, config.attention_cost_penalty)).collect();
    let total_weight: f64 = sample_weights.iter().sum();
    if total_weight <= 0.0 {
        return Err(ScorerError::InvalidTrainingData(
            "total effective training sample weight must be positive".to_owned(),
        ));
    }

    let initial_loss =
        compute_regularized_loss(&profile, examples, &sample_weights, total_weight, config.l2_regularization);
    let mut epochs_run = 0;

    for epoch in 1..=config.epochs {
        let mut grad_bias = 0.0;
        let mut grad_weights: BTreeMap<&str, f64> = feature_names.iter().map(|name| (name.as_str(), 0.0)).collect();

        for (example, &sample_weight) in examples.iter().zip(&sample_weights) {
            if sample_weight == 0.0 {
                continue;
            }
            let probability = profile.probability(&example.features);
            let error = sample_weight * (probability - example.label.target());
            grad_bias += error;

            for (name, count) in example.features.entries() {
                if count == 0 {
                    continue;
                }
                if let Some(accumulator) = grad_weights.get_mut(name.as_str()) {
                    *accumulator = error.mul_add(f64::from(count), *accumulator);
                }
            }
        }

        grad_bias /= total_weight;
        let mut max_grad = grad_bias.abs();
        profile.bias = config.learning_rate.mul_add(-grad_bias, profile.bias);

        for name in &feature_names {
            let raw_grad = grad_weights.get(name.as_str()).copied().unwrap_or(0.0) / total_weight;
            if let Some(weight) = profile.weights.get_mut(name) {
                let regularized_grad = config.l2_regularization.mul_add(*weight, raw_grad);
                max_grad = max_grad.max(regularized_grad.abs());
                *weight = config.learning_rate.mul_add(-regularized_grad, *weight);
            }
        }

        epochs_run = epoch;
        if max_grad < config.convergence_tolerance {
            break;
        }
    }

    profile.trained_examples = u64::try_from(examples.len()).unwrap_or(u64::MAX);
    let final_loss =
        compute_regularized_loss(&profile, examples, &sample_weights, total_weight, config.l2_regularization);
    let training_accuracy = compute_accuracy(&profile, examples);

    let summary =
        TrainSummary { epochs_run, initial_loss, final_loss, training_accuracy, examples_used: examples.len() };
    Ok((profile, summary))
}

/// Applies one online reward-weighted RL/bandit update to `profile` from a [`ReviewOutcome`].
///
/// Reward mapping:
/// - [`ReviewOutcome::RefactoredAndVerified`] => `+1.0`
/// - [`ReviewOutcome::AcceptedRefactor`] => `+0.4`
/// - [`ReviewOutcome::DischargedFalseAlarm`] => `-profile.attention_cost_penalty`
/// - [`ReviewOutcome::BrokenOrIgnored`] => `-0.3`
pub fn update_from_outcome(profile: &mut AttentionProfile, features: &FeatureVector, outcome: ReviewOutcome) {
    let reward = outcome.reward(profile.attention_cost_penalty);
    update_from_reward(profile, features, reward, &BanditConfig::default());
}

/// Applies one online reward-weighted bandit update using an explicit scalar `reward` and config.
///
/// Positive rewards push the Bernoulli surface probability `p = sigmoid(logit)` toward `1.0` with
/// step `reward * (1.0 - p)`. Negative rewards push `p` toward `0.0` with step `reward * p`,
/// strongly penalizing confident false alarms while remaining bounded as `p -> 0.0`.
pub fn update_from_reward(
    profile: &mut AttentionProfile,
    features: &FeatureVector,
    reward: f64,
    config: &BanditConfig,
) {
    if !reward.is_finite() || !config.learning_rate.is_finite() || !config.l2_regularization.is_finite() {
        return;
    }

    for canonical in CANONICAL_FEATURES {
        profile.weights.entry(canonical.to_owned()).or_insert(0.0);
    }
    for extra_name in features.extra.keys() {
        profile.weights.entry(extra_name.clone()).or_insert(0.0);
    }

    let probability = profile.probability(features);
    let policy_signal = if reward > 0.0 {
        reward * (1.0 - probability)
    } else if reward < 0.0 {
        reward * probability
    } else {
        0.0
    };

    profile.bias = config.learning_rate.mul_add(policy_signal, profile.bias);

    for (name, weight) in &mut profile.weights {
        let count = f64::from(features.get(name));
        let step = policy_signal.mul_add(count, -(config.l2_regularization * *weight));
        *weight = config.learning_rate.mul_add(step, *weight);
    }

    profile.trained_examples = profile.trained_examples.saturating_add(1);
}

fn effective_sample_weight(example: &TrainingExample, attention_cost_penalty: f64) -> f64 {
    let magnitude = example.reward.abs();
    match example.label {
        ExampleLabel::Positive => magnitude,
        ExampleLabel::Negative => magnitude * attention_cost_penalty,
    }
}

fn compute_regularized_loss(
    profile: &AttentionProfile,
    examples: &[TrainingExample],
    sample_weights: &[f64],
    total_weight: f64,
    l2_regularization: f64,
) -> f64 {
    let mut data_loss = 0.0;
    for (example, &sample_weight) in examples.iter().zip(sample_weights) {
        if sample_weight == 0.0 {
            continue;
        }
        let logit = profile.logit(&example.features);
        let example_loss = match example.label {
            ExampleLabel::Positive => softplus(-logit),
            ExampleLabel::Negative => softplus(logit),
        };
        data_loss = sample_weight.mul_add(example_loss, data_loss);
    }
    let l2_penalty: f64 = profile.weights.values().map(|weight| weight * weight).sum();
    (0.5 * l2_regularization).mul_add(l2_penalty, data_loss / total_weight)
}

/// Numerically stable `ln(1 + exp(x))` without overflow for large positive `x`.
fn softplus(value: f64) -> f64 {
    if value > 0.0 {
        value + (-value).exp().ln_1p()
    } else {
        value.exp().ln_1p()
    }
}

#[allow(clippy::cast_precision_loss)]
fn compute_accuracy(profile: &AttentionProfile, examples: &[TrainingExample]) -> f64 {
    let correct = examples
        .iter()
        .filter(|example| {
            let predicted_positive = sigmoid(profile.logit(&example.features)) >= 0.5;
            predicted_positive == (example.label == ExampleLabel::Positive)
        })
        .count();
    correct as f64 / examples.len() as f64
}
