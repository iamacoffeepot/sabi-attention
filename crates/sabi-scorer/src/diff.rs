//! Profile comparator explaining *why* two engineering attention tastes diverge across MIR features.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::features::feature_description;
use crate::profile::{AttentionProfile, ProfileKind, sigmoid};

/// Weight divergence between two profiles on a single MIR/HIR feature.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureDiff {
    /// Feature identifier (for example, `"bespoke_scheduler"` or `"leaky_pub_sync"`).
    pub feature: String,
    /// Weight assigned by profile A (`0.0` if absent).
    pub weight_a: f64,
    /// Weight assigned by profile B (`0.0` if absent).
    pub weight_b: f64,
    /// Signed difference `weight_b - weight_a`.
    pub delta: f64,
    /// Absolute divergence `|weight_b - weight_a|`.
    pub abs_delta: f64,
    /// Human-readable explanation of why the two profiles disagree or align on this signal.
    pub explanation: String,
}

/// Structured comparison between two [`AttentionProfile`] models.
#[derive(Clone, Debug, PartialEq)]
pub struct ProfileDiff {
    /// Name of the baseline profile (A).
    pub profile_a: String,
    /// Head kind of profile A.
    pub kind_a: ProfileKind,
    /// Name of the comparison profile (B).
    pub profile_b: String,
    /// Head kind of profile B.
    pub kind_b: ProfileKind,
    /// Logistic bias of profile A.
    pub bias_a: f64,
    /// Logistic bias of profile B.
    pub bias_b: f64,
    /// Signed bias difference `bias_b - bias_a`.
    pub bias_delta: f64,
    /// False-alarm cost penalty of profile A.
    pub attention_cost_penalty_a: f64,
    /// False-alarm cost penalty of profile B.
    pub attention_cost_penalty_b: f64,
    /// Feature divergences ranked from largest `abs_delta` to smallest.
    pub feature_diffs: Vec<FeatureDiff>,
}

/// Compares two [`AttentionProfile`] models and ranks MIR features by largest weight disagreement.
#[must_use]
pub fn diff_profiles(profile_a: &AttentionProfile, profile_b: &AttentionProfile) -> ProfileDiff {
    let mut all_features = BTreeSet::new();
    for key in profile_a.weights.keys() {
        all_features.insert(key.as_str());
    }
    for key in profile_b.weights.keys() {
        all_features.insert(key.as_str());
    }

    let mut feature_diffs = Vec::with_capacity(all_features.len());
    for feature in all_features {
        let weight_a = profile_a.weights.get(feature).copied().unwrap_or(0.0);
        let weight_b = profile_b.weights.get(feature).copied().unwrap_or(0.0);
        let delta = weight_b - weight_a;
        let abs_delta = delta.abs();
        let explanation = build_explanation(&profile_a.name, &profile_b.name, feature, weight_a, weight_b, abs_delta);
        feature_diffs.push(FeatureDiff {
            feature: feature.to_owned(),
            weight_a,
            weight_b,
            delta,
            abs_delta,
            explanation,
        });
    }

    feature_diffs.sort_by(|left, right| {
        right.abs_delta.total_cmp(&left.abs_delta).then_with(|| left.feature.cmp(&right.feature))
    });

    ProfileDiff {
        profile_a: profile_a.name.clone(),
        kind_a: profile_a.kind,
        profile_b: profile_b.name.clone(),
        kind_b: profile_b.kind,
        bias_a: profile_a.bias,
        bias_b: profile_b.bias,
        bias_delta: profile_b.bias - profile_a.bias,
        attention_cost_penalty_a: profile_a.attention_cost_penalty,
        attention_cost_penalty_b: profile_b.attention_cost_penalty,
        feature_diffs,
    }
}

/// Renders a human-readable engineering report explaining how two attention profiles diverge.
#[must_use]
pub fn format_diff_report(diff: &ProfileDiff) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "Profile Diff: {} ({}) vs {} ({})",
        diff.profile_a,
        diff.kind_a.as_str(),
        diff.profile_b,
        diff.kind_b.as_str()
    );

    let baseline_a = (sigmoid(diff.bias_a) * 100.0).round();
    let baseline_b = (sigmoid(diff.bias_b) * 100.0).round();
    let _ = writeln!(
        output,
        "Baseline bias: {:+.2} ({baseline_a:.0}/100) vs {:+.2} ({baseline_b:.0}/100) [delta {:+.2}]",
        diff.bias_a, diff.bias_b, diff.bias_delta
    );

    let penalty_note = if (diff.attention_cost_penalty_a - diff.attention_cost_penalty_b).abs() < 0.01 {
        "similar false-alarm tolerance"
    } else if diff.attention_cost_penalty_a > diff.attention_cost_penalty_b {
        "profile A penalizes false alarms more heavily (higher precision bias)"
    } else {
        "profile B penalizes false alarms more heavily (higher precision bias)"
    };
    let _ = writeln!(
        output,
        "Attention cost penalty: {:.2} vs {:.2} ({penalty_note})",
        diff.attention_cost_penalty_a, diff.attention_cost_penalty_b
    );

    output.push_str("\nTop MIR feature divergences (ranked by |delta|):\n");
    for (index, item) in diff.feature_diffs.iter().enumerate() {
        let rank = index + 1;
        let _ = writeln!(
            output,
            "  {rank:>2}. {:<28} {:+6.2} -> {:+6.2} (delta {:+6.2}) | {}",
            item.feature, item.weight_a, item.weight_b, item.delta, item.explanation
        );
    }

    let shared_priorities: Vec<&FeatureDiff> = diff
        .feature_diffs
        .iter()
        .filter(|item| item.weight_a >= 1.5 && item.weight_b >= 1.5 && item.abs_delta <= 0.5)
        .collect();
    if !shared_priorities.is_empty() {
        output.push_str("\nShared high-priority signals (strong agreement):\n");
        for item in shared_priorities {
            let _ = writeln!(
                output,
                "  - {:<28} ({:+.2} vs {:+.2}): {}",
                item.feature,
                item.weight_a,
                item.weight_b,
                feature_description(&item.feature)
            );
        }
    }

    output
}

fn build_explanation(
    name_a: &str,
    name_b: &str,
    feature: &str,
    weight_a: f64,
    weight_b: f64,
    abs_delta: f64,
) -> String {
    let description = feature_description(feature);
    if abs_delta < 0.05 {
        return format!("near-identical stance on {description}");
    }

    let (higher_name, higher_weight, lower_name, lower_weight) = if weight_b > weight_a {
        (name_b, weight_b, name_a, weight_a)
    } else {
        (name_a, weight_a, name_b, weight_b)
    };

    if higher_weight > 0.0 && lower_weight < 0.0 {
        return format!(
            "opposite polarity on {description}: '{higher_name}' flags it ({higher_weight:+.2}) while '{lower_name}' discounts it ({lower_weight:+.2})"
        );
    }

    let intensity = if abs_delta >= 1.5 {
        "major divergence"
    } else if abs_delta >= 0.5 {
        "notable divergence"
    } else {
        "mild preference"
    };

    format!("'{higher_name}' prioritizes {description} more than '{lower_name}' ({intensity})")
}
