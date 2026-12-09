//! Prompt, human digest, JSON, feedback, and status renderers for `sabi-attention`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use sabi_attention::cost_bridge::CostBridgeSummary;
use sabi_attention::json::write_json_string;
use sabi_attention::ledger::Ledger;
use sabi_attention::model::{AttentionFrame, SourceSpan};
use sabi_scorer::diff::{FeatureDiff, diff_profiles};
use sabi_scorer::json::{JsonNumber, JsonValue, to_pretty_string};
use sabi_scorer::{AttentionProfile, sigmoid};

use crate::cli::{DEFAULT_MIN_OBJECTIVE, DEFAULT_MIN_TASTE, DEFAULT_TOP};
use crate::scoring::{FeedbackUpdate, ResolvedProfile, ScoredFrame, ScoredOutcome};

const MAX_EXPLAIN_SIGNALS: usize = 5;
const MAX_FEEDBACK_DELTAS: usize = 8;
const MAX_STATUS_DRIFTS: usize = 6;
const MAX_STATUS_DISCHARGES: usize = 10;

/// Context needed to format source excerpts and copy-pasteable follow-up commands.
#[derive(Clone, Debug)]
pub(crate) struct RenderContext {
    pub source_root: Option<PathBuf>,
    pub ledger_override: Option<PathBuf>,
    pub feedback_profile: PathBuf,
    pub cost_summary: CostBridgeSummary,
}

/// Renders an LLM-oriented dual-head attention prompt block (`--format prompt`).
#[must_use]
pub(crate) fn render_prompt(outcome: &ScoredOutcome, ctx: &RenderContext) -> String {
    let crates_label = format_crate_list(outcome);
    if outcome.open.is_empty() {
        return format!(
            "No open attention frames for `{crates_label}` (objective=`{}` >= {}, taste=`{}` >= {}; {} discharged valid, {} below threshold).\n",
            outcome.objective_profile.profile.name,
            outcome.config.min_objective,
            outcome.taste_profile.profile.name,
            outcome.config.min_taste,
            outcome.discharged_valid,
            outcome.below_threshold
        );
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "<sabi_attention crates=\"{crates_label}\" open=\"{}\" discharged_valid=\"{}\" omitted_by_budget=\"{}\" below_threshold=\"{}\" objective_profile=\"{}\" taste_profile=\"{}\">",
        outcome.open.len(),
        outcome.discharged_valid,
        outcome.budget_omitted,
        outcome.below_threshold,
        outcome.objective_profile.profile.name,
        outcome.taste_profile.profile.name
    );
    out.push_str(
        "The compiler surfaced the following dual-head review obligations from MIR/HIR analysis.\n\
         For each frame, inspect the compiler facts and impact cone:\n\
         1. If the facts expose a real hazard or cleaner ownership model, refactor so the frame closes.\n\
         2. If the design is justified, state the invariant and discharge the frame using its fingerprint.\n\
         3. Record outcome feedback so your taste profile compounds across reviews.\n\n",
    );

    let multi_crate = outcome.crates.len() > 1;
    for (index, item) in outcome.open.iter().enumerate() {
        render_prompt_frame(&mut out, index + 1, item, outcome, ctx, multi_crate);
    }

    out.push_str("</sabi_attention>\n");
    out
}

/// Renders a concise, scannable human digest (`--format digest`).
#[must_use]
pub(crate) fn render_digest(outcome: &ScoredOutcome, ctx: &RenderContext) -> String {
    let crates_label = format_crate_list(outcome);
    let mut out = String::new();

    let _ = writeln!(
        out,
        "sabi-attention digest | {crates_label} ({} ADTs, {} bodies, {} raw frames)",
        outcome.total_adts(),
        outcome.total_bodies(),
        outcome.total_frames()
    );
    let _ = writeln!(
        out,
        "Heads: objective={} (>={}) | taste={} (>={}) | budget=top {}",
        outcome.objective_profile.profile.name,
        outcome.config.min_objective,
        outcome.taste_profile.profile.name,
        outcome.config.min_taste,
        outcome.config.top
    );
    if ctx.cost_summary.is_active() {
        let _ = writeln!(
            out,
            "CostProof: {} ledger / {} survey | auto-discharged={} | feature-discharged={} | confirmed-superlinear={} | synthesized={} | conditional={} | telemetry={}",
            ctx.cost_summary.ledger_entries_loaded,
            ctx.cost_summary.survey_unproved_loaded,
            ctx.cost_summary.auto_discharged_frames.len(),
            ctx.cost_summary.feature_discharged_frames.len(),
            ctx.cost_summary.confirmed_superlinear_frames.len(),
            ctx.cost_summary.synthesized_cost_frames.len(),
            ctx.cost_summary.conditional_refused_frames.len(),
            ctx.cost_summary.telemetry_refused_frames.len(),
        );
    }
    if outcome.outside_diff > 0 {
        let _ = writeln!(
            out,
            "Queue: {} open | {} discharged | {} omitted by budget | {} below threshold | {} outside diff",
            outcome.open.len(),
            outcome.discharged_valid,
            outcome.budget_omitted,
            outcome.below_threshold,
            outcome.outside_diff
        );
    } else {
        let _ = writeln!(
            out,
            "Queue: {} open | {} discharged | {} omitted by budget | {} below threshold",
            outcome.open.len(),
            outcome.discharged_valid,
            outcome.budget_omitted,
            outcome.below_threshold
        );
    }

    if outcome.open.is_empty() {
        out.push_str("\nAll clear: no open frames exceeded the active objective/taste thresholds.\n");
        return out;
    }

    let multi_crate = outcome.crates.len() > 1;
    for (index, item) in outcome.open.iter().enumerate() {
        render_digest_frame(&mut out, index + 1, item, ctx, multi_crate);
    }

    if outcome.budget_omitted > 0 {
        let _ = writeln!(
            out,
            "\nNote: {} additional frame(s) omitted by --top {} budget; re-run with a larger --top to inspect.",
            outcome.budget_omitted, outcome.config.top
        );
    }

    out
}

fn render_digest_frame(out: &mut String, ordinal: usize, item: &ScoredFrame, ctx: &RenderContext, multi_crate: bool) {
    out.push('\n');
    let frame = &item.frame;
    if multi_crate {
        let _ = writeln!(
            out,
            "[#{ordinal}] {} [crate: {}]  objective={}/100, taste={}/100  [{}]",
            frame.frame_id,
            item.crate_name,
            item.objective_score,
            item.taste_score,
            item.head_tag()
        );
    } else {
        let _ = writeln!(
            out,
            "[#{ordinal}] {}  objective={}/100, taste={}/100  [{}]",
            frame.frame_id,
            item.objective_score,
            item.taste_score,
            item.head_tag()
        );
    }
    let _ = writeln!(out, "  Summary: {}", frame.summary);
    if let Some(previous) = &item.reopened_from_reason {
        let _ = writeln!(out, "  Reopened: previous discharge (`{previous}`) invalidated by code change");
    }
    if !frame.regions.is_empty() {
        let places: Vec<String> = frame
            .regions
            .iter()
            .map(|region| format!("`{}`: `{}` ({})", region.symbol, region.ty, region.span.display_short()))
            .collect();
        let _ = writeln!(out, "  Regions: {}", places.join("; "));
    }

    let _ = writeln!(out, "  Objective signals: {}", format_explain_inline(&item.objective_explain, &frame.features));
    let _ = writeln!(out, "  Taste signals:     {}", format_explain_inline(&item.taste_explain, &frame.features));

    if !frame.compiler_facts.is_empty() {
        out.push_str("  Facts:\n");
        for fact in &frame.compiler_facts {
            match &fact.span {
                Some(span) => {
                    let _ =
                        writeln!(out, "    - [{}] {} ({})", fact.category.as_str(), fact.detail, span.display_short());
                }
                None => {
                    let _ = writeln!(out, "    - [{}] {}", fact.category.as_str(), fact.detail);
                }
            }
        }
    }

    if !frame.obligation.questions.is_empty() {
        out.push_str("  Obligation:\n");
        for question in &frame.obligation.questions {
            let _ = writeln!(out, "    ? {question}");
        }
    }

    let _ = writeln!(out, "  Discharge: {}", discharge_command(frame, ctx.ledger_override.as_deref()));
    let _ = writeln!(out, "  Feedback:  {}", feedback_command(frame, &ctx.feedback_profile));
}

/// Renders a deterministic structured JSON representation of the dual-head outcome (`--format json`).
pub(crate) fn render_json(outcome: &ScoredOutcome, ctx: &RenderContext) -> Result<String, String> {
    let mut root = BTreeMap::new();

    let crate_entries: Vec<JsonValue> = outcome
        .crates
        .iter()
        .map(|summary| {
            let mut obj = BTreeMap::new();
            obj.insert("crate_name".to_owned(), JsonValue::String(summary.crate_name.clone()));
            obj.insert("analyzed_adts".to_owned(), JsonValue::Number(JsonNumber::Uint(summary.analyzed_adts)));
            obj.insert("analyzed_bodies".to_owned(), JsonValue::Number(JsonNumber::Uint(summary.analyzed_bodies)));
            obj.insert("total_frames".to_owned(), JsonValue::Number(JsonNumber::Uint(summary.total_frames as u64)));
            JsonValue::Object(obj)
        })
        .collect();
    root.insert("crates".to_owned(), JsonValue::Array(crate_entries));

    root.insert(
        "objective_profile".to_owned(),
        profile_meta_json(&outcome.objective_profile, outcome.config.min_objective),
    );
    root.insert("taste_profile".to_owned(), profile_meta_json(&outcome.taste_profile, outcome.config.min_taste));

    let mut budget = BTreeMap::new();
    budget.insert("top".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.config.top as u64)));
    budget.insert("open".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.open.len() as u64)));
    budget.insert("discharged_valid".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.discharged_valid as u64)));
    budget.insert("reopened".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.reopened_count as u64)));
    budget.insert("below_threshold".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.below_threshold as u64)));
    budget.insert("budget_omitted".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.budget_omitted as u64)));
    budget.insert("outside_diff".to_owned(), JsonValue::Number(JsonNumber::Uint(outcome.outside_diff as u64)));
    root.insert("budget".to_owned(), JsonValue::Object(budget));

    let frames: Vec<JsonValue> = outcome.open.iter().map(|item| scored_frame_to_json(item, ctx)).collect();
    root.insert("frames".to_owned(), JsonValue::Array(frames));

    to_pretty_string(&JsonValue::Object(root)).map_err(|error| format!("failed to serialize JSON output: {error}"))
}

/// Renders the before/after salience and weight-delta report for `sabi-attention feedback`.
#[must_use]
pub(crate) fn render_feedback(update: &FeedbackUpdate) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Recorded feedback for `{}`: outcome={} (reward {:+.2})",
        update.frame_id, update.outcome_label, update.reward
    );
    if let Some(seed) = &update.initialized_from {
        let _ = writeln!(
            out,
            "Profile: {} (`{}`) [initialized from {seed}]",
            update.profile_path.display(),
            update.profile_name
        );
    } else {
        let _ = writeln!(out, "Profile: {} (`{}`)", update.profile_path.display(), update.profile_name);
    }
    let _ = writeln!(out, "Trained examples: {} -> {}", update.before_trained_examples, update.after_trained_examples);
    let score_delta = i16::from(update.after_score) - i16::from(update.before_score);
    let _ = writeln!(
        out,
        "Salience: {}/100 -> {}/100 ({score_delta:+}) | probability {:.4} -> {:.4} | logit {:+.4} -> {:+.4}",
        update.before_score,
        update.after_score,
        update.before_probability,
        update.after_probability,
        update.before_logit,
        update.after_logit
    );
    let _ = writeln!(
        out,
        "Bias: {:+.4} -> {:+.4} (delta {:+.4})",
        update.before_bias,
        update.after_bias,
        update.after_bias - update.before_bias
    );

    if update.weight_deltas.is_empty() {
        out.push_str("Weight deltas: (none)\n");
    } else {
        out.push_str("Top weight deltas:\n");
        for item in update.weight_deltas.iter().take(MAX_FEEDBACK_DELTAS) {
            let _ = writeln!(
                out,
                "  - {:<28} {:+.4} -> {:+.4} ({:+.4}) [count={}]",
                item.feature, item.before, item.after, item.delta, item.count
            );
        }
    }

    out
}

/// Renders the concise human status digest answering what you see, what has compounded, and what you can change.
#[must_use]
pub(crate) fn render_status(
    objective: &ResolvedProfile,
    taste: &ResolvedProfile,
    baseline: &ResolvedProfile,
    ledger: &Ledger,
    ledger_path: &Path,
) -> String {
    let mut out = String::new();
    out.push_str("sabi-attention status\n");

    out.push_str("\n1. What you see (Active Attention Heads)\n");
    render_profile_summary(&mut out, "Objective", objective);
    render_profile_summary(&mut out, "Taste", taste);
    let _ = writeln!(
        out,
        "  Default budget: --top {DEFAULT_TOP} | --min-objective {DEFAULT_MIN_OBJECTIVE} | --min-taste {DEFAULT_MIN_TASTE}"
    );

    out.push_str("\n2. What has compounded (Profile Drift & Ledger)\n");
    let diff = diff_profiles(&baseline.profile, &taste.profile);
    let _ = writeln!(out, "  Taste vs baseline (`{}` vs `{}`):", taste.profile.name, baseline.profile.name);
    let _ = writeln!(out, "    Bias shift: {:+.4} -> {:+.4} (delta {:+.4})", diff.bias_a, diff.bias_b, diff.bias_delta);
    let drifted: Vec<&FeatureDiff> = diff.feature_diffs.iter().filter(|item| item.abs_delta >= 1e-4).collect();
    if drifted.is_empty() {
        out.push_str("    Weight drift: none yet (matches baseline profile).\n");
    } else {
        out.push_str("    Top weight drifts:\n");
        for item in drifted.iter().take(MAX_STATUS_DRIFTS) {
            let _ = writeln!(
                out,
                "      - {:<28} {:+.4} -> {:+.4} ({:+.4}) | {}",
                item.feature, item.weight_a, item.weight_b, item.delta, item.explanation
            );
        }
    }

    let ledger_exists = ledger_path.exists();
    let _ = writeln!(
        out,
        "  Justification ledger ({}): {} active discharge(s){}",
        ledger_path.display(),
        ledger.len(),
        if ledger_exists {
            ""
        } else {
            " (not yet created)"
        }
    );
    for entry in ledger.entries().take(MAX_STATUS_DISCHARGES) {
        let short_fp: String = entry.fingerprint.chars().take(12).collect();
        let _ = writeln!(out, "    - {} [{short_fp}]: {}", entry.frame_id, entry.reason);
    }
    if ledger.len() > MAX_STATUS_DISCHARGES {
        let remaining = ledger.len() - MAX_STATUS_DISCHARGES;
        let _ = writeln!(out, "    ... and {remaining} more discharge(s)");
    }

    out.push_str("\n3. What you can change\n");
    out.push_str("  - Tune focus/budget:  sabi-attention check <target.rs> --top 3 --min-objective 50 --min-taste 70 --format digest\n");
    out.push_str("  - Teach taste head:   sabi-attention feedback <frame-id> --features '<json>' --outcome verified-fix|accepted-refactor|false-alarm|rejected --profile profiles/yours.json\n");
    out.push_str(
        "  - Record invariant:   sabi-attention discharge <frame-id> --fingerprint <hex> --reason '<invariant>'\n",
    );

    out
}

/// Builds a copy-pasteable `sabi-attention discharge` command for `frame`.
#[must_use]
pub(crate) fn discharge_command(frame: &AttentionFrame, ledger_override: Option<&Path>) -> String {
    let mut cmd = format!(
        "sabi-attention discharge {} --fingerprint {} --reason '<why this is justified>'",
        shell_quote(&frame.frame_id),
        frame.fingerprint
    );
    if let Some(ledger) = ledger_override {
        let _ = write!(cmd, " --ledger {}", shell_quote(&ledger.to_string_lossy()));
    }
    cmd
}

/// Builds a copy-pasteable `sabi-attention feedback` command for `frame`.
#[must_use]
pub(crate) fn feedback_command(frame: &AttentionFrame, feedback_profile: &Path) -> String {
    let features_json = compact_features_json(&frame.features);
    format!(
        "sabi-attention feedback {} --features {} --outcome verified-fix|accepted-refactor|false-alarm|rejected --profile {}",
        shell_quote(&frame.frame_id),
        shell_quote(&features_json),
        shell_quote(&feedback_profile.to_string_lossy())
    )
}

/// Encodes non-zero feature entries as a compact single-line JSON object.
#[must_use]
pub(crate) fn compact_features_json(features: &BTreeMap<String, u32>) -> String {
    let mut out = String::from("{");
    let mut first = true;
    for (key, &value) in features {
        if value == 0 {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        write_json_string(&mut out, key);
        let _ = write!(out, ":{value}");
    }
    out.push('}');
    out
}

fn render_prompt_frame(
    out: &mut String,
    ordinal: usize,
    item: &ScoredFrame,
    outcome: &ScoredOutcome,
    ctx: &RenderContext,
    multi_crate: bool,
) {
    let frame = &item.frame;
    if multi_crate {
        let _ = writeln!(
            out,
            "### Frame {ordinal}: `{}` [crate `{}`] (objective={}/100, taste={}/100, head={}, axis={}, kind={}, fingerprint={})",
            frame.frame_id,
            item.crate_name,
            item.objective_score,
            item.taste_score,
            item.head_tag(),
            frame.axis,
            frame.kind.as_str(),
            frame.fingerprint
        );
    } else {
        let _ = writeln!(
            out,
            "### Frame {ordinal}: `{}` (objective={}/100, taste={}/100, head={}, axis={}, kind={}, fingerprint={})",
            frame.frame_id,
            item.objective_score,
            item.taste_score,
            item.head_tag(),
            frame.axis,
            frame.kind.as_str(),
            frame.fingerprint
        );
    }
    let _ = writeln!(out, "**Summary:** {}", frame.summary);
    if let Some(previous) = &item.reopened_from_reason {
        let _ = writeln!(
            out,
            "**Reopened:** Previous justification (`{previous}`) is stale because the semantic fingerprint changed."
        );
    }

    out.push_str("**Dual-Head MIR Signal Attribution:**\n");
    let _ = writeln!(
        out,
        "- Objective (`{}` = {}/100): {}",
        outcome.objective_profile.profile.name,
        item.objective_score,
        format_explain_inline(&item.objective_explain, &frame.features)
    );
    let _ = writeln!(
        out,
        "- Taste (`{}` = {}/100): {}",
        outcome.taste_profile.profile.name,
        item.taste_score,
        format_explain_inline(&item.taste_explain, &frame.features)
    );

    if !frame.regions.is_empty() {
        out.push_str("**Coupled Regions:**\n");
        for region in &frame.regions {
            let _ = writeln!(out, "- `{}`: `{}` ({})", region.symbol, region.ty, region.span.display_short());
        }
    }

    if !frame.compiler_facts.is_empty() {
        out.push_str("**Compiler-Verified MIR/HIR Facts:**\n");
        for fact in &frame.compiler_facts {
            match &fact.span {
                Some(span) => {
                    let _ = writeln!(out, "- [{}] {} ({})", fact.category.as_str(), fact.detail, span.display_short());
                }
                None => {
                    let _ = writeln!(out, "- [{}] {}", fact.category.as_str(), fact.detail);
                }
            }
        }
    }

    render_impact_cone(out, frame);

    let _ = writeln!(out, "**Obligation ({}):**", frame.obligation.mode.as_str());
    for question in &frame.obligation.questions {
        let _ = writeln!(out, "- {question}");
    }

    if let Some(root) = &ctx.source_root {
        let excerpts = collect_source_excerpts(root, frame);
        if !excerpts.is_empty() {
            out.push_str("**Relevant Source Excerpts:**\n");
            for excerpt in excerpts {
                out.push_str(&excerpt);
            }
        }
    }

    out.push_str("**Commands:**\n");
    let _ = writeln!(out, "- Discharge: `{}`", discharge_command(frame, ctx.ledger_override.as_deref()));
    let _ = writeln!(out, "- Feedback:  `{}`", feedback_command(frame, &ctx.feedback_profile));
    out.push('\n');
}

fn render_impact_cone(out: &mut String, frame: &AttentionFrame) {
    if frame.impact_cone.methods.is_empty() && frame.impact_cone.callers.is_empty() {
        return;
    }
    out.push_str("**Impact Cone:**\n");
    if !frame.impact_cone.methods.is_empty() {
        let names: Vec<String> = frame
            .impact_cone
            .methods
            .iter()
            .map(|method| {
                method.span.as_ref().map_or_else(
                    || format!("`{}`", method.name),
                    |span| format!("`{}` ({})", method.name, span.display_short()),
                )
            })
            .collect();
        let _ = writeln!(out, "- Methods: {}", names.join(", "));
    }
    if !frame.impact_cone.callers.is_empty() {
        let names: Vec<String> = frame
            .impact_cone
            .callers
            .iter()
            .map(|caller| {
                caller.span.as_ref().map_or_else(
                    || format!("`{}`", caller.name),
                    |span| format!("`{}` ({})", caller.name, span.display_short()),
                )
            })
            .collect();
        let _ = writeln!(out, "- Callers: {}", names.join(", "));
    }
}

fn render_profile_summary(out: &mut String, label: &str, resolved: &ResolvedProfile) {
    let profile = &resolved.profile;
    let baseline_score = (sigmoid(profile.bias) * 100.0).round();
    let _ = writeln!(
        out,
        "  {label:<9}: `{}` ({}) | trained_examples={} | bias={:+.2} (base {baseline_score:.0}/100) | attention_cost_penalty={:.2}",
        profile.name,
        resolved.source.display_label(),
        profile.trained_examples,
        profile.bias,
        profile.attention_cost_penalty
    );
    let top_weights = top_profile_weights(profile, 4);
    if !top_weights.is_empty() {
        let formatted: Vec<String> =
            top_weights.into_iter().map(|(feature, weight)| format!("{feature} ({weight:+.2})")).collect();
        let _ = writeln!(out, "             top weights: {}", formatted.join(", "));
    }
}

fn top_profile_weights(profile: &AttentionProfile, limit: usize) -> Vec<(&str, f64)> {
    let mut entries: Vec<(&str, f64)> = profile
        .weights
        .iter()
        .filter(|(_, weight)| weight.abs() > 0.0)
        .map(|(name, &weight)| (name.as_str(), weight))
        .collect();
    entries.sort_by(|left, right| right.1.abs().total_cmp(&left.1.abs()).then_with(|| left.0.cmp(right.0)));
    entries.truncate(limit);
    entries
}

fn format_explain_inline(explain: &[(String, f64)], features: &BTreeMap<String, u32>) -> String {
    if explain.is_empty() {
        return "(no active weighted features)".to_owned();
    }
    let parts: Vec<String> = explain
        .iter()
        .take(MAX_EXPLAIN_SIGNALS)
        .map(|(feature, contribution)| {
            let count = features.get(feature).copied().unwrap_or(0);
            format!("{feature}={count} ({contribution:+.2})")
        })
        .collect();
    parts.join(", ")
}

fn format_crate_list(outcome: &ScoredOutcome) -> String {
    if outcome.crates.is_empty() {
        return "none".to_owned();
    }
    outcome.crates.iter().map(|item| item.crate_name.as_str()).collect::<Vec<_>>().join(", ")
}

fn profile_meta_json(resolved: &ResolvedProfile, min_score: u8) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert("name".to_owned(), JsonValue::String(resolved.profile.name.clone()));
    map.insert("kind".to_owned(), JsonValue::String(resolved.profile.kind.as_str().to_owned()));
    map.insert("source".to_owned(), JsonValue::String(resolved.source.display_label()));
    map.insert("trained_examples".to_owned(), JsonValue::Number(JsonNumber::Uint(resolved.profile.trained_examples)));
    map.insert("min_score".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(min_score))));
    JsonValue::Object(map)
}

fn scored_frame_to_json(item: &ScoredFrame, ctx: &RenderContext) -> JsonValue {
    let frame = &item.frame;
    let mut obj = BTreeMap::new();
    obj.insert("crate_name".to_owned(), JsonValue::String(item.crate_name.clone()));
    obj.insert("frame_id".to_owned(), JsonValue::String(frame.frame_id.clone()));
    obj.insert("axis".to_owned(), JsonValue::String(frame.axis.clone()));
    obj.insert("kind".to_owned(), JsonValue::String(frame.kind.as_str().to_owned()));
    obj.insert("raw_salience".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(frame.salience))));
    obj.insert("objective_score".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.objective_score))));
    obj.insert("taste_score".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.taste_score))));
    obj.insert("effective_score".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(item.effective_score()))));
    obj.insert("objective_hit".to_owned(), JsonValue::Bool(item.objective_hit));
    obj.insert("taste_hit".to_owned(), JsonValue::Bool(item.taste_hit));
    obj.insert("head".to_owned(), JsonValue::String(item.head_tag().to_owned()));
    obj.insert("summary".to_owned(), JsonValue::String(frame.summary.clone()));
    obj.insert("fingerprint".to_owned(), JsonValue::String(frame.fingerprint.clone()));
    obj.insert(
        "reopened_from_reason".to_owned(),
        item.reopened_from_reason.as_ref().map_or(JsonValue::Null, |reason| JsonValue::String(reason.clone())),
    );
    obj.insert("objective_explain".to_owned(), explain_to_json(&item.objective_explain));
    obj.insert("taste_explain".to_owned(), explain_to_json(&item.taste_explain));

    let features_map = frame
        .features
        .iter()
        .map(|(key, &value)| (key.clone(), JsonValue::Number(JsonNumber::Uint(u64::from(value)))))
        .collect();
    obj.insert("features".to_owned(), JsonValue::Object(features_map));

    let regions: Vec<JsonValue> = frame
        .regions
        .iter()
        .map(|region| {
            let mut region_obj = BTreeMap::new();
            region_obj.insert("symbol".to_owned(), JsonValue::String(region.symbol.clone()));
            region_obj.insert("ty".to_owned(), JsonValue::String(region.ty.clone()));
            region_obj.insert("span".to_owned(), span_to_json(&region.span));
            JsonValue::Object(region_obj)
        })
        .collect();
    obj.insert("regions".to_owned(), JsonValue::Array(regions));

    let facts: Vec<JsonValue> = frame
        .compiler_facts
        .iter()
        .map(|fact| {
            let mut fact_obj = BTreeMap::new();
            fact_obj.insert("category".to_owned(), JsonValue::String(fact.category.as_str().to_owned()));
            fact_obj.insert("detail".to_owned(), JsonValue::String(fact.detail.clone()));
            if let Some(span) = &fact.span {
                fact_obj.insert("span".to_owned(), span_to_json(span));
            }
            JsonValue::Object(fact_obj)
        })
        .collect();
    obj.insert("compiler_facts".to_owned(), JsonValue::Array(facts));

    let questions: Vec<JsonValue> =
        frame.obligation.questions.iter().map(|question| JsonValue::String(question.clone())).collect();
    let mut obligation = BTreeMap::new();
    obligation.insert("mode".to_owned(), JsonValue::String(frame.obligation.mode.as_str().to_owned()));
    obligation.insert("questions".to_owned(), JsonValue::Array(questions));
    obj.insert("obligation".to_owned(), JsonValue::Object(obligation));

    obj.insert(
        "discharge_command".to_owned(),
        JsonValue::String(discharge_command(frame, ctx.ledger_override.as_deref())),
    );
    obj.insert("feedback_command".to_owned(), JsonValue::String(feedback_command(frame, &ctx.feedback_profile)));

    JsonValue::Object(obj)
}

fn explain_to_json(explain: &[(String, f64)]) -> JsonValue {
    let entries: Vec<JsonValue> = explain
        .iter()
        .map(|(feature, contribution)| {
            let mut obj = BTreeMap::new();
            obj.insert("feature".to_owned(), JsonValue::String(feature.clone()));
            obj.insert("contribution".to_owned(), JsonValue::Number(JsonNumber::Float(*contribution)));
            JsonValue::Object(obj)
        })
        .collect();
    JsonValue::Array(entries)
}

fn span_to_json(span: &SourceSpan) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert("file".to_owned(), JsonValue::String(span.file.clone()));
    obj.insert("start_line".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(span.start_line))));
    obj.insert("start_column".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(span.start_column))));
    obj.insert("end_line".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(span.end_line))));
    obj.insert("end_column".to_owned(), JsonValue::Number(JsonNumber::Uint(u64::from(span.end_column))));
    JsonValue::Object(obj)
}

fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'/' | b':'))
    {
        return value.to_owned();
    }
    let escaped = value.replace('\'', "'\\''");
    format!("'{escaped}'")
}

fn collect_source_excerpts(root: &Path, frame: &AttentionFrame) -> Vec<String> {
    let mut raw_windows: Vec<(String, u32, u32)> = Vec::new();
    for region in &frame.regions {
        raw_windows.push((
            region.span.file.clone(),
            region.span.start_line.saturating_sub(2).max(1),
            region.span.end_line.saturating_add(2),
        ));
    }
    for fact in &frame.compiler_facts {
        if let Some(span) = &fact.span {
            raw_windows.push((
                span.file.clone(),
                span.start_line.saturating_sub(2).max(1),
                span.end_line.saturating_add(2),
            ));
        }
    }
    raw_windows.sort();

    let mut merged: Vec<(String, u32, u32)> = Vec::new();
    for (file, start, end) in raw_windows {
        if let Some(last) = merged.last_mut()
            && last.0 == file
            && start <= last.2.saturating_add(1)
        {
            last.2 = last.2.max(end);
            continue;
        }
        merged.push((file, start, end));
    }

    let mut excerpts = Vec::new();
    for (file, start_line, end_line) in merged.into_iter().take(4) {
        let span = SourceSpan { file, start_line, start_column: 1, end_line, end_column: 1 };
        if let Some(block) = read_span_window(root, &span) {
            excerpts.push(block);
        }
    }
    excerpts
}

fn read_span_window(root: &Path, span: &SourceSpan) -> Option<String> {
    let trimmed = span.file.trim_start_matches('/');
    let candidate = root.join(trimmed);
    let content = fs::read_to_string(&candidate).ok()?;
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() || span.start_line == 0 {
        return None;
    }
    let first = span.start_line.max(1) as usize;
    let last = span.end_line.min(u32::try_from(lines.len()).unwrap_or(u32::MAX)) as usize;
    let mut block = format!("```rust // {}:{first}-{last}\n", span.file);
    for line_number in first..=last {
        if let Some(text) = lines.get(line_number - 1) {
            let _ = writeln!(block, "{line_number:>4} | {text}");
        }
    }
    block.push_str("```\n");
    Some(block)
}

#[cfg(test)]
mod tests {
    use sabi_attention::ledger::DischargeEntry;
    use sabi_scorer::train::update_from_outcome;
    use sabi_scorer::{FeatureVector, ReviewOutcome, default_objective, default_taste_strict_actor};

    use super::*;
    use crate::scoring::ProfileSource;

    #[test]
    fn status_renders_active_heads_drift_and_discharges() {
        let objective = ResolvedProfile { profile: default_objective(), source: ProfileSource::BuiltInDefault };
        let baseline = ResolvedProfile { profile: default_taste_strict_actor(), source: ProfileSource::BuiltInDefault };

        let mut tuned = default_taste_strict_actor();
        tuned.name = "yours".to_owned();
        let features = FeatureVector { leaky_pub_sync: 2, ..FeatureVector::default() };
        update_from_outcome(&mut tuned, &features, ReviewOutcome::DischargedFalseAlarm);
        let taste =
            ResolvedProfile { profile: tuned, source: ProfileSource::File(PathBuf::from("profiles/yours.json")) };

        let mut ledger = Ledger::default();
        ledger.record(DischargeEntry {
            frame_id: "sync:CompiledModule".to_owned(),
            fingerprint: "62e45829282e628d0781d2ef418b1608".to_owned(),
            reason: "AtomicU64 tick is intentionally relaxed telemetry".to_owned(),
        });

        let text = render_status(&objective, &taste, &baseline, &ledger, Path::new(".sabi-attention-ledger.json"));
        assert!(text.contains("1. What you see"));
        assert!(text.contains("2. What has compounded"));
        assert!(text.contains("3. What you can change"));
        assert!(text.contains("trained_examples=1"));
        assert!(text.contains("leaky_pub_sync"));
        assert!(text.contains("1 active discharge(s)"));
        assert!(text.contains("sync:CompiledModule"));
    }

    #[test]
    fn compact_features_json_skips_zeros_and_preserves_order() {
        let mut map = BTreeMap::new();
        map.insert("sync_fields".to_owned(), 2);
        map.insert("nested_locks".to_owned(), 0);
        map.insert("blocking_locks".to_owned(), 1);
        assert_eq!(compact_features_json(&map), r#"{"blocking_locks":1,"sync_fields":2}"#);
    }
}
