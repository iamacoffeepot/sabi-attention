//! Compact, token-budgeted Attention Card renderer for agent steering and human PR gates.

use std::fmt::Write as _;

use crate::config::{AttentionConfig, BudgetViolation};
use crate::delta::DeltaReport;
use crate::dual_head::{AttentionVerdict, TasteCalibrationState, VerdictAction};
use crate::telemetry::{TimelinePoint, render_timeline_ascii};

/// Single candidate card queued for budgeted rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct CardItem {
    pub frame_id: String,
    pub symbol: String,
    pub span: Option<String>,
    pub verdict: AttentionVerdict,
    pub budget_violations: Vec<BudgetViolation>,
    pub question: String,
}

fn action_priority(action: VerdictAction) -> u8 {
    match action {
        VerdictAction::Block => 0,
        VerdictAction::BudgetFail => 1,
        VerdictAction::Novel => 2,
        VerdictAction::Ask => 3,
        VerdictAction::Silent => 4,
    }
}

/// Selects up to `config.max_cards` highest-priority non-silent items, capping pure novelty slots
/// at `config.novelty_slots` so unseen axes never crowd out real safety or taste findings.
#[must_use]
pub fn select_budgeted_cards<'a>(
    items: &'a [CardItem],
    config: &AttentionConfig,
) -> (Vec<&'a CardItem>, usize) {
    let mut ranked: Vec<&CardItem> = items
        .iter()
        .filter(|item| !matches!(item.verdict.action, VerdictAction::Silent))
        .collect();

    ranked.sort_by(|a, b| {
        action_priority(a.verdict.action)
            .cmp(&action_priority(b.verdict.action))
            .then_with(|| b.verdict.objective_energy.total_cmp(&a.verdict.objective_energy))
            .then_with(|| b.verdict.taste_score.cmp(&a.verdict.taste_score))
            .then_with(|| a.symbol.cmp(&b.symbol))
    });

    let mut chosen = Vec::new();
    let mut novel_used = 0usize;
    let mut omitted = 0usize;

    for item in ranked {
        if chosen.len() >= config.max_cards {
            omitted += 1;
            continue;
        }
        if item.verdict.action == VerdictAction::Novel {
            if novel_used >= config.novelty_slots {
                omitted += 1;
                continue;
            }
            novel_used += 1;
        }
        chosen.push(item);
    }

    (chosen, omitted)
}

/// Renders a compact, token-budgeted Attention Card (~400-600 tokens) combining the closed-loop
/// trajectory verdict, Attention-Over-Time sparkline, Seam Budget status, and top-K attributed cards.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn render_attention_card(
    delta: &DeltaReport,
    timeline: &[TimelinePoint],
    items: &[CardItem],
    config: &AttentionConfig,
) -> String {
    let mut out = String::new();
    let (chosen, omitted) = select_budgeted_cards(items, config);

    let obj_diff = delta.after_objective_energy - delta.before_objective_energy;
    let taste_diff = delta.after_taste_energy - delta.before_taste_energy;

    let _ = writeln!(
        out,
        "SABI-ATTENTION GATE [{}] | cadence={} | obj={:.1} ({:+.1}) | taste={:.1} ({:+.1}) | budgets_failed={}",
        delta.verdict.as_str(),
        config.cadence.as_str(),
        delta.after_objective_energy,
        obj_diff,
        delta.after_taste_energy,
        taste_diff,
        delta.budget_regressions
    );

    if !timeline.is_empty() {
        out.push_str(&render_timeline_ascii("Timeline", timeline));
    }

    if chosen.is_empty() {
        out.push_str("Open cards: 0 (clean — ready to proceed)\n");
        return out;
    }

    let _ = writeln!(out, "Open cards: {} (omitted by budget: {omitted})", chosen.len());

    for (idx, item) in chosen.iter().enumerate() {
        let span_str = item.span.as_deref().unwrap_or("-");
        let conf_pct = (item.verdict.confidence * 100.0).round().clamp(0.0, 100.0) as u8;
        let cal_display = match item.verdict.taste_calibration {
            TasteCalibrationState::ColdStart => {
                format!("taste=uncalibrated(n={},advisory)", item.verdict.taste_verdicts)
            }
            TasteCalibrationState::Warming => {
                format!(
                    "taste={} conf={conf_pct}%(warming,n={})",
                    item.verdict.taste_score, item.verdict.taste_verdicts
                )
            }
            TasteCalibrationState::Calibrated => {
                format!(
                    "taste={} conf={conf_pct}%(n={})",
                    item.verdict.taste_score, item.verdict.taste_verdicts
                )
            }
        };
        let _ = writeln!(
            out,
            "{}. [{}] `{}` ({span_str}) | obj={} {cal_display}",
            idx + 1,
            item.verdict.action.as_str(),
            item.symbol,
            item.verdict.objective_score
        );

        if !item.verdict.evidence.is_empty() {
            let trail: Vec<String> = item
                .verdict
                .evidence
                .iter()
                .map(|ev| {
                    let tag = if ev.head == "objective" {
                        "OBJ"
                    } else if ev.head == "proof" {
                        "PROOF"
                    } else if ev.is_interaction {
                        "PAIR"
                    } else {
                        ev.scale.as_str()
                    };
                    format!("{tag}:{}({:+.2})", ev.feature, ev.contribution)
                })
                .collect();
            let _ = writeln!(out, "   why: {}", trail.join(", "));
        }

        for breach in &item.budget_violations {
            let _ = writeln!(out, "   budget[{}]: {}", breach.pattern, breach.reason);
        }

        if !item.question.is_empty() {
            let _ = writeln!(out, "   ask: {}", item.question);
        }
    }

    out
}
