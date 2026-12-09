//! Separate agent telemetry stream (`telemetry.jsonl`), per-feature health diagnostics
//! (`sabi-attention health`), and Attention-Over-Time graphs (`sabi-attention timeline`).
//!
//! Telemetry is strictly decoupled from `verdicts.jsonl` and **never** mutates model weights.
//! Its sole purpose is diagnosing sick/exploding features for human review and surfacing
//! intra-PR or repo-wide attention spikes before merge.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;

use crate::delta::TrajectoryVerdict;
use crate::json::{JsonValue, parse_json, write_json_string};

const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Single closed-loop agent outcome record appended to `telemetry.jsonl`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TelemetryEvent {
    pub run_id: String,
    pub feature: String,
    pub verdict: TrajectoryVerdict,
    pub resolved_cleanly: bool,
    pub turns_to_clear: u32,
    pub human_reverted: bool,
}

impl TelemetryEvent {
    /// Serializes this event as one compact JSONL line.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::from("{\"run_id\":");
        write_json_string(&mut out, &self.run_id);
        out.push_str(",\"feature\":");
        write_json_string(&mut out, &self.feature);
        out.push_str(",\"verdict\":");
        write_json_string(&mut out, self.verdict.as_str());
        let _ = write!(
            out,
            ",\"resolved_cleanly\":{},\"turns_to_clear\":{},\"human_reverted\":{}}}",
            self.resolved_cleanly, self.turns_to_clear, self.human_reverted
        );
        out
    }

    /// Parses one JSONL line into a [`TelemetryEvent`].
    pub fn from_json_line(line: &str) -> Result<Self, String> {
        let root = parse_json(line)?;
        let req_str = |key: &str| -> Result<String, String> {
            root.get(key)
                .and_then(JsonValue::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("missing string `{key}` in telemetry event"))
        };
        let verdict_str = req_str("verdict")?;
        let verdict = parse_trajectory_verdict(&verdict_str)
            .ok_or_else(|| format!("unknown trajectory verdict `{verdict_str}`"))?;
        let resolved_cleanly = root
            .get("resolved_cleanly")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let turns_to_clear = root
            .get("turns_to_clear")
            .and_then(JsonValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        let human_reverted = root
            .get("human_reverted")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        Ok(Self {
            run_id: req_str("run_id")?,
            feature: req_str("feature")?,
            verdict,
            resolved_cleanly,
            turns_to_clear,
            human_reverted,
        })
    }
}

fn parse_trajectory_verdict(raw: &str) -> Option<TrajectoryVerdict> {
    match raw {
        "CLEAN" => Some(TrajectoryVerdict::Clean),
        "CONVERGING" => Some(TrajectoryVerdict::Converging),
        "STEADY" => Some(TrajectoryVerdict::Steady),
        "OSCILLATING" => Some(TrajectoryVerdict::Oscillating),
        "BALLOON_SQUEEZE" => Some(TrajectoryVerdict::BalloonSqueeze),
        "OBJECTIVE_ESCALATION" => Some(TrajectoryVerdict::ObjectiveEscalation),
        "BUDGET_REGRESSION" => Some(TrajectoryVerdict::BudgetRegression),
        _ => None,
    }
}

/// Appends one [`TelemetryEvent`] to `telemetry.jsonl`.
pub fn append_telemetry_jsonl(path: &Path, event: &TelemetryEvent) -> Result<(), String> {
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
    writeln!(file, "{}", event.to_json_line())
        .map_err(|err| format!("failed to write telemetry to {}: {err}", path.display()))
}

/// Loads all [`TelemetryEvent`] records from `telemetry.jsonl`.
pub fn load_telemetry_jsonl(path: &Path) -> Result<Vec<TelemetryEvent>, String> {
    let text = fs::read_to_string(path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(
            TelemetryEvent::from_json_line(trimmed)
                .map_err(|err| format!("line {}: {err}", idx + 1))?,
        );
    }
    Ok(out)
}

/// Aggregated health summary for a single feature axis across historical agent runs.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureHealthStats {
    pub feature: String,
    pub fired_count: usize,
    pub clean_resolve_rate: f64,
    pub thrash_rate: f64,
    pub human_revert_rate: f64,
    pub avg_turns_to_clear: f64,
    /// `true` when this feature warrants human inspection (extractor bug, noisy taste, or hard seam).
    pub sick_alarm: bool,
    pub diagnosis_hint: String,
}

/// Aggregates agent telemetry into per-feature health diagnostics without mutating any weights.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn diagnose_feature_health(events: &[TelemetryEvent]) -> Vec<FeatureHealthStats> {
    let mut grouped: BTreeMap<&str, Vec<&TelemetryEvent>> = BTreeMap::new();
    for ev in events {
        grouped.entry(ev.feature.as_str()).or_default().push(ev);
    }

    let mut report = Vec::with_capacity(grouped.len());
    for (feature, rows) in grouped {
        let fired = rows.len();
        let clean = rows.iter().filter(|r| r.resolved_cleanly).count();
        let thrashed = rows
            .iter()
            .filter(|r| {
                matches!(
                    r.verdict,
                    TrajectoryVerdict::Oscillating | TrajectoryVerdict::BalloonSqueeze
                )
            })
            .count();
        let reverted = rows.iter().filter(|r| r.human_reverted).count();
        let turns_sum: u64 = rows.iter().map(|r| u64::from(r.turns_to_clear)).sum();

        let denom = fired.max(1) as f64;
        let clean_resolve_rate = clean as f64 / denom;
        let thrash_rate = thrashed as f64 / denom;
        let human_revert_rate = reverted as f64 / denom;
        let avg_turns_to_clear = turns_sum as f64 / denom;

        let sick_alarm = fired >= 3 && (thrash_rate >= 0.45 || human_revert_rate >= 0.40);
        let diagnosis_hint = if !sick_alarm {
            "healthy".to_owned()
        } else if human_revert_rate >= 0.40 {
            "high human-revert rate: inspect for extractor false positive or over-strict taste"
                .to_owned()
        } else {
            "high thrash/balloon rate: inspect extractor precision, taste context, or escalate earlier"
                .to_owned()
        };

        report.push(FeatureHealthStats {
            feature: feature.to_owned(),
            fired_count: fired,
            clean_resolve_rate,
            thrash_rate,
            human_revert_rate,
            avg_turns_to_clear,
            sick_alarm,
            diagnosis_hint,
        });
    }

    report.sort_by(|a, b| {
        b.sick_alarm
            .cmp(&a.sick_alarm)
            .then_with(|| b.thrash_rate.total_cmp(&a.thrash_rate))
            .then_with(|| a.feature.cmp(&b.feature))
    });
    report
}

/// Single checkpoint or commit sample on an Attention-Over-Time graph.
#[derive(Clone, Debug, PartialEq)]
pub struct TimelinePoint {
    /// Human-readable checkpoint label (for example `base`, `v1`, `v2`, or `#986`).
    pub label: String,
    pub objective_energy: f64,
    pub taste_energy: f64,
    pub open_cards: usize,
    pub verdict: TrajectoryVerdict,
    /// Optional per-subsystem/per-crate total energy breakdown for repo-wide trend tracking.
    pub subsystem_energies: BTreeMap<String, f64>,
}

impl TimelinePoint {
    /// Combined additive energy (`objective_energy + taste_energy`).
    #[must_use]
    pub fn total_energy(&self) -> f64 {
        self.objective_energy + self.taste_energy
    }
}

/// Renders a crisp Unicode sparkline (`▁▂▃▄▅▆▇█`) for a non-negative energy series.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn sparkline(values: &[f64]) -> String {
    if values.is_empty() {
        return String::new();
    }
    let max_val = values.iter().copied().fold(0.0_f64, f64::max);
    if max_val <= 1e-6 {
        return "▁".repeat(values.len());
    }
    values
        .iter()
        .map(|&v| {
            let norm = (v.max(0.0) / max_val).clamp(0.0, 1.0);
            let idx = (norm * 7.0).round() as usize;
            SPARK_BLOCKS[idx.min(7)]
        })
        .collect()
}

/// Renders a compact terminal-ready Attention-Over-Time graph (sparkline + step table + spike callout).
#[must_use]
pub fn render_timeline_ascii(title: &str, points: &[TimelinePoint]) -> String {
    let mut out = String::new();
    if points.is_empty() {
        let _ = writeln!(out, "{title}: (no timeline points)");
        return out;
    }

    let totals: Vec<f64> = points.iter().map(TimelinePoint::total_energy).collect();
    let spark = sparkline(&totals);
    let arrow_chain: String = points
        .iter()
        .map(|pt| format!("{}={:.1}", pt.label, pt.total_energy()))
        .collect::<Vec<_>>()
        .join(" -> ");
    let last_verdict = points.last().map_or("CLEAN", |pt| pt.verdict.as_str());

    let _ = writeln!(out, "{title}  [{spark}]  ({last_verdict})");
    let _ = writeln!(out, "  trajectory: {arrow_chain}");

    // Flag any sharp single-step spike (>= +50% and >= +4.0 absolute energy jump).
    for window in points.windows(2) {
        let prev = window[0].total_energy();
        let curr = window[1].total_energy();
        let jump = curr - prev;
        if jump >= 4.0 && (prev <= 0.1 || curr / prev >= 1.5) {
            let _ = writeln!(
                out,
                "  ! SPIKE at `{}`: +{jump:.1} energy ({prev:.1} -> {curr:.1}, obj={:.1}, taste={:.1})",
                window[1].label, window[1].objective_energy, window[1].taste_energy
            );
        }
    }

    // If subsystem breakdown is present on the final point, render per-subsystem sparklines.
    let mut subsystems: Vec<String> = Vec::new();
    for pt in points {
        for key in pt.subsystem_energies.keys() {
            if !subsystems.contains(key) {
                subsystems.push(key.clone());
            }
        }
    }
    subsystems.sort();
    for sub in subsystems {
        let series: Vec<f64> = points
            .iter()
            .map(|pt| pt.subsystem_energies.get(&sub).copied().unwrap_or(0.0))
            .collect();
        let first = series.first().copied().unwrap_or(0.0);
        let last = series.last().copied().unwrap_or(0.0);
        let delta = last - first;
        let _ = writeln!(
            out,
            "  subsystem {:<22} [{}]  {first:.1} -> {last:.1} ({delta:+.1})",
            sub,
            sparkline(&series)
        );
    }

    out
}

/// Serializes a timeline series to deterministic JSON for plotting or web dashboards.
#[must_use]
pub fn timeline_to_json(title: &str, points: &[TimelinePoint]) -> String {
    let mut out = String::from("{\n  \"title\": ");
    write_json_string(&mut out, title);
    out.push_str(",\n  \"points\": [");
    for (idx, pt) in points.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"label\": ");
        write_json_string(&mut out, &pt.label);
        let _ = write!(
            out,
            ", \"objective_energy\": {:.4}, \"taste_energy\": {:.4}, \"total_energy\": {:.4}, \"open_cards\": {}, \"verdict\": ",
            pt.objective_energy,
            pt.taste_energy,
            pt.total_energy(),
            pt.open_cards
        );
        write_json_string(&mut out, pt.verdict.as_str());
        out.push_str(", \"subsystems\": {");
        for (s_idx, (sub, val)) in pt.subsystem_energies.iter().enumerate() {
            if s_idx > 0 {
                out.push_str(", ");
            }
            write_json_string(&mut out, sub);
            let _ = write!(out, ": {val:.4}");
        }
        out.push_str("}}");
    }
    if !points.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}
