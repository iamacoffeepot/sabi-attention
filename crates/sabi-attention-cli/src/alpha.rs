//! Alpha v1.0 CLI subcommands (`gate`, `verdict`, `retrain`, `health`, `timeline`) powered
//! directly by the unified zero-dep `sabi-attention` core crate.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use sabi_attention::card::{CardItem, render_attention_card};
use sabi_attention::config::{AttentionConfig, SteeringCadence};
use sabi_attention::cost_bridge::CostEvidence;
use sabi_attention::delta::{SymbolSnapshot, TrajectoryVerdict, compute_delta};
use sabi_attention::dual_head::{
    DualHeadModel, TasteHead, VerdictAction, default_objective_head, default_taste_embedded,
    default_taste_head,
};
use sabi_attention::json::{JsonValue, parse_json};
use sabi_attention::model::AttentionReport;
use sabi_attention::schema::FeatureBag;
use sabi_attention::telemetry::{
    TimelinePoint, diagnose_feature_health, load_telemetry_jsonl, render_timeline_ascii,
    timeline_to_json,
};
use sabi_attention::verdicts::{
    BatchFitConfig, OnlineNudgeConfig, SourceAnchor, VerdictEntry, VerdictKind, VerdictSource,
    append_verdict_jsonl, apply_online_nudge, default_golden_suite, gated_retrain_taste,
    load_verdicts_jsonl,
};

use crate::runner::load_reports_from_path;

/// Dispatches an Alpha v1.0 subcommand if `args[0]` matches (`gate`, `verdict`, `retrain`,
/// `health`, `timeline`). Returns `None` so legacy subcommands fall through untouched.
pub(crate) fn try_dispatch_alpha(args: &[String]) -> Option<Result<ExitCode, String>> {
    let sub = args.first()?.as_str();
    let rest = &args[1..];
    match sub {
        "gate" => Some(cmd_gate(rest)),
        "verdict" => Some(cmd_verdict(rest)),
        "retrain" => Some(cmd_retrain(rest)),
        "health" => Some(cmd_health(rest)),
        "timeline" => Some(cmd_timeline(rest)),
        _ => None,
    }
}

fn load_taste_or_default(path: Option<&Path>, profile_name: &str) -> Result<TasteHead, String> {
    if let Some(p) = path
        && p.exists()
    {
        let text = fs::read_to_string(p)
            .map_err(|err| format!("failed to read taste profile {}: {err}", p.display()))?;
        return TasteHead::from_json(&text);
    }
    if profile_name.contains("embedded") {
        Ok(default_taste_embedded())
    } else {
        Ok(default_taste_head())
    }
}

fn is_test_frame(frame: &sabi_attention::model::AttentionFrame) -> bool {
    if frame.frame_id.contains("::tests::") {
        return true;
    }
    if let Some(region) = frame.regions.first() {
        let f = region.span.file.as_str();
        if f.ends_with("/tests.rs")
            || f == "tests.rs"
            || f.contains("/tests/")
            || f.starts_with("tests/")
            || f.ends_with("_tests.rs")
            || f.ends_with("_test.rs")
            || region.symbol.contains("::tests::")
        {
            return true;
        }
    }
    false
}

fn reports_to_snapshots(
    reports: &[AttentionReport],
    cost_evidence: Option<&CostEvidence>,
    include_tests: bool,
) -> Vec<SymbolSnapshot> {
    let mut snapshots = Vec::new();
    for report in reports {
        for frame in &report.frames {
            if !include_tests && is_test_frame(frame) {
                continue;
            }
            let symbol = frame
                .regions
                .first()
                .map_or_else(|| frame.frame_id.clone(), |r| r.symbol.clone());
            let features =
                FeatureBag::from_frame_and_cost(frame, cost_evidence, &report.crate_name, &symbol);
            snapshots.push(SymbolSnapshot {
                frame_id: frame.frame_id.clone(),
                crate_name: report.crate_name.clone(),
                symbol,
                features,
            });
        }
    }
    snapshots
}

fn load_timeline_points(path: &Path) -> Result<Vec<TimelinePoint>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(path)
        .map_err(|err| format!("failed to read timeline {}: {err}", path.display()))?;
    let root = parse_json(&text)?;
    let arr = root
        .get("points")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "timeline JSON missing `points` array".to_owned())?;
    let mut out = Vec::with_capacity(arr.len());
    for raw in arr {
        let label = raw
            .get("label")
            .and_then(JsonValue::as_str)
            .unwrap_or("step")
            .to_owned();
        let objective_energy = raw
            .get("objective_energy")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        let taste_energy = raw
            .get("taste_energy")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        let open_cards = raw
            .get("open_cards")
            .and_then(JsonValue::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let verdict = match raw.get("verdict").and_then(JsonValue::as_str).unwrap_or("STEADY") {
            "CLEAN" => TrajectoryVerdict::Clean,
            "CONVERGING" => TrajectoryVerdict::Converging,
            "OSCILLATING" => TrajectoryVerdict::Oscillating,
            "BALLOON_SQUEEZE" => TrajectoryVerdict::BalloonSqueeze,
            "OBJECTIVE_ESCALATION" => TrajectoryVerdict::ObjectiveEscalation,
            "BUDGET_REGRESSION" => TrajectoryVerdict::BudgetRegression,
            _ => TrajectoryVerdict::Steady,
        };
        let mut subsystem_energies = BTreeMap::new();
        if let Some(sub_obj) = raw.get("subsystems").and_then(JsonValue::as_object) {
            for (k, v) in sub_obj {
                if let Some(num) = v.as_f64() {
                    subsystem_energies.insert(k.clone(), num);
                }
            }
        }
        out.push(TimelinePoint {
            label,
            objective_energy,
            taste_energy,
            open_cards,
            verdict,
            subsystem_energies,
        });
    }
    Ok(out)
}

fn cmd_gate(args: &[String]) -> Result<ExitCode, String> {
    let mut after_path: Option<PathBuf> = None;
    let mut before_path: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut taste_path: Option<PathBuf> = None;
    let mut timeline_path: Option<PathBuf> = None;
    let mut cost_paths: Vec<PathBuf> = Vec::new();
    let mut cadence_override: Option<SteeringCadence> = None;
    let mut label = "head".to_owned();
    let mut fail_on_block = false;
    let mut include_tests = false;

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--before" => {
                idx += 1;
                before_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing value for --before".to_owned())?,
                ));
            }
            "--config" => {
                idx += 1;
                config_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing value for --config".to_owned())?,
                ));
            }
            "--taste" => {
                idx += 1;
                taste_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing value for --taste".to_owned())?,
                ));
            }
            "--timeline" => {
                idx += 1;
                timeline_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing value for --timeline".to_owned())?,
                ));
            }
            "--cost-ledger" => {
                idx += 1;
                cost_paths.push(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing value for --cost-ledger".to_owned())?,
                ));
            }
            "--cadence" => {
                idx += 1;
                let raw = args.get(idx).ok_or_else(|| "missing value for --cadence".to_owned())?;
                cadence_override = Some(
                    SteeringCadence::parse(raw)
                        .ok_or_else(|| format!("unknown cadence `{raw}`"))?,
                );
            }
            "--label" => {
                idx += 1;
                label = args
                    .get(idx)
                    .ok_or_else(|| "missing value for --label".to_owned())?
                    .clone();
            }
            "--fail-on-block" => fail_on_block = true,
            "--include-tests" => include_tests = true,
            flag if flag.starts_with('-') => {
                return Err(format!("unknown `gate` flag `{flag}`"));
            }
            positional => {
                if after_path.is_some() {
                    return Err(format!("unexpected extra positional argument `{positional}`"));
                }
                after_path = Some(PathBuf::from(positional));
            }
        }
        idx += 1;
    }

    let after_p = after_path.ok_or_else(|| {
        "usage: sabi-attention gate <after.json-or-dir> [--before <path>] [--cost-ledger <path>] [--config <.sabi-attention.toml>] [--taste <path>] [--timeline <path>] [--label <name>] [--cadence per-edit|per-compile|pre-pr] [--fail-on-block]".to_owned()
    })?;

    let mut cfg = match config_path {
        Some(p) => {
            let text = fs::read_to_string(&p)
                .map_err(|err| format!("failed to read config {}: {err}", p.display()))?;
            AttentionConfig::from_toml(&text)?
        }
        None => AttentionConfig::default(),
    };
    if let Some(cad) = cadence_override {
        cfg.cadence = cad;
    }

    let taste = load_taste_or_default(taste_path.as_deref(), &cfg.taste_profile)?;
    let model = DualHeadModel { objective: default_objective_head(), taste };

    let cost_evidence = if cost_paths.is_empty() {
        None
    } else {
        Some(CostEvidence::load_paths(&cost_paths)?)
    };

    let after_reports = load_reports_from_path(&after_p)?;
    if after_reports.is_empty() {
        return Err(format!(
            "no attention reports found at `{}`; refusing to treat empty output as clean",
            after_p.display()
        ));
    }
    let before_reports = match before_path {
        Some(p) => {
            let loaded = load_reports_from_path(&p)?;
            let after_crates: BTreeSet<&str> = after_reports
                .iter()
                .map(|r| r.crate_name.as_str())
                .collect();
            let missing_crates: Vec<&str> = loaded
                .iter()
                .map(|r| r.crate_name.as_str())
                .filter(|crate_name| !after_crates.contains(crate_name))
                .collect();
            if !missing_crates.is_empty() {
                return Err(format!(
                    "incomplete after-report set (possible compile failure): crates present in --before are missing from after: {}",
                    missing_crates.join(", ")
                ));
            }
            loaded
        }
        None => Vec::new(),
    };

    let before_snaps = reports_to_snapshots(&before_reports, cost_evidence.as_ref(), include_tests);
    let after_snaps = reports_to_snapshots(&after_reports, cost_evidence.as_ref(), include_tests);

    let mut budget_failed_frames = BTreeSet::new();
    let mut violations_by_frame = BTreeMap::new();
    if let Some(cost) = &cost_evidence {
        for snap in &after_snaps {
            let breaches = cfg.evaluate_seam_budgets(&snap.crate_name, &snap.symbol, cost);
            if !breaches.is_empty() {
                budget_failed_frames.insert(snap.frame_id.clone());
                violations_by_frame.insert(snap.frame_id.clone(), breaches);
            }
        }
    }

    let mut timeline_points = match &timeline_path {
        Some(p) => load_timeline_points(p)?,
        None => Vec::new(),
    };
    let history_totals: Vec<f64> = timeline_points.iter().map(TimelinePoint::total_energy).collect();

    let delta = compute_delta(
        &model,
        &before_snaps,
        &after_snaps,
        &history_totals,
        &budget_failed_frames,
    );

    let mut items = Vec::new();
    let mut subsystem_energies: BTreeMap<String, f64> = BTreeMap::new();
    for report in &after_reports {
        for frame in &report.frames {
            if !include_tests && is_test_frame(frame) {
                continue;
            }
            let symbol = frame
                .regions
                .first()
                .map_or_else(|| frame.frame_id.clone(), |r| r.symbol.clone());
            let span = frame
                .regions
                .first()
                .map(|r| format!("{}:{}-{}", r.span.file, r.span.start_line, r.span.end_line));
            let bag = FeatureBag::from_frame_and_cost(
                frame,
                cost_evidence.as_ref(),
                &report.crate_name,
                &symbol,
            );
            let breaches = violations_by_frame.remove(&frame.frame_id).unwrap_or_default();
            let verdict = model.evaluate(&bag, !breaches.is_empty());
            let taste_energy = model.taste.evaluate(&bag).energy;
            *subsystem_energies.entry(report.crate_name.clone()).or_insert(0.0) +=
                verdict.objective_energy + taste_energy;
            let question = frame
                .obligation
                .questions
                .first()
                .cloned()
                .unwrap_or_else(|| frame.summary.clone());
            items.push(CardItem {
                frame_id: frame.frame_id.clone(),
                symbol,
                span,
                verdict,
                budget_violations: breaches,
                question,
            });
        }
    }

    let open_cards = items
        .iter()
        .filter(|it| !matches!(it.verdict.action, VerdictAction::Silent))
        .count();
    timeline_points.push(TimelinePoint {
        label,
        objective_energy: delta.after_objective_energy,
        taste_energy: delta.after_taste_energy,
        open_cards,
        verdict: delta.verdict,
        subsystem_energies,
    });

    if let Some(tp) = &timeline_path {
        if let Some(parent) = tp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create timeline dir: {err}"))?;
        }
        fs::write(tp, timeline_to_json("sabi-attention timeline", &timeline_points))
            .map_err(|err| format!("failed to write timeline {}: {err}", tp.display()))?;
    }

    let rendered = render_attention_card(&delta, &timeline_points, &items, &cfg);
    print!("{rendered}");

    if fail_on_block
        && matches!(
            delta.verdict,
            TrajectoryVerdict::BudgetRegression
                | TrajectoryVerdict::ObjectiveEscalation
                | TrajectoryVerdict::BalloonSqueeze
        )
    {
        return Ok(ExitCode::from(3));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_verdict(args: &[String]) -> Result<ExitCode, String> {
    let mut journal_path: Option<PathBuf> = None;
    let mut taste_path: Option<PathBuf> = None;
    let mut repo = "local".to_owned();
    let mut commit = "HEAD".to_owned();
    let mut crate_name = "unknown".to_owned();
    let mut symbol: Option<String> = None;
    let mut kind_str: Option<String> = None;
    let mut features_raw: Option<String> = None;
    let mut note = String::new();

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--journal" => {
                idx += 1;
                journal_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing --journal".to_owned())?,
                ));
            }
            "--taste" => {
                idx += 1;
                taste_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing --taste".to_owned())?,
                ));
            }
            "--repo" => {
                idx += 1;
                repo = args.get(idx).ok_or_else(|| "missing --repo".to_owned())?.clone();
            }
            "--commit" => {
                idx += 1;
                commit = args.get(idx).ok_or_else(|| "missing --commit".to_owned())?.clone();
            }
            "--crate" => {
                idx += 1;
                crate_name = args.get(idx).ok_or_else(|| "missing --crate".to_owned())?.clone();
            }
            "--symbol" => {
                idx += 1;
                symbol = Some(args.get(idx).ok_or_else(|| "missing --symbol".to_owned())?.clone());
            }
            "--kind" => {
                idx += 1;
                kind_str = Some(args.get(idx).ok_or_else(|| "missing --kind".to_owned())?.clone());
            }
            "--features" => {
                idx += 1;
                features_raw =
                    Some(args.get(idx).ok_or_else(|| "missing --features".to_owned())?.clone());
            }
            "--note" => {
                idx += 1;
                note = args.get(idx).ok_or_else(|| "missing --note".to_owned())?.clone();
            }
            other => return Err(format!("unknown `verdict` flag `{other}`")),
        }
        idx += 1;
    }

    let jpath = journal_path.ok_or_else(|| "missing required --journal <verdicts.jsonl>".to_owned())?;
    let sym = symbol.ok_or_else(|| "missing required --symbol <name>".to_owned())?;
    let kstr = kind_str.ok_or_else(|| "missing required --kind real_catch|noise|taste_only|defer".to_owned())?;
    let kind = VerdictKind::parse(&kstr).ok_or_else(|| format!("unknown verdict kind `{kstr}`"))?;
    let fraw = features_raw.ok_or_else(|| "missing required --features <json>".to_owned())?;
    let features = FeatureBag::from_json(&fraw)?;
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let entry = VerdictEntry {
        anchor: SourceAnchor {
            repo,
            commit_sha: commit,
            crate_name,
            symbol: sym.clone(),
            span: None,
            extractor_version: "v2".to_owned(),
            cost_driver_digest: None,
        },
        kind,
        source: VerdictSource::Human,
        target: kind.default_target(),
        sample_weight: VerdictSource::Human.default_weight(),
        note,
        timestamp_unix_secs: now_secs,
        features,
    };

    append_verdict_jsonl(&jpath, &entry)?;
    println!("Recorded verdict `{}` for `{sym}` -> {}", kind.as_str(), jpath.display());

    if let Some(tp) = taste_path {
        let mut taste = load_taste_or_default(Some(&tp), "taste-strict-actor-v2")?;
        let before = taste.clone();
        apply_online_nudge(&mut taste, &entry, OnlineNudgeConfig::default());
        if let Some(parent) = tp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create taste dir: {err}"))?;
        }
        fs::write(&tp, taste.to_json_string())
            .map_err(|err| format!("failed to write taste {}: {err}", tp.display()))?;
        print!("{}", before.diff(&taste).format_report());
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_retrain(args: &[String]) -> Result<ExitCode, String> {
    let mut journal_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut prev_path: Option<PathBuf> = None;
    let mut force = false;

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--journal" => {
                idx += 1;
                journal_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing --journal".to_owned())?,
                ));
            }
            "--out" => {
                idx += 1;
                out_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing --out".to_owned())?,
                ));
            }
            "--previous" => {
                idx += 1;
                prev_path = Some(PathBuf::from(
                    args.get(idx).ok_or_else(|| "missing --previous".to_owned())?,
                ));
            }
            "--force" => force = true,
            other => return Err(format!("unknown `retrain` flag `{other}`")),
        }
        idx += 1;
    }

    let jpath = journal_path.ok_or_else(|| "missing required --journal <verdicts.jsonl>".to_owned())?;
    let opath = out_path.ok_or_else(|| "missing required --out <taste-v2.json>".to_owned())?;
    let verdicts = load_verdicts_jsonl(&jpath)?;
    let previous = load_taste_or_default(prev_path.as_deref(), "taste-strict-actor-v2")?;
    let objective = default_objective_head();
    let suite = default_golden_suite();

    let (candidate, summary, diff, gate) =
        gated_retrain_taste(&objective, &previous, &verdicts, BatchFitConfig::default(), &suite);

    println!(
        "Batch L1/L2 re-fit: verdicts={} solo={} pairs={} pruned={} log_loss={:.4}",
        summary.verdicts_used,
        summary.active_solo_weights,
        summary.active_interactions,
        summary.pruned_interactions,
        summary.mean_log_loss
    );
    print!("{}", diff.format_report());
    println!(
        "Golden gate: {} (bug_recall={:.0}%, clean_quiet={:.0}%)",
        if gate.passed { "PASS" } else { "REJECTED" },
        gate.bug_recall * 100.0,
        gate.clean_quiet_rate * 100.0
    );
    for fail in &gate.failures {
        println!("  ! {fail}");
    }

    if !gate.passed && !force {
        return Err("golden regression gate failed; refusing to overwrite profile (pass --force to override)".to_owned());
    }
    if let Some(parent) = opath.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create output dir: {err}"))?;
    }
    fs::write(&opath, candidate.to_json_string())
        .map_err(|err| format!("failed to write {}: {err}", opath.display()))?;
    println!("Saved updated taste profile -> {}", opath.display());
    Ok(ExitCode::SUCCESS)
}

fn cmd_health(args: &[String]) -> Result<ExitCode, String> {
    let path = args
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| "usage: sabi-attention health <telemetry.jsonl>".to_owned())?;
    let events = load_telemetry_jsonl(&path)?;
    let report = diagnose_feature_health(&events);
    println!("Feature Health Diagnostics ({} telemetry events):", events.len());
    for row in report {
        let tag = if row.sick_alarm { "SICK" } else { " OK " };
        println!(
            "  [{tag}] {:<30} fired={:<3} clean={:>3.0}% thrash={:>3.0}% revert={:>3.0}% avg_turns={:.1}  {}",
            row.feature,
            row.fired_count,
            row.clean_resolve_rate * 100.0,
            row.thrash_rate * 100.0,
            row.human_revert_rate * 100.0,
            row.avg_turns_to_clear,
            row.diagnosis_hint
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_timeline(args: &[String]) -> Result<ExitCode, String> {
    let mut path: Option<PathBuf> = None;
    let mut json_mode = false;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--json" => json_mode = true,
            flag if flag.starts_with('-') => {
                return Err(format!("unknown `timeline` flag `{flag}`"));
            }
            positional => path = Some(PathBuf::from(positional)),
        }
        idx += 1;
    }
    let tp = path.ok_or_else(|| "usage: sabi-attention timeline <timeline.json> [--json]".to_owned())?;
    let points = load_timeline_points(&tp)?;
    if json_mode {
        print!("{}", timeline_to_json("sabi-attention timeline", &points));
    } else {
        print!("{}", render_timeline_ascii("sabi-attention timeline", &points));
    }
    Ok(ExitCode::SUCCESS)
}
