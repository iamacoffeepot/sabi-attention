//! `sabi-attention`: dual-head compiler-grounded attention CLI, online RL taste learner,
//! justification ledger manager, and AgentHost lifecycle hook driver.

#![allow(clippy::print_stdout, clippy::print_stderr, reason = "CLI binary prints to stdout/stderr")]

mod alpha;
mod cli;
mod render;
mod runner;
mod scoring;
mod trajectory;

use std::env;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use sabi_attention::DEFAULT_LEDGER_FILENAME;
use sabi_attention::cost_bridge::{CostBridgeSummary, CostEvidence, apply_cost_evidence};
use sabi_attention::hook::evaluate_hook;
use sabi_attention::ledger::{DischargeEntry, FilterOutcome, Ledger};
use sabi_attention::model::AttentionReport;

use crate::cli::{
    CargoArgs, CheckArgs, Command, DeltaArgs, DischargeArgs, FeedbackArgs, HookArgs, OutputFormat, ReportArgs,
    ScoringOptions,
    StatusArgs, USAGE, parse_command,
};
use crate::render::{RenderContext, render_digest, render_feedback, render_json, render_prompt, render_status};
use crate::runner::{load_reports_from_path, resolve_repo_root, run_cargo_attention, run_sabi_attention};
use crate::trajectory::{
    TrajectoryLog, compute_delta, evaluate_snapshot, render_delta_digest, render_delta_json, render_delta_prompt,
};
use crate::scoring::{
    DualHeadConfig, ReviewScope, apply_feedback, load_baseline_profile, load_objective_profile, load_status_taste_profile,
    load_taste_profile, score_reports,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }

    if let Some(result) = alpha::try_dispatch_alpha(&args) {
        return match result {
            Ok(code) => code,
            Err(message) => {
                eprintln!("sabi-attention: {message}");
                ExitCode::FAILURE
            }
        };
    }

    let command = match parse_command(&args) {
        Ok(cmd) => cmd,
        Err(message) => {
            eprintln!("sabi-attention: {message}");
            return ExitCode::from(2);
        }
    };

    let result = match command {
        Command::Help => {
            println!("{USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        Command::Check(args) => cmd_check(&args),
        Command::Report(args) => cmd_report(&args),
        Command::Delta(args) => cmd_delta(&args),
        Command::Cargo(args) => cmd_cargo(&args),
        Command::Discharge(args) => cmd_discharge(&args),
        Command::Feedback(args) => cmd_feedback(&args),
        Command::Status(args) => cmd_status(&args),
        Command::Hook(args) => cmd_hook(&args),
    };

    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("sabi-attention: {message}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_check(args: &CheckArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.scoring.repo.as_deref())?;
    let (report, source_root) = run_sabi_attention(&repo_root, &args.target, args.root.as_deref())?;
    score_and_render(&[report], Some(source_root), &args.scoring, &repo_root)?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_report(args: &ReportArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.scoring.repo.as_deref())?;
    let reports = load_reports_from_path(&args.input_path)?;
    score_and_render(&reports, args.source_root.clone(), &args.scoring, &repo_root)?;
    Ok(ExitCode::SUCCESS)
}


fn cmd_delta(args: &DeltaArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.scoring.repo.as_deref())?;
    let mut before_reports = load_reports_from_path(&args.before_path)?;
    let mut after_reports = load_reports_from_path(&args.after_path)?;
    let objective = load_objective_profile(args.scoring.objective_profile.as_deref(), &repo_root)?;
    let taste = load_taste_profile(args.scoring.taste_profile.as_deref(), &repo_root)?;
    let ledger_path = args.scoring.ledger.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_LEDGER_FILENAME));
    let base_ledger = Ledger::load(&ledger_path)?;
    let mut before_ledger = base_ledger.clone();
    let mut after_ledger = base_ledger;
    if !args.before_cost_ledgers.is_empty() {
        let before_ev = CostEvidence::load_paths(&args.before_cost_ledgers)?;
        let _ = apply_cost_evidence(&mut before_reports, &mut before_ledger, &before_ev);
    }
    if !args.scoring.cost_ledgers.is_empty() {
        let after_ev = CostEvidence::load_paths(&args.scoring.cost_ledgers)?;
        let _ = apply_cost_evidence(&mut after_reports, &mut after_ledger, &after_ev);
    }
    let config = DualHeadConfig {
        min_objective: args.scoring.min_objective,
        min_taste: args.scoring.min_taste,
        top: args.scoring.top,
        scope: ReviewScope::Everything,
    };

    let before = evaluate_snapshot(&before_reports, &objective, &taste, &before_ledger, &config);
    let after = evaluate_snapshot(&after_reports, &objective, &taste, &after_ledger, &config);

    let mut loaded_log = match &args.trajectory {
        Some(path) => Some(TrajectoryLog::load_or_default(path)?),
        None => None,
    };
    let delta = compute_delta(before, after, loaded_log.as_mut(), args.label.as_deref());
    if let (Some(path), Some(log)) = (&args.trajectory, &loaded_log) {
        log.save(path)?;
    }

    let rendered = match args.scoring.format {
        OutputFormat::Digest => render_delta_digest(&delta),
        OutputFormat::Prompt => render_delta_prompt(&delta),
        OutputFormat::Json => format!("{}\n", render_delta_json(&delta)?),
    };
    print!("{rendered}");

    if args.fail_on_halt && delta.action.is_halt() {
        return Ok(ExitCode::from(3));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_cargo(args: &CargoArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.scoring.repo.as_deref())?;
    let (reports, inferred_root) = run_cargo_attention(
        &repo_root,
        &args.manifest_path,
        &args.packages,
        args.workspace,
        args.all_targets,
        args.wrapper.as_deref(),
    )?;
    let source_root = args.source_root.clone().or(Some(inferred_root));
    score_and_render(&reports, source_root, &args.scoring, &repo_root)?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_discharge(args: &DischargeArgs) -> Result<ExitCode, String> {
    let ledger_path = args.ledger.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_LEDGER_FILENAME));
    let mut ledger = Ledger::load(&ledger_path)?;
    ledger.record(DischargeEntry {
        frame_id: args.frame_id.clone(),
        fingerprint: args.fingerprint.clone(),
        reason: args.reason.clone(),
    });
    ledger.save(&ledger_path)?;
    println!("discharged {} in {}", args.frame_id, ledger_path.display());
    Ok(ExitCode::SUCCESS)
}

fn cmd_feedback(args: &FeedbackArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.repo.as_deref())?;
    let update = apply_feedback(
        &args.frame_id,
        &args.features,
        args.outcome,
        &args.outcome_label,
        args.profile.as_deref(),
        &repo_root,
    )?;
    print!("{}", render_feedback(&update));
    Ok(ExitCode::SUCCESS)
}

fn cmd_status(args: &StatusArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.repo.as_deref())?;
    let ledger_path = args.ledger.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_LEDGER_FILENAME));
    let ledger = Ledger::load(&ledger_path)?;
    let objective = load_objective_profile(args.objective_profile.as_deref(), &repo_root)?;
    let taste = load_status_taste_profile(args.taste_profile.as_deref(), &repo_root)?;
    let baseline = load_baseline_profile(args.baseline_profile.as_deref(), &repo_root)?;

    print!("{}", render_status(&objective, &taste, &baseline, &ledger, &ledger_path));
    Ok(ExitCode::SUCCESS)
}

fn cmd_hook(args: &HookArgs) -> Result<ExitCode, String> {
    let repo_root = resolve_repo_root(args.scoring.repo.as_deref())?;
    let mut stdin_json = String::new();
    io::stdin().read_to_string(&mut stdin_json).map_err(|error| format!("failed to read stdin: {error}"))?;

    let ledger_path = args.scoring.ledger.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_LEDGER_FILENAME));
    let ledger = Ledger::load(&ledger_path)?;

    let Ok((report, source_root)) = run_sabi_attention(&repo_root, &args.target, args.root.as_deref()) else {
        let empty = FilterOutcome {
            crate_name: String::new(),
            open: Vec::new(),
            discharged_valid: 0,
            reopened_count: 0,
            budget_omitted: 0,
        };
        let payload = evaluate_hook(args.mode, &stdin_json, &empty, None)?;
        print!("{payload}");
        return Ok(ExitCode::SUCCESS);
    };

    let objective = load_objective_profile(args.scoring.objective_profile.as_deref(), &repo_root)?;
    let taste = load_taste_profile(args.scoring.taste_profile.as_deref(), &repo_root)?;
    let scope = resolve_scope(&args.scoring, Some(&source_root))?;
    let config = DualHeadConfig {
        min_objective: args.scoring.min_objective,
        min_taste: args.scoring.min_taste,
        top: args.scoring.top,
        scope,
    };
    let scored = score_reports(&[report], &objective, &taste, &ledger, config);
    let outcome = scored.to_filter_outcome();
    let payload = evaluate_hook(args.mode, &stdin_json, &outcome, Some(&source_root))?;
    print!("{payload}");
    Ok(ExitCode::SUCCESS)
}

fn score_and_render(
    reports: &[AttentionReport],
    source_root: Option<PathBuf>,
    scoring: &ScoringOptions,
    repo_root: &Path,
) -> Result<(), String> {
    let objective = load_objective_profile(scoring.objective_profile.as_deref(), repo_root)?;
    let taste = load_taste_profile(scoring.taste_profile.as_deref(), repo_root)?;
    let ledger_path = scoring.ledger.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_LEDGER_FILENAME));
    let mut ledger = Ledger::load(&ledger_path)?;
    let mut owned_reports = reports.to_vec();
    let cost_summary = if !scoring.cost_ledgers.is_empty() {
        let evidence = CostEvidence::load_paths(&scoring.cost_ledgers)?;
        apply_cost_evidence(&mut owned_reports, &mut ledger, &evidence)
    } else {
        CostBridgeSummary::default()
    };

    let scope = resolve_scope(scoring, source_root.as_deref())?;
    let config = DualHeadConfig {
        min_objective: scoring.min_objective,
        min_taste: scoring.min_taste,
        top: scoring.top,
        scope,
    };
    let outcome = score_reports(&owned_reports, &objective, &taste, &ledger, config);

    let feedback_profile = scoring.taste_profile.clone().unwrap_or_else(|| PathBuf::from("profiles/yours.json"));
    let ctx = RenderContext {
        source_root,
        ledger_override: scoring.ledger.clone(),
        feedback_profile,
        cost_summary,
    };

    let rendered = match scoring.format {
        OutputFormat::Prompt => render_prompt(&outcome, &ctx),
        OutputFormat::Digest => render_digest(&outcome, &ctx),
        OutputFormat::Json => render_json(&outcome, &ctx)?,
    };
    print!("{rendered}");
    Ok(())
}


fn resolve_scope(scoring: &ScoringOptions, source_root: Option<&Path>) -> Result<ReviewScope, String> {
    if scoring.git_diff.is_none() && scoring.changed_files.is_empty() {
        return Ok(ReviewScope::Everything);
    }
    let mut files = scoring.changed_files.clone();
    if let Some(base_ref) = &scoring.git_diff {
        let mut cmd = std::process::Command::new("git");
        if let Some(dir) = source_root {
            cmd.current_dir(dir);
        }
        let output = cmd
            .args(["diff", "-U0", "--no-color", base_ref])
            .output()
            .map_err(|error| format!("failed to run `git diff -U0 {base_ref}`: {error}"))?;
        if !output.status.success() {
            return Err(format!(
                "`git diff -U0 {base_ref}` failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let mut current_file: Option<String> = None;
        for line in String::from_utf8_lossy(&output.stdout).lines() {
            if let Some(rest) = line.strip_prefix("+++ b/") {
                current_file = Some(rest.trim().replace('\\', "/"));
            } else if line.starts_with("+++ /dev/null") {
                current_file = None;
            } else if line.starts_with("@@ ")
                && let Some(path) = &current_file
                && let Some(plus_part) = line.split(" +").nth(1)
                && let Some(range_token) = plus_part.split(' ').next()
            {
                let (start_s, count_s) = range_token.split_once(',').unwrap_or((range_token, "1"));
                if let (Ok(start), Ok(count)) = (start_s.parse::<u32>(), count_s.parse::<u32>()) {
                    let eff_start = start.max(1);
                    let eff_end = if count == 0 { eff_start } else { eff_start.saturating_add(count - 1) };
                    files.push(format!("{path}:{eff_start}-{eff_end}"));
                }
            }
        }
    }
    Ok(ReviewScope::Changed(files))
}
