//! Command-line argument parsing and typed option models for `sabi-attention`.

use std::path::PathBuf;

use sabi_attention::hook::HookMode;
use sabi_scorer::ReviewOutcome;

/// Default attention budget: surface at most three frames per review pass.
pub(crate) const DEFAULT_TOP: usize = 3;

/// Default objective-head salience threshold (`0..=100`).
pub(crate) const DEFAULT_MIN_OBJECTIVE: u8 = 50;

/// Default taste-head salience threshold (`0..=100`).
pub(crate) const DEFAULT_MIN_TASTE: u8 = 70;

/// Usage summary printed on `--help` or invalid invocations.
pub(crate) const USAGE: &str = "\
sabi-attention - dual-head compiler-grounded attention CLI

USAGE:
  sabi-attention check <target.rs> [--root <dir>] [SCORING OPTIONS]
  sabi-attention report <attention.json-or-dir> [--source-root <dir>] [SCORING OPTIONS]
  sabi-attention delta <before.json-or-dir> <after.json-or-dir> [--trajectory <file.json>]
                       [--label <step>] [--fail-on-halt] [SCORING OPTIONS]
  sabi-attention cargo --manifest-path <Cargo.toml> [-p <crate>...] [--workspace]
                       [--all-targets] [--wrapper <path>] [--source-root <dir>] [SCORING OPTIONS]
  sabi-attention discharge <frame-id> --fingerprint <hex> --reason <text> [--ledger <file>]
  sabi-attention feedback <frame-id> --features <json-or-path>
                          --outcome verified-fix|accepted-refactor|false-alarm|rejected
                          [--profile <path>] [--repo <sabi-root>]
  sabi-attention status [--ledger <path>] [--objective-profile <path>]
                        [--taste-profile <path>] [--baseline-profile <path>] [--repo <sabi-root>]
  sabi-attention hook --mode post-invocation|stop|claude-stop --target <target.rs> [--root <dir>]
                      [SCORING OPTIONS]
  sabi-attention gate <after.json-or-dir> [--before <path>] [--cost-ledger <path>]
                      [--config <.sabi-attention.toml>] [--taste <path>] [--timeline <path>]
                      [--label <name>] [--cadence per-edit|per-compile|pre-pr]
                      [--include-tests] [--fail-on-block]
  sabi-attention verdict --journal <verdicts.jsonl> --symbol <name> --features <json>
                         --kind real_catch|noise|taste_only|defer [--taste <path>]
                         [--repo <name>] [--commit <hash>] [--crate <name>] [--note <text>]
  sabi-attention retrain --journal <verdicts.jsonl> --out <taste-v2.json>
                         [--previous <path>] [--force]
  sabi-attention health <telemetry.jsonl>
  sabi-attention timeline <timeline.json> [--json]

SCORING OPTIONS:
  --objective-profile <path>   Objective profile JSON (default: <repo>/profiles/objective.json)
  --taste-profile <path>       Taste profile JSON (default: <repo>/profiles/taste-strict-actor.json)
  --top <N>                    Maximum frames surfaced per pass (default: 3)
  --min-objective <0..100>     Minimum objective-head score (default: 50)
  --min-taste <0..100>         Minimum taste-head score (default: 70)
  --format prompt|json|digest  Output format (default: prompt)
  --ledger <file>              Justification ledger path (default: .sabi-attention-ledger.json)
  --cost-ledger <path>         sabi-cost .cost.ledger / .cost.survey file or dir (repeatable)
  --changed-files <csv>        Only surface frames touching these paths or path:start-end hunks
  --git-diff <base-ref>        Only surface frames touching files changed since git <base-ref>
  --repo <sabi-root>           Path to sabi repository root";

/// Supported output formats for `check`, `report`, and `cargo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Prompt,
    Json,
    Digest,
}

impl OutputFormat {
    /// Parses a CLI `--format` value.
    #[must_use]
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "prompt" => Some(Self::Prompt),
            "json" => Some(Self::Json),
            "digest" => Some(Self::Digest),
            _ => None,
        }
    }
}

/// Shared dual-head scoring, budget, ledger, and rendering options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScoringOptions {
    pub objective_profile: Option<PathBuf>,
    pub taste_profile: Option<PathBuf>,
    pub top: usize,
    pub min_objective: u8,
    pub min_taste: u8,
    pub format: OutputFormat,
    pub ledger: Option<PathBuf>,
    pub cost_ledgers: Vec<PathBuf>,
    pub repo: Option<PathBuf>,
    pub changed_files: Vec<String>,
    pub git_diff: Option<String>,
}

impl Default for ScoringOptions {
    fn default() -> Self {
        Self {
            objective_profile: None,
            taste_profile: None,
            top: DEFAULT_TOP,
            min_objective: DEFAULT_MIN_OBJECTIVE,
            min_taste: DEFAULT_MIN_TASTE,
            format: OutputFormat::Prompt,
            ledger: None,
            cost_ledgers: Vec::new(),
            repo: None,
            changed_files: Vec::new(),
            git_diff: None,
        }
    }
}

/// Parsed top-level CLI command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Command {
    Help,
    Check(CheckArgs),
    Report(ReportArgs),
    Delta(DeltaArgs),
    Cargo(CargoArgs),
    Discharge(DischargeArgs),
    Feedback(FeedbackArgs),
    Status(StatusArgs),
    Hook(HookArgs),
}

/// Arguments for `sabi-attention check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CheckArgs {
    pub target: PathBuf,
    pub root: Option<PathBuf>,
    pub scoring: ScoringOptions,
}

/// Arguments for `sabi-attention report`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReportArgs {
    pub input_path: PathBuf,
    pub source_root: Option<PathBuf>,
    pub scoring: ScoringOptions,
}

/// Arguments for `sabi-attention delta`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeltaArgs {
    pub before_path: PathBuf,
    pub after_path: PathBuf,
    pub before_cost_ledgers: Vec<PathBuf>,
    pub trajectory: Option<PathBuf>,
    pub label: Option<String>,
    pub fail_on_halt: bool,
    pub scoring: ScoringOptions,
}

/// Arguments for `sabi-attention cargo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CargoArgs {
    pub manifest_path: PathBuf,
    pub packages: Vec<String>,
    pub workspace: bool,
    pub all_targets: bool,
    pub wrapper: Option<PathBuf>,
    pub source_root: Option<PathBuf>,
    pub scoring: ScoringOptions,
}

/// Arguments for `sabi-attention discharge`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DischargeArgs {
    pub frame_id: String,
    pub fingerprint: String,
    pub reason: String,
    pub ledger: Option<PathBuf>,
}

/// Arguments for `sabi-attention feedback`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FeedbackArgs {
    pub frame_id: String,
    pub features: String,
    pub outcome: ReviewOutcome,
    pub outcome_label: String,
    pub profile: Option<PathBuf>,
    pub repo: Option<PathBuf>,
}

/// Arguments for `sabi-attention status`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StatusArgs {
    pub ledger: Option<PathBuf>,
    pub objective_profile: Option<PathBuf>,
    pub taste_profile: Option<PathBuf>,
    pub baseline_profile: Option<PathBuf>,
    pub repo: Option<PathBuf>,
}

/// Arguments for `sabi-attention hook`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HookArgs {
    pub mode: HookMode,
    pub target: PathBuf,
    pub root: Option<PathBuf>,
    pub scoring: ScoringOptions,
}

/// Parses command-line arguments (excluding `argv[0]`) into a typed [`Command`].
pub(crate) fn parse_command(args: &[String]) -> Result<Command, String> {
    let Some(subcommand) = args.first().map(String::as_str) else {
        return Err(USAGE.to_owned());
    };

    if matches!(subcommand, "-h" | "--help" | "help") {
        return Ok(Command::Help);
    }

    let rest = &args[1..];
    if rest.iter().any(|arg| matches!(arg.as_str(), "-h" | "--help")) {
        return Ok(Command::Help);
    }

    match subcommand {
        "check" => parse_check(rest).map(Command::Check),
        "report" => parse_report(rest).map(Command::Report),
        "delta" => parse_delta(rest).map(Command::Delta),
        "cargo" => parse_cargo(rest).map(Command::Cargo),
        "discharge" => parse_discharge(rest).map(Command::Discharge),
        "feedback" => parse_feedback(rest).map(Command::Feedback),
        "status" => parse_status(rest).map(Command::Status),
        "hook" => parse_hook(rest).map(Command::Hook),
        other => Err(format!("unknown subcommand `{other}`\n\n{USAGE}")),
    }
}

/// Parses a feedback outcome CLI label into a [`ReviewOutcome`].
#[must_use]
pub(crate) fn parse_feedback_outcome(value: &str) -> Option<ReviewOutcome> {
    match value {
        "verified-fix" => Some(ReviewOutcome::RefactoredAndVerified),
        "accepted-refactor" => Some(ReviewOutcome::AcceptedRefactor),
        "false-alarm" => Some(ReviewOutcome::DischargedFalseAlarm),
        "rejected" => Some(ReviewOutcome::BrokenOrIgnored),
        _ => None,
    }
}

fn parse_check(args: &[String]) -> Result<CheckArgs, String> {
    let mut target: Option<PathBuf> = None;
    let mut root: Option<PathBuf> = None;
    let mut scoring = ScoringBuilder::default();
    let mut index = 0usize;

    while index < args.len() {
        let arg = args[index].as_str();
        if try_parse_scoring_flag(arg, args, &mut index, &mut scoring)? {
            continue;
        }
        match arg {
            "--root" => {
                root = Some(PathBuf::from(next_value(args, &mut index, "--root")?));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option `{flag}` for `check`"));
            }
            positional => {
                if target.is_some() {
                    return Err(format!("unexpected positional argument `{positional}` for `check`"));
                }
                target = Some(PathBuf::from(positional));
                index += 1;
            }
        }
    }

    let target = target.ok_or_else(|| "missing <target.rs> for `check`".to_owned())?;
    Ok(CheckArgs { target, root, scoring: scoring.finish() })
}

fn parse_report(args: &[String]) -> Result<ReportArgs, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut source_root: Option<PathBuf> = None;
    let mut scoring = ScoringBuilder::default();
    let mut index = 0usize;

    while index < args.len() {
        let arg = args[index].as_str();
        if try_parse_scoring_flag(arg, args, &mut index, &mut scoring)? {
            continue;
        }
        match arg {
            "--source-root" | "--root" => {
                source_root = Some(PathBuf::from(next_value(args, &mut index, arg)?));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option `{flag}` for `report`"));
            }
            positional => {
                if input_path.is_some() {
                    return Err(format!("unexpected positional argument `{positional}` for `report`"));
                }
                input_path = Some(PathBuf::from(positional));
                index += 1;
            }
        }
    }

    let input_path = input_path.ok_or_else(|| "missing <attention.json-or-dir> for `report`".to_owned())?;
    Ok(ReportArgs { input_path, source_root, scoring: scoring.finish() })
}


fn parse_delta(args: &[String]) -> Result<DeltaArgs, String> {
    let mut before_path: Option<PathBuf> = None;
    let mut after_path: Option<PathBuf> = None;
    let mut before_cost_ledgers: Vec<PathBuf> = Vec::new();
    let mut trajectory: Option<PathBuf> = None;
    let mut label: Option<String> = None;
    let mut fail_on_halt = false;
    let mut scoring = ScoringBuilder::default();
    let mut index = 0usize;

    while index < args.len() {
        let arg = args[index].as_str();
        if try_parse_scoring_flag(arg, args, &mut index, &mut scoring)? {
            continue;
        }
        match arg {
            "--before-cost-ledger" => {
                for item in next_value(args, &mut index, arg)?.split(',').filter(|s| !s.is_empty()) {
                    before_cost_ledgers.push(PathBuf::from(item));
                }
            }
            "--trajectory" => {
                trajectory = Some(PathBuf::from(next_value(args, &mut index, "--trajectory")?));
            }
            "--label" => {
                label = Some(next_value(args, &mut index, "--label")?.to_owned());
            }
            "--fail-on-halt" => {
                fail_on_halt = true;
                index += 1;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option `{flag}` for `delta`"));
            }
            positional => {
                if before_path.is_none() {
                    before_path = Some(PathBuf::from(positional));
                } else if after_path.is_none() {
                    after_path = Some(PathBuf::from(positional));
                } else {
                    return Err(format!("unexpected positional argument `{positional}` for `delta`"));
                }
                index += 1;
            }
        }
    }

    let before_path = before_path.ok_or_else(|| "missing <before.json-or-dir> for `delta`".to_owned())?;
    let after_path = after_path.ok_or_else(|| "missing <after.json-or-dir> for `delta`".to_owned())?;
    Ok(DeltaArgs { before_path, after_path, before_cost_ledgers, trajectory, label, fail_on_halt, scoring: scoring.finish() })
}

fn parse_cargo(args: &[String]) -> Result<CargoArgs, String> {
    let mut manifest_path: Option<PathBuf> = None;
    let mut packages: Vec<String> = Vec::new();
    let mut workspace = false;
    let mut all_targets = false;
    let mut wrapper: Option<PathBuf> = None;
    let mut source_root: Option<PathBuf> = None;
    let mut scoring = ScoringBuilder::default();
    let mut index = 0usize;

    while index < args.len() {
        let arg = args[index].as_str();
        if try_parse_scoring_flag(arg, args, &mut index, &mut scoring)? {
            continue;
        }
        match arg {
            "--manifest-path" => {
                manifest_path = Some(PathBuf::from(next_value(args, &mut index, "--manifest-path")?));
            }
            "-p" | "--package" => {
                packages.push(next_value(args, &mut index, arg)?.to_owned());
            }
            "--workspace" => {
                workspace = true;
                index += 1;
            }
            "--all-targets" => {
                all_targets = true;
                index += 1;
            }
            "--wrapper" => {
                wrapper = Some(PathBuf::from(next_value(args, &mut index, "--wrapper")?));
            }
            "--source-root" | "--root" => {
                source_root = Some(PathBuf::from(next_value(args, &mut index, arg)?));
            }
            other => {
                return Err(format!("unknown argument `{other}` for `cargo`"));
            }
        }
    }

    let manifest_path = manifest_path.unwrap_or_else(|| PathBuf::from("Cargo.toml"));
    Ok(CargoArgs { manifest_path, packages, workspace, all_targets, wrapper, source_root, scoring: scoring.finish() })
}

fn parse_discharge(args: &[String]) -> Result<DischargeArgs, String> {
    let mut frame_id: Option<String> = None;
    let mut fingerprint: Option<String> = None;
    let mut reason: Option<String> = None;
    let mut ledger: Option<PathBuf> = None;
    let mut index = 0usize;

    while index < args.len() {
        match args[index].as_str() {
            "--fingerprint" => {
                fingerprint = Some(next_value(args, &mut index, "--fingerprint")?.to_owned());
            }
            "--reason" => {
                reason = Some(next_value(args, &mut index, "--reason")?.to_owned());
            }
            "--ledger" => {
                ledger = Some(PathBuf::from(next_value(args, &mut index, "--ledger")?));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option `{flag}` for `discharge`"));
            }
            positional => {
                if frame_id.is_some() {
                    return Err(format!("unexpected positional argument `{positional}` for `discharge`"));
                }
                frame_id = Some(positional.to_owned());
                index += 1;
            }
        }
    }

    let frame_id = frame_id.ok_or_else(|| "missing <frame-id> for `discharge`".to_owned())?;
    let fingerprint = fingerprint.ok_or_else(|| "missing --fingerprint <hex> for `discharge`".to_owned())?;
    let reason = reason.ok_or_else(|| "missing --reason <text> for `discharge`".to_owned())?;
    Ok(DischargeArgs { frame_id, fingerprint, reason, ledger })
}

fn parse_feedback(args: &[String]) -> Result<FeedbackArgs, String> {
    let mut frame_id: Option<String> = None;
    let mut features: Option<String> = None;
    let mut outcome_raw: Option<String> = None;
    let mut profile: Option<PathBuf> = None;
    let mut repo: Option<PathBuf> = None;
    let mut index = 0usize;

    while index < args.len() {
        match args[index].as_str() {
            "--features" => {
                features = Some(next_value(args, &mut index, "--features")?.to_owned());
            }
            "--outcome" => {
                outcome_raw = Some(next_value(args, &mut index, "--outcome")?.to_owned());
            }
            "--profile" => {
                profile = Some(PathBuf::from(next_value(args, &mut index, "--profile")?));
            }
            "--repo" => {
                repo = Some(PathBuf::from(next_value(args, &mut index, "--repo")?));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option `{flag}` for `feedback`"));
            }
            positional => {
                if frame_id.is_some() {
                    return Err(format!("unexpected positional argument `{positional}` for `feedback`"));
                }
                frame_id = Some(positional.to_owned());
                index += 1;
            }
        }
    }

    let frame_id = frame_id.ok_or_else(|| "missing <frame-id> for `feedback`".to_owned())?;
    let features = features.ok_or_else(|| "missing --features <json-or-path> for `feedback`".to_owned())?;
    let outcome_label = outcome_raw.ok_or_else(|| {
        "missing --outcome verified-fix|accepted-refactor|false-alarm|rejected for `feedback`".to_owned()
    })?;
    let outcome = parse_feedback_outcome(&outcome_label).ok_or_else(|| {
        format!(
            "unknown --outcome `{outcome_label}` (expected `verified-fix`, `accepted-refactor`, `false-alarm`, or `rejected`)"
        )
    })?;
    Ok(FeedbackArgs { frame_id, features, outcome, outcome_label, profile, repo })
}

fn parse_status(args: &[String]) -> Result<StatusArgs, String> {
    let mut ledger: Option<PathBuf> = None;
    let mut objective_profile: Option<PathBuf> = None;
    let mut taste_profile: Option<PathBuf> = None;
    let mut baseline_profile: Option<PathBuf> = None;
    let mut repo: Option<PathBuf> = None;
    let mut index = 0usize;

    while index < args.len() {
        match args[index].as_str() {
            "--ledger" => {
                ledger = Some(PathBuf::from(next_value(args, &mut index, "--ledger")?));
            }
            "--objective-profile" => {
                objective_profile = Some(PathBuf::from(next_value(args, &mut index, "--objective-profile")?));
            }
            "--taste-profile" => {
                taste_profile = Some(PathBuf::from(next_value(args, &mut index, "--taste-profile")?));
            }
            "--baseline-profile" => {
                baseline_profile = Some(PathBuf::from(next_value(args, &mut index, "--baseline-profile")?));
            }
            "--repo" => {
                repo = Some(PathBuf::from(next_value(args, &mut index, "--repo")?));
            }
            other => {
                return Err(format!("unknown argument `{other}` for `status`"));
            }
        }
    }

    Ok(StatusArgs { ledger, objective_profile, taste_profile, baseline_profile, repo })
}

fn parse_hook(args: &[String]) -> Result<HookArgs, String> {
    let mut mode_raw: Option<String> = None;
    let mut target: Option<PathBuf> = None;
    let mut root: Option<PathBuf> = None;
    let mut scoring = ScoringBuilder::default();
    let mut index = 0usize;

    while index < args.len() {
        let arg = args[index].as_str();
        if try_parse_scoring_flag(arg, args, &mut index, &mut scoring)? {
            continue;
        }
        match arg {
            "--mode" => {
                mode_raw = Some(next_value(args, &mut index, "--mode")?.to_owned());
            }
            "--target" => {
                target = Some(PathBuf::from(next_value(args, &mut index, "--target")?));
            }
            "--root" => {
                root = Some(PathBuf::from(next_value(args, &mut index, "--root")?));
            }
            other => {
                return Err(format!("unknown argument `{other}` for `hook`"));
            }
        }
    }

    let mode_str = mode_raw.ok_or_else(|| "missing --mode post-invocation|stop|claude-stop for `hook`".to_owned())?;
    let mode = HookMode::parse(&mode_str).ok_or_else(|| format!("unknown --mode `{mode_str}`"))?;
    let target = target.ok_or_else(|| "missing --target <file.rs> for `hook`".to_owned())?;
    Ok(HookArgs { mode, target, root, scoring: scoring.finish() })
}

#[derive(Default)]
struct ScoringBuilder {
    objective_profile: Option<PathBuf>,
    taste_profile: Option<PathBuf>,
    top: Option<usize>,
    min_objective: Option<u8>,
    min_taste: Option<u8>,
    legacy_min_salience: Option<u8>,
    format: Option<OutputFormat>,
    ledger: Option<PathBuf>,
    cost_ledgers: Vec<PathBuf>,
    repo: Option<PathBuf>,
    changed_files: Vec<String>,
    git_diff: Option<String>,
}

impl ScoringBuilder {
    fn finish(self) -> ScoringOptions {
        let fallback_objective = self.legacy_min_salience.unwrap_or(DEFAULT_MIN_OBJECTIVE);
        let fallback_taste = self.legacy_min_salience.unwrap_or(DEFAULT_MIN_TASTE);
        ScoringOptions {
            objective_profile: self.objective_profile,
            taste_profile: self.taste_profile,
            top: self.top.unwrap_or(DEFAULT_TOP),
            min_objective: self.min_objective.unwrap_or(fallback_objective),
            min_taste: self.min_taste.unwrap_or(fallback_taste),
            format: self.format.unwrap_or(OutputFormat::Prompt),
            ledger: self.ledger,
            cost_ledgers: self.cost_ledgers,
            repo: self.repo,
            changed_files: self.changed_files,
            git_diff: self.git_diff,
        }
    }
}

fn try_parse_scoring_flag(
    flag: &str,
    args: &[String],
    index: &mut usize,
    builder: &mut ScoringBuilder,
) -> Result<bool, String> {
    match flag {
        "--objective-profile" => {
            builder.objective_profile = Some(PathBuf::from(next_value(args, index, flag)?));
            Ok(true)
        }
        "--taste-profile" => {
            builder.taste_profile = Some(PathBuf::from(next_value(args, index, flag)?));
            Ok(true)
        }
        "--top" => {
            let raw = next_value(args, index, flag)?;
            let parsed =
                raw.parse::<usize>().map_err(|_| format!("--top must be a non-negative integer, got `{raw}`"))?;
            builder.top = Some(parsed);
            Ok(true)
        }
        "--min-objective" => {
            builder.min_objective = Some(parse_score_threshold(next_value(args, index, flag)?, flag)?);
            Ok(true)
        }
        "--min-taste" => {
            builder.min_taste = Some(parse_score_threshold(next_value(args, index, flag)?, flag)?);
            Ok(true)
        }
        "--min-salience" => {
            builder.legacy_min_salience = Some(parse_score_threshold(next_value(args, index, flag)?, flag)?);
            Ok(true)
        }
        "--format" => {
            let raw = next_value(args, index, flag)?;
            let parsed = OutputFormat::parse(raw)
                .ok_or_else(|| format!("unknown --format `{raw}` (expected `prompt`, `json`, or `digest`)"))?;
            builder.format = Some(parsed);
            Ok(true)
        }
        "--ledger" => {
            builder.ledger = Some(PathBuf::from(next_value(args, index, flag)?));
            Ok(true)
        }
        "--cost-ledger" => {
            for item in next_value(args, index, flag)?.split(',').filter(|s| !s.is_empty()) {
                builder.cost_ledgers.push(PathBuf::from(item));
            }
            Ok(true)
        }
        "--changed-files" => {
            let raw = next_value(args, index, flag)?;
            for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                builder.changed_files.push(item.replace('\\', "/"));
            }
            Ok(true)
        }
        "--git-diff" => {
            builder.git_diff = Some(next_value(args, index, flag)?.to_owned());
            Ok(true)
        }
        "--repo" => {
            builder.repo = Some(PathBuf::from(next_value(args, index, flag)?));
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_score_threshold(raw: &str, flag: &str) -> Result<u8, String> {
    let parsed = raw.parse::<u8>().map_err(|_| format!("{flag} must be an integer in 0..=100, got `{raw}`"))?;
    if parsed > 100 {
        return Err(format!("{flag} must be in 0..=100, got {parsed}"));
    }
    Ok(parsed)
}

fn next_value<'a>(args: &'a [String], index: &mut usize, flag: &str) -> Result<&'a str, String> {
    let value = args.get(*index + 1).map(String::as_str).ok_or_else(|| format!("{flag} requires a value"))?;
    *index += 2;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn check_defaults_match_attention_budget() {
        let cmd =
            parse_command(&vec_strings(&["check", "corpus/ab/journal_vault.rs"])).expect("check command should parse");
        let Command::Check(args) = cmd else {
            panic!("expected Check command");
        };
        assert_eq!(args.target, PathBuf::from("corpus/ab/journal_vault.rs"));
        assert_eq!(args.scoring.top, 3);
        assert_eq!(args.scoring.min_objective, 50);
        assert_eq!(args.scoring.min_taste, 70);
        assert_eq!(args.scoring.format, OutputFormat::Prompt);
    }

    #[test]
    fn cargo_accepts_multiple_packages_and_scoring_flags() {
        let cmd = parse_command(&vec_strings(&[
            "cargo",
            "--manifest-path",
            "demo/Cargo.toml",
            "-p",
            "alpha",
            "--package",
            "beta",
            "--top",
            "5",
            "--min-objective",
            "60",
            "--min-taste",
            "80",
            "--format",
            "digest",
        ]))
        .expect("cargo command should parse");
        let Command::Cargo(args) = cmd else {
            panic!("expected Cargo command");
        };
        assert_eq!(args.manifest_path, PathBuf::from("demo/Cargo.toml"));
        assert_eq!(args.packages, vec!["alpha", "beta"]);
        assert_eq!(args.scoring.top, 5);
        assert_eq!(args.scoring.min_objective, 60);
        assert_eq!(args.scoring.min_taste, 80);
        assert_eq!(args.scoring.format, OutputFormat::Digest);
    }

    #[test]
    fn feedback_maps_all_four_outcomes() {
        let pairs = [
            ("verified-fix", ReviewOutcome::RefactoredAndVerified),
            ("accepted-refactor", ReviewOutcome::AcceptedRefactor),
            ("false-alarm", ReviewOutcome::DischargedFalseAlarm),
            ("rejected", ReviewOutcome::BrokenOrIgnored),
        ];
        for (label, expected) in pairs {
            let cmd = parse_command(&vec_strings(&[
                "feedback",
                "sync:Vault",
                "--features",
                "{}",
                "--outcome",
                label,
                "--profile",
                "profiles/yours.json",
            ]))
            .expect("feedback command should parse");
            let Command::Feedback(args) = cmd else {
                panic!("expected Feedback command");
            };
            assert_eq!(args.outcome, expected);
            assert_eq!(args.outcome_label, label);
        }
    }

    #[test]
    fn rejects_out_of_range_thresholds() {
        let err = parse_command(&vec_strings(&["check", "a.rs", "--min-objective", "101"]))
            .expect_err("threshold above 100 should fail");
        assert!(err.contains("0..=100"));
    }
}
