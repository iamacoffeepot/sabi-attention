//! Command-line interface for initializing, training, comparing, and evaluating `sabi-scorer` profiles.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use sabi_scorer::{
    AttentionProfile, FeatureVector, ProfileKind, TrainConfig, default_objective, default_taste_strict_actor,
    diff_profiles, format_diff_report, parse_jsonl, train_profile,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            let _ = writeln!(io::stderr().lock(), "error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first().map(String::as_str) else {
        write_usage()?;
        return Ok(());
    };

    match command {
        "-h" | "--help" | "help" => write_usage(),
        "init-defaults" => cmd_init_defaults(&args[1..]),
        "train" => cmd_train(&args[1..]),
        "diff" => cmd_diff(&args[1..]),
        "score" => cmd_score(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'. Run 'sabi-scorer --help' for usage.")),
    }
}

fn write_usage() -> Result<(), String> {
    let usage = "\
sabi-scorer - learned MIR salience scorer and profile comparator

USAGE:
  sabi-scorer init-defaults --out-dir <dir>
  sabi-scorer train --input <examples.jsonl> --name <name> --kind <objective|taste> --out <profile.json> [OPTIONS]
  sabi-scorer diff <profile-a.json> <profile-b.json>
  sabi-scorer score --profile <profile.json> --features <json-or-path>

TRAIN OPTIONS:
  --epochs <usize>           Maximum gradient descent epochs (default: 500)
  --learning-rate <f64>      Gradient descent step size (default: 0.25)
  --l2 <f64>                 L2 regularization coefficient (default: 0.01)
  --penalty <f64>            Attention cost penalty for false alarms (default: 0.55 objective, 0.25 taste)
";
    write_stdout(usage)
}

fn cmd_init_defaults(args: &[String]) -> Result<(), String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next_value(args, &mut index, "--out-dir")?));
            }
            flag => return Err(format!("unexpected argument '{flag}' for init-defaults")),
        }
        index += 1;
    }

    let dir = out_dir.ok_or_else(|| "init-defaults requires --out-dir <dir>".to_owned())?;
    fs::create_dir_all(&dir).map_err(|err| format!("failed to create directory '{}': {err}", dir.display()))?;

    let defaults = [("objective.json", default_objective()), ("taste-strict-actor.json", default_taste_strict_actor())];
    for (filename, profile) in defaults {
        let path = dir.join(filename);
        let serialized = profile.to_json_pretty().map_err(|err| err.to_string())?;
        fs::write(&path, serialized).map_err(|err| format!("failed to write '{}': {err}", path.display()))?;
        write_stdout(&format!("wrote {}\n", path.display()))?;
    }
    Ok(())
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut kind: Option<ProfileKind> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut epochs: Option<usize> = None;
    let mut learning_rate: Option<f64> = None;
    let mut l2_regularization: Option<f64> = None;
    let mut attention_cost_penalty: Option<f64> = None;

    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--input" => input_path = Some(PathBuf::from(next_value(args, &mut index, "--input")?)),
            "--name" => name = Some(next_value(args, &mut index, "--name")?.to_owned()),
            "--kind" => {
                let raw = next_value(args, &mut index, "--kind")?;
                let parsed = ProfileKind::parse(raw)
                    .ok_or_else(|| format!("invalid --kind '{raw}' (expected 'objective' or 'taste')"))?;
                kind = Some(parsed);
            }
            "--out" => out_path = Some(PathBuf::from(next_value(args, &mut index, "--out")?)),
            "--epochs" => {
                let raw = next_value(args, &mut index, "--epochs")?;
                epochs = Some(raw.parse::<usize>().map_err(|_| format!("invalid --epochs '{raw}'"))?);
            }
            "--learning-rate" => {
                let raw = next_value(args, &mut index, "--learning-rate")?;
                learning_rate = Some(raw.parse::<f64>().map_err(|_| format!("invalid --learning-rate '{raw}'"))?);
            }
            "--l2" => {
                let raw = next_value(args, &mut index, "--l2")?;
                l2_regularization = Some(raw.parse::<f64>().map_err(|_| format!("invalid --l2 '{raw}'"))?);
            }
            "--penalty" => {
                let raw = next_value(args, &mut index, "--penalty")?;
                attention_cost_penalty = Some(raw.parse::<f64>().map_err(|_| format!("invalid --penalty '{raw}'"))?);
            }
            flag => return Err(format!("unexpected argument '{flag}' for train")),
        }
        index += 1;
    }

    let input = input_path.ok_or_else(|| "train requires --input <examples.jsonl>".to_owned())?;
    let profile_name = name.ok_or_else(|| "train requires --name <name>".to_owned())?;
    let profile_kind = kind.ok_or_else(|| "train requires --kind <objective|taste>".to_owned())?;
    let output = out_path.ok_or_else(|| "train requires --out <profile.json>".to_owned())?;

    let mut config = TrainConfig::for_kind(profile_kind);
    if let Some(value) = epochs {
        config.epochs = value;
    }
    if let Some(value) = learning_rate {
        config.learning_rate = value;
    }
    if let Some(value) = l2_regularization {
        config.l2_regularization = value;
    }
    if let Some(value) = attention_cost_penalty {
        config.attention_cost_penalty = value;
    }

    let raw_jsonl = fs::read_to_string(&input).map_err(|err| format!("failed to read '{}': {err}", input.display()))?;
    let examples = parse_jsonl(&raw_jsonl).map_err(|err| err.to_string())?;
    let (profile, summary) =
        train_profile(profile_name, profile_kind, &examples, &config).map_err(|err| err.to_string())?;

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create directory '{}': {err}", parent.display()))?;
    }
    let serialized = profile.to_json_pretty().map_err(|err| err.to_string())?;
    fs::write(&output, serialized).map_err(|err| format!("failed to write '{}': {err}", output.display()))?;

    write_stdout(&format!(
        "trained '{}' ({}) on {} examples in {} epochs | loss {:.4} -> {:.4} | accuracy {:.1}% | wrote {}\n",
        profile.name,
        profile.kind.as_str(),
        summary.examples_used,
        summary.epochs_run,
        summary.initial_loss,
        summary.final_loss,
        summary.training_accuracy * 100.0,
        output.display()
    ))
}

fn cmd_diff(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err(
            "diff requires exactly two profile paths: sabi-scorer diff <profile-a.json> <profile-b.json>".to_owned()
        );
    }
    let profile_a = read_profile(Path::new(&args[0]))?;
    let profile_b = read_profile(Path::new(&args[1]))?;
    let comparison = diff_profiles(&profile_a, &profile_b);
    let report = format_diff_report(&comparison);
    write_stdout(&report)
}

fn cmd_score(args: &[String]) -> Result<(), String> {
    let mut profile_path: Option<PathBuf> = None;
    let mut features_arg: Option<String> = None;

    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--profile" => profile_path = Some(PathBuf::from(next_value(args, &mut index, "--profile")?)),
            "--features" => features_arg = Some(next_value(args, &mut index, "--features")?.to_owned()),
            flag => return Err(format!("unexpected argument '{flag}' for score")),
        }
        index += 1;
    }

    let path = profile_path.ok_or_else(|| "score requires --profile <profile.json>".to_owned())?;
    let raw_features_spec = features_arg.ok_or_else(|| "score requires --features <json-or-path>".to_owned())?;

    let profile = read_profile(&path)?;
    let features_json = if raw_features_spec.trim_start().starts_with('{') {
        raw_features_spec
    } else {
        fs::read_to_string(&raw_features_spec)
            .map_err(|err| format!("failed to read features file '{raw_features_spec}': {err}"))?
    };
    let features = FeatureVector::from_json(&features_json).map_err(|err| err.to_string())?;

    let score = profile.score(&features);
    let probability = profile.probability(&features);
    let logit = profile.logit(&features);
    let contributions = profile.explain(&features);

    let mut output = format!(
        "Profile: {} ({})\nSalience: {score}/100 (probability {probability:.4}, logit {logit:+.4}, bias {:+.4})\n",
        profile.name,
        profile.kind.as_str(),
        profile.bias
    );
    if contributions.is_empty() {
        output.push_str("Contributions: (none; all active features had zero weight or count)\n");
    } else {
        output.push_str("Top contributing MIR features:\n");
        for (feature, contribution) in contributions {
            let count = features.get(&feature);
            let weight = profile.weights.get(&feature).copied().unwrap_or(0.0);
            let _ = writeln!(
                output,
                "  - {feature:<28} count={count:<3} weight={weight:+.4} contribution={contribution:+.4}"
            );
        }
    }
    write_stdout(&output)
}

fn read_profile(path: &Path) -> Result<AttentionProfile, String> {
    let raw = fs::read_to_string(path).map_err(|err| format!("failed to read profile '{}': {err}", path.display()))?;
    AttentionProfile::from_json(&raw).map_err(|err| format!("failed to parse profile '{}': {err}", path.display()))
}

fn next_value<'a>(args: &'a [String], index: &mut usize, flag: &str) -> Result<&'a str, String> {
    *index += 1;
    args.get(*index).map(String::as_str).ok_or_else(|| format!("missing value for {flag}"))
}

fn write_stdout(text: &str) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    stdout.write_all(text.as_bytes()).map_err(|err| format!("failed to write to stdout: {err}"))
}
