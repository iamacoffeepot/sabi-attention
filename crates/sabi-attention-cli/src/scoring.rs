//! Dual-head (`objective` + `taste`) MIR salience scoring, ledger filtering, and online RL updates.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use sabi_attention::ledger::{FilterOutcome, Ledger, OpenFrame};
use sabi_attention::model::{AttentionFrame, AttentionReport, FrameRole};
use sabi_scorer::train::update_from_outcome;
use sabi_scorer::{AttentionProfile, FeatureVector, ReviewOutcome, default_objective, default_taste_strict_actor};

/// Where an active [`AttentionProfile`] was loaded from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProfileSource {
    File(PathBuf),
    BuiltInDefault,
}

impl ProfileSource {
    /// Formats a human-readable source label.
    #[must_use]
    pub(crate) fn display_label(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::BuiltInDefault => "built-in default".to_owned(),
        }
    }
}

/// An [`AttentionProfile`] paired with its provenance on disk (or built-in default).
#[derive(Clone, Debug)]
pub(crate) struct ResolvedProfile {
    pub profile: AttentionProfile,
    pub source: ProfileSource,
}

/// Thresholds and attention budget controlling dual-head frame selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DualHeadConfig {
    pub min_objective: u8,
    pub min_taste: u8,
    pub top: usize,
    pub scope: ReviewScope,
}

/// Which frames a review is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReviewScope {
    Everything,
    /// Only those touching these paths or `path:start-end` hunks. None at all when nothing changed.
    Changed(Vec<String>),
}

impl ReviewScope {
    fn covers(&self, frame: &AttentionFrame) -> bool {
        match self {
            Self::Everything => true,
            Self::Changed(files) => frame_touches_any_file(frame, files),
        }
    }
}

/// Per-crate analysis metadata aggregated across one or more reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CrateSummary {
    pub crate_name: String,
    pub analyzed_adts: u64,
    pub analyzed_bodies: u64,
    pub total_frames: usize,
}

/// One open attention frame scored by both the `objective` and `taste` heads.
#[derive(Clone, Debug)]
pub(crate) struct ScoredFrame {
    pub crate_name: String,
    pub frame: AttentionFrame,
    pub objective_score: u8,
    pub taste_score: u8,
    pub objective_logit: f64,
    pub taste_logit: f64,
    pub objective_hit: bool,
    pub taste_hit: bool,
    pub objective_explain: Vec<(String, f64)>,
    pub taste_explain: Vec<(String, f64)>,
    pub reopened_from_reason: Option<String>,
}

impl ScoredFrame {
    /// Returns `max(objective_score, taste_score)`.
    #[must_use]
    pub(crate) const fn effective_score(&self) -> u8 {
        if self.objective_score >= self.taste_score {
            self.objective_score
        } else {
            self.taste_score
        }
    }

    /// Returns a compact tag showing which head(s) crossed threshold.
    #[must_use]
    pub(crate) const fn head_tag(&self) -> &'static str {
        match (self.objective_hit, self.taste_hit) {
            (true, true) => "OBJECTIVE+TASTE",
            (true, false) => "OBJECTIVE",
            (false, true) => "TASTE",
            (false, false) => "BELOW-THRESHOLD",
        }
    }
}

/// Dual-head scoring, ledger filtering, and budget enforcement result across one or more crates.
#[derive(Clone, Debug)]
pub(crate) struct ScoredOutcome {
    pub crates: Vec<CrateSummary>,
    pub objective_profile: ResolvedProfile,
    pub taste_profile: ResolvedProfile,
    pub config: DualHeadConfig,
    pub open: Vec<ScoredFrame>,
    pub discharged_valid: usize,
    pub reopened_count: usize,
    pub below_threshold: usize,
    pub budget_omitted: usize,
    pub outside_diff: usize,
}

impl ScoredOutcome {
    /// Converts this dual-head outcome into a [`FilterOutcome`] for `sabi-attention` hook adapters.
    #[must_use]
    pub(crate) fn to_filter_outcome(&self) -> FilterOutcome {
        let crate_name = match self.crates.as_slice() {
            [] => String::new(),
            [single] => single.crate_name.clone(),
            many => many.iter().map(|item| item.crate_name.as_str()).collect::<Vec<_>>().join(","),
        };
        let open = self
            .open
            .iter()
            .map(|scored| {
                let mut frame = scored.frame.clone();
                frame.salience = scored.effective_score();
                OpenFrame { frame, reopened_from_reason: scored.reopened_from_reason.clone() }
            })
            .collect();
        FilterOutcome {
            crate_name,
            open,
            discharged_valid: self.discharged_valid,
            reopened_count: self.reopened_count,
            budget_omitted: self.budget_omitted,
        }
    }

    /// Returns total ADTs analyzed across all input crates.
    #[must_use]
    pub(crate) fn total_adts(&self) -> u64 {
        self.crates.iter().map(|item| item.analyzed_adts).sum()
    }

    /// Returns total bodies analyzed across all input crates.
    #[must_use]
    pub(crate) fn total_bodies(&self) -> u64 {
        self.crates.iter().map(|item| item.analyzed_bodies).sum()
    }

    /// Returns total raw compiler frames emitted across all input crates.
    #[must_use]
    pub(crate) fn total_frames(&self) -> usize {
        self.crates.iter().map(|item| item.total_frames).sum()
    }
}

/// Per-feature weight shift caused by one online RL feedback update.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WeightDelta {
    pub feature: String,
    pub count: u32,
    pub before: f64,
    pub after: f64,
    pub delta: f64,
}

/// Full before/after summary returned by [`apply_feedback`].
#[derive(Clone, Debug)]
pub(crate) struct FeedbackUpdate {
    pub frame_id: String,
    pub outcome_label: String,
    pub reward: f64,
    pub profile_path: PathBuf,
    pub profile_name: String,
    pub initialized_from: Option<String>,
    pub before_trained_examples: u64,
    pub after_trained_examples: u64,
    pub before_score: u8,
    pub after_score: u8,
    pub before_probability: f64,
    pub after_probability: f64,
    pub before_logit: f64,
    pub after_logit: f64,
    pub before_bias: f64,
    pub after_bias: f64,
    pub weight_deltas: Vec<WeightDelta>,
}

/// Loads a single [`AttentionProfile`] from JSON on disk.
pub(crate) fn load_profile_from_file(path: &Path) -> Result<AttentionProfile, String> {
    let raw =
        fs::read_to_string(path).map_err(|error| format!("failed to read profile `{}`: {error}", path.display()))?;
    AttentionProfile::from_json(&raw).map_err(|error| format!("failed to parse profile `{}`: {error}", path.display()))
}

/// Resolves the active `objective` profile (`--objective-profile`, `<repo>/profiles/objective.json`, or built-in).
pub(crate) fn load_objective_profile(explicit: Option<&Path>, repo_root: &Path) -> Result<ResolvedProfile, String> {
    if let Some(path) = explicit {
        return Ok(ResolvedProfile {
            profile: load_profile_from_file(path)?,
            source: ProfileSource::File(path.to_path_buf()),
        });
    }
    let default_path = repo_root.join("profiles/objective.json");
    if default_path.exists() {
        return Ok(ResolvedProfile {
            profile: load_profile_from_file(&default_path)?,
            source: ProfileSource::File(default_path),
        });
    }
    Ok(ResolvedProfile { profile: default_objective(), source: ProfileSource::BuiltInDefault })
}

/// Resolves the active `taste` profile (`--taste-profile`, `<repo>/profiles/taste-strict-actor.json`, or built-in).
pub(crate) fn load_taste_profile(explicit: Option<&Path>, repo_root: &Path) -> Result<ResolvedProfile, String> {
    if let Some(path) = explicit {
        return Ok(ResolvedProfile {
            profile: load_profile_from_file(path)?,
            source: ProfileSource::File(path.to_path_buf()),
        });
    }
    let default_path = repo_root.join("profiles/taste-strict-actor.json");
    if default_path.exists() {
        return Ok(ResolvedProfile {
            profile: load_profile_from_file(&default_path)?,
            source: ProfileSource::File(default_path),
        });
    }
    Ok(ResolvedProfile { profile: default_taste_strict_actor(), source: ProfileSource::BuiltInDefault })
}

/// Resolves the `taste` profile for `status`, preferring `<repo>/profiles/yours.json` when present.
pub(crate) fn load_status_taste_profile(explicit: Option<&Path>, repo_root: &Path) -> Result<ResolvedProfile, String> {
    if let Some(path) = explicit {
        return Ok(ResolvedProfile {
            profile: load_profile_from_file(path)?,
            source: ProfileSource::File(path.to_path_buf()),
        });
    }
    let personal_path = repo_root.join("profiles/yours.json");
    if personal_path.exists() {
        return Ok(ResolvedProfile {
            profile: load_profile_from_file(&personal_path)?,
            source: ProfileSource::File(personal_path),
        });
    }
    load_taste_profile(None, repo_root)
}

/// Resolves the baseline profile for `status` drift comparisons.
pub(crate) fn load_baseline_profile(explicit: Option<&Path>, repo_root: &Path) -> Result<ResolvedProfile, String> {
    load_taste_profile(explicit, repo_root)
}

/// Returns the default personal taste profile path (`<repo>/profiles/yours.json` when `profiles/` exists).
#[must_use]
pub(crate) fn default_personal_profile_path(repo_root: &Path) -> PathBuf {
    let profiles_dir = repo_root.join("profiles");
    if profiles_dir.is_dir() {
        profiles_dir.join("yours.json")
    } else {
        PathBuf::from("profiles/yours.json")
    }
}

/// Scores every frame across `reports` with both heads, applies ledger & threshold filters, ranks,
/// and enforces the `--top` attention budget.
#[must_use]
pub(crate) fn score_reports(
    reports: &[AttentionReport],
    objective: &ResolvedProfile,
    taste: &ResolvedProfile,
    ledger: &Ledger,
    config: DualHeadConfig,
) -> ScoredOutcome {
    let mut crates = Vec::with_capacity(reports.len());
    let mut candidates = Vec::new();
    let mut discharged_valid = 0usize;
    let mut reopened_count = 0usize;
    let mut below_threshold = 0usize;
    let mut outside_diff = 0usize;

    for report in reports {
        crates.push(CrateSummary {
            crate_name: report.crate_name.clone(),
            analyzed_adts: report.analyzed_adts,
            analyzed_bodies: report.analyzed_bodies,
            total_frames: report.frames.len(),
        });

        for frame in &report.frames {
            if !config.scope.covers(frame) {
                outside_diff += 1;
                continue;
            }
            let features = FeatureVector::from_map(&frame.features);
            let objective_logit = objective.profile.logit(&features);
            let taste_logit = taste.profile.logit(&features);
            let objective_score = objective.profile.score(&features);
            let taste_score = taste.profile.score(&features);
            let objective_hit = objective_score >= config.min_objective;
            let taste_hit = taste_score >= config.min_taste;

            if !objective_hit && !taste_hit {
                below_threshold += 1;
                continue;
            }

            let reopened_from_reason = match ledger.get(&frame.frame_id) {
                Some(entry) if entry.fingerprint == frame.fingerprint => {
                    discharged_valid += 1;
                    continue;
                }
                Some(entry) => {
                    reopened_count += 1;
                    Some(entry.reason.clone())
                }
                None => None,
            };

            let objective_explain = objective.profile.explain(&features);
            let taste_explain = taste.profile.explain(&features);

            candidates.push(ScoredFrame {
                crate_name: report.crate_name.clone(),
                frame: frame.clone(),
                objective_score,
                taste_score,
                objective_logit,
                taste_logit,
                objective_hit,
                taste_hit,
                objective_explain,
                taste_explain,
                reopened_from_reason,
            });
        }
    }

    candidates.sort_by(|left, right| {
        right
            .objective_hit
            .cmp(&left.objective_hit)
            // What a fix closes comes before what only asks for a reviewer's eye, such as an `unsafe` block.
            .then_with(|| is_defect(right).cmp(&is_defect(left)))
            .then_with(|| right.effective_score().cmp(&left.effective_score()))
            .then_with(|| right.objective_score.cmp(&left.objective_score))
            .then_with(|| right.taste_score.cmp(&left.taste_score))
            // Scores stop at 100, so what lies behind them ranks the frames that reach it, before any name does.
            .then_with(|| {
                let r_logit = right.objective_logit.max(right.taste_logit);
                let l_logit = left.objective_logit.max(left.taste_logit);
                r_logit.total_cmp(&l_logit)
            })
            .then_with(|| left.crate_name.cmp(&right.crate_name))
            .then_with(|| left.frame.frame_id.cmp(&right.frame.frame_id))
    });

    let total_open = candidates.len();
    let budget_omitted = total_open.saturating_sub(config.top);
    candidates.truncate(config.top);

    ScoredOutcome {
        crates,
        objective_profile: objective.clone(),
        taste_profile: taste.clone(),
        config,
        open: candidates,
        discharged_valid,
        reopened_count,
        below_threshold,
        budget_omitted,
        outside_diff,
    }
}

fn is_defect(scored: &ScoredFrame) -> bool {
    scored.frame.role() == FrameRole::Defect
}

/// Parses a feature specification (inline JSON object or path to a JSON file).
pub(crate) fn parse_features_spec(spec: &str) -> Result<FeatureVector, String> {
    let raw = if spec.trim_start().starts_with('{') {
        spec.to_owned()
    } else {
        fs::read_to_string(spec).map_err(|error| format!("failed to read features file `{spec}`: {error}"))?
    };
    FeatureVector::from_json(&raw).map_err(|error| format!("failed to parse features: {error}"))
}

/// Loads or initializes the target taste profile, applies one online RL update, saves it to disk,
/// and returns exact before/after metrics and weight deltas.
pub(crate) fn apply_feedback(
    frame_id: &str,
    features_spec: &str,
    outcome: ReviewOutcome,
    outcome_label: &str,
    explicit_profile: Option<&Path>,
    repo_root: &Path,
) -> Result<FeedbackUpdate, String> {
    let features = parse_features_spec(features_spec)?;
    let profile_path = explicit_profile.map_or_else(|| default_personal_profile_path(repo_root), Path::to_path_buf);

    let (mut profile, initialized_from) = if profile_path.exists() {
        (load_profile_from_file(&profile_path)?, None)
    } else {
        let seed = load_taste_profile(None, repo_root)?;
        let mut cloned = seed.profile;
        if let Some(stem) = profile_path.file_stem().and_then(|part| part.to_str())
            && !stem.trim().is_empty()
        {
            stem.clone_into(&mut cloned.name);
        }
        (cloned, Some(seed.source.display_label()))
    };

    let before_profile = profile.clone();
    let before_trained_examples = profile.trained_examples;
    let before_score = profile.score(&features);
    let before_probability = profile.probability(&features);
    let before_logit = profile.logit(&features);
    let before_bias = profile.bias;
    let reward = outcome.reward(profile.attention_cost_penalty);

    update_from_outcome(&mut profile, &features, outcome);

    let after_trained_examples = profile.trained_examples;
    let after_score = profile.score(&features);
    let after_probability = profile.probability(&features);
    let after_logit = profile.logit(&features);
    let after_bias = profile.bias;

    if let Some(parent) = profile_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create directory `{}`: {error}", parent.display()))?;
    }
    let serialized =
        profile.to_json_pretty().map_err(|error| format!("failed to serialize updated profile: {error}"))?;
    fs::write(&profile_path, serialized)
        .map_err(|error| format!("failed to write profile `{}`: {error}", profile_path.display()))?;

    let mut feature_names = BTreeSet::new();
    for key in before_profile.weights.keys() {
        feature_names.insert(key.as_str());
    }
    for key in profile.weights.keys() {
        feature_names.insert(key.as_str());
    }

    let mut weight_deltas = Vec::new();
    for name in feature_names {
        let before = before_profile.weights.get(name).copied().unwrap_or(0.0);
        let after = profile.weights.get(name).copied().unwrap_or(0.0);
        let delta = after - before;
        if delta.abs() > 1e-9 {
            weight_deltas.push(WeightDelta {
                feature: name.to_owned(),
                count: features.get(name),
                before,
                after,
                delta,
            });
        }
    }
    weight_deltas.sort_by(|left, right| {
        right.delta.abs().total_cmp(&left.delta.abs()).then_with(|| left.feature.cmp(&right.feature))
    });

    Ok(FeedbackUpdate {
        frame_id: frame_id.to_owned(),
        outcome_label: outcome_label.to_owned(),
        reward,
        profile_path,
        profile_name: profile.name,
        initialized_from,
        before_trained_examples,
        after_trained_examples,
        before_score,
        after_score,
        before_probability,
        after_probability,
        before_logit,
        after_logit,
        before_bias,
        after_bias,
        weight_deltas,
    })
}



fn parse_diff_spec(spec: &str) -> (&str, Option<(u32, u32)>) {
    if let Some((path, range)) = spec.rsplit_once(':')
        && let Some((start_s, end_s)) = range.split_once('-')
        && let (Ok(start), Ok(end)) = (start_s.parse::<u32>(), end_s.parse::<u32>())
    {
        return (path, Some((start, end.max(start))));
    }
    (spec, None)
}

fn span_matches_diff(span: &sabi_attention::model::SourceSpan, changed_specs: &[String]) -> bool {
    let norm = span.file.replace('\\', "/");
    let trimmed = norm.trim_start_matches('/');
    changed_specs.iter().any(|raw| {
        let (path_part, line_range) = parse_diff_spec(raw);
        let c = path_part.trim_start_matches('/');
        let file_ok = trimmed == c || trimmed.ends_with(&format!("/{c}")) || c.ends_with(&format!("/{trimmed}"));
        if !file_ok {
            return false;
        }
        match line_range {
            Some((start, end)) => span.start_line <= end.saturating_add(2) && span.end_line.saturating_add(2) >= start,
            None => true,
        }
    })
}

fn frame_touches_any_file(frame: &AttentionFrame, changed_files: &[String]) -> bool {
    if frame.regions.iter().any(|r| span_matches_diff(&r.span, changed_files)) {
        return true;
    }
    if frame.compiler_facts.iter().any(|f| f.span.as_ref().is_some_and(|s| span_matches_diff(s, changed_files))) {
        return true;
    }
    frame.impact_cone.methods.iter().any(|m| m.span.as_ref().is_some_and(|s| span_matches_diff(s, changed_files)))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::env;
    use std::process;
    use std::slice;
    use std::time::{SystemTime, UNIX_EPOCH};

    use sabi_attention::fingerprint::compute_frame_fingerprint;
    use sabi_attention::ledger::DischargeEntry;
    use sabi_attention::model::{ImpactCone, Obligation, ObligationKind, ObligationMode};

    use super::*;

    fn make_frame(id: &str, features: &[(&str, u32)]) -> AttentionFrame {
        let mut map = BTreeMap::new();
        for &(key, value) in features {
            map.insert(key.to_owned(), value);
        }
        let mut frame = AttentionFrame {
            frame_id: id.to_owned(),
            axis: "concurrency.shared_mutability".to_owned(),
            kind: ObligationKind::Concern,
            salience: 50,
            summary: format!("Summary for {id}"),
            regions: Vec::new(),
            compiler_facts: Vec::new(),
            impact_cone: ImpactCone { methods: Vec::new(), callers: Vec::new() },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec!["Why is this lock needed?".to_owned()],
            },
            features: map,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frame
    }

    fn default_heads() -> (ResolvedProfile, ResolvedProfile) {
        (
            ResolvedProfile { profile: default_objective(), source: ProfileSource::BuiltInDefault },
            ResolvedProfile { profile: default_taste_strict_actor(), source: ProfileSource::BuiltInDefault },
        )
    }

    #[test]
    fn objective_hits_rank_ahead_of_taste_only_hits_and_budget_truncates() {
        let (objective, taste) = default_heads();
        let taste_only_high = make_frame(
            "sync:BespokeActor",
            &[("bespoke_scheduler", 2), ("leaky_pub_sync", 1), ("disjoint_clusters", 2)],
        );
        let objective_hazard = make_frame("sync:LockAcrossIo", &[("lock_across_blocking", 1), ("blocking_locks", 1)]);
        let low_noise = make_frame("sync:BenignAtomic", &[("sync_fields", 1)]);
        let second_objective = make_frame("sync:NestedDeadlock", &[("nested_locks", 1), ("loop_under_lock", 1)]);
        let third_taste = make_frame("sync:PubMutex", &[("leaky_pub_sync", 2), ("sync_fields", 2)]);

        let report = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 5,
            analyzed_bodies: 12,
            frames: vec![taste_only_high, objective_hazard, low_noise, second_objective, third_taste],
        };

        let outcome = score_reports(
            &[report],
            &objective,
            &taste,
            &Ledger::default(),
            DualHeadConfig { min_objective: 50, min_taste: 70, top: 3, scope: ReviewScope::Everything },
        );

        assert_eq!(outcome.below_threshold, 1);
        assert_eq!(outcome.open.len(), 3);
        assert_eq!(outcome.budget_omitted, 1);
        assert!(outcome.open[0].objective_hit);
        assert!(outcome.open[1].objective_hit);
        assert!(!outcome.open[2].objective_hit);
        assert!(outcome.open[2].taste_hit);
        assert_eq!(outcome.open[2].frame.frame_id, "sync:BespokeActor");
    }

    #[test]
    fn ledger_discharges_and_reopens_under_dual_head_scoring() {
        let (objective, taste) = default_heads();
        let frame = make_frame("sync:Vault", &[("lock_across_blocking", 1), ("blocking_locks", 2)]);
        let original_fingerprint = frame.fingerprint.clone();
        let report = AttentionReport {
            crate_name: "vault".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 2,
            frames: vec![frame],
        };

        let mut ledger = Ledger::default();
        ledger.record(DischargeEntry {
            frame_id: "sync:Vault".to_owned(),
            fingerprint: original_fingerprint,
            reason: "verified off hot path".to_owned(),
        });

        let config = DualHeadConfig { min_objective: 50, min_taste: 70, top: 3, scope: ReviewScope::Everything };
        let discharged = score_reports(slice::from_ref(&report), &objective, &taste, &ledger, config.clone());
        assert!(discharged.open.is_empty());
        assert_eq!(discharged.discharged_valid, 1);

        let mut mutated = report;
        mutated.frames[0].features.insert("nested_locks".to_owned(), 1);
        mutated.frames[0].fingerprint = compute_frame_fingerprint(&mutated.frames[0]);

        let reopened = score_reports(&[mutated], &objective, &taste, &ledger, config);
        assert_eq!(reopened.open.len(), 1);
        assert_eq!(reopened.reopened_count, 1);
        assert_eq!(reopened.open[0].reopened_from_reason.as_deref(), Some("verified off hot path"));
    }

    #[test]
    fn feedback_initializes_profile_and_shifts_weights_on_false_alarm() {
        let stamp_nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |dur| dur.as_nanos());
        let tmp_dir = env::temp_dir().join(format!("sabi-cli-feedback-test-{}-{stamp_nanos}", process::id()));
        fs::create_dir_all(&tmp_dir).expect("create temp test dir");
        let profile_path = tmp_dir.join("profiles/yours.json");

        let update = apply_feedback(
            "sync:LeakyWrapper",
            r#"{"leaky_pub_sync":1,"sync_fields":1}"#,
            ReviewOutcome::DischargedFalseAlarm,
            "false-alarm",
            Some(&profile_path),
            &tmp_dir,
        )
        .expect("feedback update should succeed");

        assert!(profile_path.exists());
        assert!(update.initialized_from.is_some());
        assert_eq!(update.before_trained_examples, 0);
        assert_eq!(update.after_trained_examples, 1);
        assert!(update.after_logit < update.before_logit);

        let leaky_delta = update
            .weight_deltas
            .iter()
            .find(|item| item.feature == "leaky_pub_sync")
            .expect("leaky_pub_sync weight should change");
        assert!(leaky_delta.delta < 0.0);

        let reloaded = load_profile_from_file(&profile_path).expect("saved profile should reload");
        assert_eq!(reloaded.name, "yours");
        assert_eq!(reloaded.trained_examples, 1);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
    #[test]
    fn changed_files_filters_frames_outside_diff() {
        let mut inside = make_frame("sync:inside", &[("blocking_locks", 1), ("lock_across_blocking", 1)]);
        inside.regions.push(sabi_attention::model::Region {
            symbol: "Inside".to_owned(),
            ty: "std::sync::Mutex<u32>".to_owned(),
            span: sabi_attention::model::SourceSpan {
                file: "/repo/crates/app/src/executor.rs".to_owned(),
                start_line: 10,
                start_column: 1,
                end_line: 12,
                end_column: 2,
            },
        });
        let mut outside = make_frame("sync:outside", &[("blocking_locks", 2), ("lock_across_blocking", 2)]);
        outside.regions.push(sabi_attention::model::Region {
            symbol: "Outside".to_owned(),
            ty: "std::sync::Mutex<u32>".to_owned(),
            span: sabi_attention::model::SourceSpan {
                file: "/repo/crates/app/src/unrelated.rs".to_owned(),
                start_line: 20,
                start_column: 1,
                end_line: 22,
                end_column: 2,
            },
        });
        let report = AttentionReport {
            crate_name: "app".to_owned(),
            analyzed_adts: 2,
            analyzed_bodies: 4,
            frames: vec![outside, inside],
        };
        let (objective, taste) = default_heads();
        let outcome = score_reports(
            &[report],
            &objective,
            &taste,
            &Ledger::default(),
            DualHeadConfig {
                min_objective: 50,
                min_taste: 70,
                top: 3,
                scope: ReviewScope::Changed(vec!["crates/app/src/executor.rs".to_owned()]),
            },
        );
        assert_eq!(outcome.outside_diff, 1);
        assert_eq!(outcome.open.len(), 1);
        assert_eq!(outcome.open[0].frame.frame_id, "sync:inside");
    }
    #[test]
    fn hunk_line_ranges_ignore_untouched_regions_and_callers() {
        let mut touched = make_frame("sync:touched", &[("blocking_locks", 1), ("lock_across_blocking", 1)]);
        touched.regions.push(sabi_attention::model::Region {
            symbol: "Touched".to_owned(),
            ty: "std::sync::Mutex<u32>".to_owned(),
            span: sabi_attention::model::SourceSpan {
                file: "/repo/crates/app/src/sync.rs".to_owned(),
                start_line: 40,
                start_column: 1,
                end_line: 55,
                end_column: 2,
            },
        });
        let mut untouched_same_file = make_frame("sync:untouched", &[("blocking_locks", 2), ("lock_across_blocking", 2)]);
        untouched_same_file.regions.push(sabi_attention::model::Region {
            symbol: "Untouched".to_owned(),
            ty: "std::sync::Mutex<u32>".to_owned(),
            span: sabi_attention::model::SourceSpan {
                file: "/repo/crates/app/src/sync.rs".to_owned(),
                start_line: 200,
                start_column: 1,
                end_line: 220,
                end_column: 2,
            },
        });
        let mut caller_only = make_frame("sync:caller_only", &[("blocking_locks", 2), ("lock_across_blocking", 2)]);
        caller_only.regions.push(sabi_attention::model::Region {
            symbol: "Other".to_owned(),
            ty: "std::sync::Mutex<u32>".to_owned(),
            span: sabi_attention::model::SourceSpan {
                file: "/repo/crates/app/src/other.rs".to_owned(),
                start_line: 10,
                start_column: 1,
                end_line: 20,
                end_column: 2,
            },
        });
        caller_only.impact_cone.callers.push(sabi_attention::model::ConeSymbol {
            name: "sync::helper".to_owned(),
            span: Some(sabi_attention::model::SourceSpan {
                file: "/repo/crates/app/src/sync.rs".to_owned(),
                start_line: 45,
                start_column: 1,
                end_line: 48,
                end_column: 2,
            }),
        });
        let report = AttentionReport {
            crate_name: "app".to_owned(),
            analyzed_adts: 3,
            analyzed_bodies: 6,
            frames: vec![untouched_same_file, caller_only, touched],
        };
        let (objective, taste) = default_heads();
        let outcome = score_reports(
            &[report],
            &objective,
            &taste,
            &Ledger::default(),
            DualHeadConfig {
                min_objective: 50,
                min_taste: 70,
                top: 3,
                scope: ReviewScope::Changed(vec!["crates/app/src/sync.rs:42-50".to_owned()]),
            },
        );
        assert_eq!(outcome.outside_diff, 2);
        assert_eq!(outcome.open.len(), 1);
        assert_eq!(outcome.open[0].frame.frame_id, "sync:touched");
    }

}
