//! Comprehensive tests for `sabi-scorer`: feature schema, L2 logistic convergence, RL bandit
//! updates, JSON roundtrip, profile diffing, and CLI workflow.

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::fs;
use std::process::{self, Command};

use sabi_scorer::{
    AttentionProfile, CANONICAL_FEATURES, FeatureVector, ProfileKind, ReviewOutcome, ScorerError, TrainConfig,
    default_objective, default_taste_strict_actor, diff_profiles, format_diff_report, parse_jsonl, sigmoid,
    train_profile, update_from_outcome,
};

#[test]
fn feature_vector_loads_from_map_and_json_preserving_extra_signals() -> Result<(), ScorerError> {
    let mut map = BTreeMap::new();
    map.insert("sync_fields".to_owned(), 3);
    map.insert("blocking_locks".to_owned(), 2);
    map.insert("lock_across_blocking".to_owned(), 1);
    map.insert("nested_locks".to_owned(), 2);
    map.insert("loop_under_lock".to_owned(), 1);
    map.insert("non_trivial_drops_under_lock".to_owned(), 1);
    map.insert("disjoint_clusters".to_owned(), 2);
    map.insert("leaky_pub_sync".to_owned(), 1);
    map.insert("thread_spawns".to_owned(), 1);
    map.insert("bespoke_scheduler".to_owned(), 1);
    map.insert("fan_in".to_owned(), 7);
    map.insert("fan_out".to_owned(), 4);
    map.insert("in_cycle".to_owned(), 1);
    map.insert("async_sync_bridge".to_owned(), 0);
    map.insert("ptr_identity_comparison".to_owned(), 0);
    map.insert("panic_under_lock".to_owned(), 0);
    map.insert("unbounded_collection".to_owned(), 0);
    map.insert("unbounded_io_wait".to_owned(), 0);
    map.insert("drop_hazard".to_owned(), 0);
    map.insert("ignored_io_result".to_owned(), 0);
    map.insert("quadratic_loop_op".to_owned(), 0);
    map.insert("unsafe_boundary".to_owned(), 0);
    map.insert("mutation_across_await".to_owned(), 0);
    map.insert("lock_order_inversion".to_owned(), 0);
    map.insert("unbounded_channel".to_owned(), 0);
    map.insert("unsynced_disk_mutation".to_owned(), 0);
    map.insert("oversized_layout".to_owned(), 0);
    map.insert("short_in_memory".to_owned(), 2);

    let from_map = FeatureVector::from_map(&map);
    assert_eq!(from_map.sync_fields, 3);
    assert_eq!(from_map.lock_across_blocking, 1);
    assert_eq!(from_map.nested_locks, 2);
    assert_eq!(from_map.fan_in, 7);
    assert_eq!(from_map.in_cycle, 1);
    assert_eq!(from_map.get("short_in_memory"), 2);
    assert_eq!(from_map.to_map(), map);

    let json = from_map.to_json_pretty()?;
    let roundtripped = FeatureVector::from_json(&json)?;
    assert_eq!(roundtripped, from_map);

    let with_bool = FeatureVector::from_json(r#"{"in_cycle": true, "lock_across_blocking": 2}"#)?;
    assert_eq!(with_bool.in_cycle, 1);
    assert_eq!(with_bool.lock_across_blocking, 2);
    assert_eq!(with_bool.nested_locks, 0);

    let negative_error = FeatureVector::from_json(r#"{"nested_locks": -1}"#);
    assert!(matches!(negative_error, Err(ScorerError::InvalidFeature(_))));
    Ok(())
}

#[test]
fn score_and_explain_are_interpretable_and_numerically_stable() {
    let profile = default_objective();
    let features = FeatureVector {
        sync_fields: 2,
        blocking_locks: 1,
        lock_across_blocking: 1,
        nested_locks: 1,
        fan_in: 3,
        ..FeatureVector::default()
    };

    let score = profile.score(&features);
    assert!(score >= 90, "expected high hazard score, got {score}");

    let explanations = profile.explain(&features);
    assert!(!explanations.is_empty());
    assert_eq!(explanations[0].0, "lock_across_blocking");
    assert_eq!(explanations[1].0, "nested_locks");

    for window in explanations.windows(2) {
        assert!(window[0].1.abs() >= window[1].1.abs());
    }

    let reconstructed_logit = profile.bias + explanations.iter().map(|(_, contribution)| *contribution).sum::<f64>();
    assert!((reconstructed_logit - profile.logit(&features)).abs() < 1e-12);

    assert_eq!(sigmoid(0.0), 0.5);
    assert!(sigmoid(10_000.0).is_finite());
    assert!(sigmoid(-10_000.0).is_finite());
    assert_eq!(profile.score(&FeatureVector { lock_across_blocking: 100_000, ..FeatureVector::default() }), 100);
}

#[test]
fn batch_trainer_converges_on_synthetic_mir_examples_and_decays_false_alarms() -> Result<(), ScorerError> {
    let dataset = "\
{\"features\": {\"lock_across_blocking\": 1, \"blocking_locks\": 1, \"sync_fields\": 1}, \"reward\": 1.0, \"label\": \"positive\"}
{\"features\": {\"lock_across_blocking\": 2, \"blocking_locks\": 2, \"fan_in\": 2}, \"reward\": 1.0, \"label\": \"positive\"}
{\"features\": {\"nested_locks\": 1, \"blocking_locks\": 2, \"sync_fields\": 2}, \"reward\": 1.0, \"label\": \"positive\"}
{\"features\": {\"nested_locks\": 2, \"in_cycle\": 1, \"blocking_locks\": 2}, \"reward\": 1.0, \"label\": \"positive\"}
{\"features\": {\"lock_across_blocking\": 1, \"nested_locks\": 1, \"loop_under_lock\": 1}, \"reward\": 1.0, \"label\": \"positive\"}
{\"features\": {\"lock_across_blocking\": 1, \"non_trivial_drops_under_lock\": 1}, \"reward\": 0.8, \"label\": \"positive\"}
{\"features\": {\"short_in_memory\": 1, \"sync_fields\": 1, \"blocking_locks\": 1}, \"reward\": 1.0, \"label\": \"negative\"}
{\"features\": {\"short_in_memory\": 2, \"sync_fields\": 1, \"blocking_locks\": 1}, \"reward\": 1.0, \"label\": \"negative\"}
{\"features\": {\"short_in_memory\": 1, \"fan_in\": 1}, \"reward\": 1.0, \"label\": \"negative\"}
{\"features\": {\"short_in_memory\": 2, \"blocking_locks\": 1, \"fan_out\": 1}, \"reward\": 1.0, \"label\": \"negative\"}
{\"features\": {\"short_in_memory\": 1, \"sync_fields\": 2}, \"reward\": 1.0, \"label\": \"negative\"}
{\"features\": {\"short_in_memory\": 3, \"sync_fields\": 1, \"blocking_locks\": 1}, \"reward\": 1.0, \"label\": \"negative\"}
";

    let examples = parse_jsonl(dataset)?;
    assert_eq!(examples.len(), 12);

    let low_penalty_config = TrainConfig {
        epochs: 800,
        learning_rate: 0.3,
        l2_regularization: 0.01,
        attention_cost_penalty: 0.5,
        convergence_tolerance: 1e-8,
    };
    let (profile_low, summary_low) =
        train_profile("learned-low-penalty", ProfileKind::Objective, &examples, &low_penalty_config)?;

    assert!(summary_low.final_loss < summary_low.initial_loss * 0.4);
    assert!(summary_low.training_accuracy >= 0.99);
    assert_eq!(profile_low.trained_examples, 12);

    let lock_across_weight = profile_low.weights.get("lock_across_blocking").copied().unwrap_or(0.0);
    let nested_weight = profile_low.weights.get("nested_locks").copied().unwrap_or(0.0);
    let short_weight = profile_low.weights.get("short_in_memory").copied().unwrap_or(0.0);

    assert!(
        lock_across_weight > 1.2,
        "expected lock_across_blocking to converge high positive, got {lock_across_weight}"
    );
    assert!(nested_weight > 1.0, "expected nested_locks to converge high positive, got {nested_weight}");
    assert!(short_weight < -0.5, "expected benign short_in_memory to converge negative, got {short_weight}");

    let high_penalty_config = TrainConfig { attention_cost_penalty: 2.0, ..low_penalty_config };
    let (profile_high, _) =
        train_profile("learned-high-penalty", ProfileKind::Objective, &examples, &high_penalty_config)?;

    let benign_frame = FeatureVector::from_json(r#"{"short_in_memory": 1, "sync_fields": 1, "blocking_locks": 1}"#)?;
    let hazard_frame = FeatureVector::from_json(r#"{"lock_across_blocking": 1, "nested_locks": 1}"#)?;

    assert!(
        profile_high.probability(&benign_frame) < profile_low.probability(&benign_frame),
        "higher attention_cost_penalty must suppress false-alarm probability further"
    );
    assert!(profile_high.score(&benign_frame) < 25);
    assert!(profile_high.score(&hazard_frame) > 85);

    let (deterministic_repeat, _) =
        train_profile("learned-low-penalty", ProfileKind::Objective, &examples, &low_penalty_config)?;
    assert_eq!(profile_low, deterministic_repeat);
    Ok(())
}

#[test]
fn online_rl_bandit_loop_suppresses_false_alarms_and_promotes_verified_fixes() {
    let mut profile = default_taste_strict_actor();
    profile.attention_cost_penalty = 0.8;

    let noisy_pattern = FeatureVector { sync_fields: 2, disjoint_clusters: 1, ..FeatureVector::default() };
    let initial_noisy_score = profile.score(&noisy_pattern);
    assert!(initial_noisy_score >= 60, "expected noisy pattern to start above threshold, got {initial_noisy_score}");

    let review_threshold = 40;
    for _ in 0..8 {
        update_from_outcome(&mut profile, &noisy_pattern, ReviewOutcome::DischargedFalseAlarm);
    }
    let suppressed_score = profile.score(&noisy_pattern);
    assert!(
        suppressed_score < review_threshold,
        "repeated false alarms should drive salience below {review_threshold}, got {suppressed_score}"
    );
    assert_eq!(profile.trained_examples, 8);

    let mut fresh_verified = AttentionProfile::new("bandit-verified", ProfileKind::Objective, 0.55);
    fresh_verified.bias = -1.5;
    let mut fresh_accepted = fresh_verified.clone();
    let mut fresh_ignored = fresh_verified.clone();

    let hazard = FeatureVector { lock_across_blocking: 1, nested_locks: 1, ..FeatureVector::default() };
    let starting_hazard_score = fresh_verified.score(&hazard);
    assert!(starting_hazard_score < 25);

    update_from_outcome(&mut fresh_verified, &hazard, ReviewOutcome::RefactoredAndVerified);
    update_from_outcome(&mut fresh_accepted, &hazard, ReviewOutcome::AcceptedRefactor);
    update_from_outcome(&mut fresh_ignored, &hazard, ReviewOutcome::BrokenOrIgnored);

    assert!(fresh_verified.logit(&hazard) > fresh_accepted.logit(&hazard));
    assert!(fresh_accepted.logit(&hazard) > fresh_ignored.logit(&hazard));

    for _ in 0..5 {
        update_from_outcome(&mut fresh_verified, &hazard, ReviewOutcome::RefactoredAndVerified);
    }
    assert!(
        fresh_verified.score(&hazard) >= 80,
        "verified fixes should raise hazard salience sharply, got {}",
        fresh_verified.score(&hazard)
    );
}

#[test]
fn profile_json_roundtrip_is_exact_and_deterministic() -> Result<(), ScorerError> {
    let objective = default_objective();
    let taste = default_taste_strict_actor();

    for feature in CANONICAL_FEATURES {
        assert!(objective.weights.contains_key(feature));
        assert!(taste.weights.contains_key(feature));
    }

    let serialized_objective = objective.to_json_pretty()?;
    let parsed_objective = AttentionProfile::from_json(&serialized_objective)?;
    assert_eq!(parsed_objective, objective);
    assert_eq!(parsed_objective.to_json_pretty()?, serialized_objective);

    let serialized_taste = taste.to_json_pretty()?;
    let parsed_taste = AttentionProfile::from_json(&serialized_taste)?;
    assert_eq!(parsed_taste, taste);

    let mut custom = objective;
    custom.bias = -1.375_123_456_789;
    custom.weights.insert("short_in_memory".to_owned(), -0.876_543_21);
    custom.trained_examples = 42;
    let custom_json = custom.to_json_pretty()?;
    let parsed_custom = AttentionProfile::from_json(&custom_json)?;
    assert_eq!(parsed_custom, custom);

    assert!(AttentionProfile::from_json(r#"{"name": "bad", "kind": "unknown"}"#).is_err());
    Ok(())
}

#[test]
fn diff_profiles_ranks_largest_divergences_and_explains_taste_gap() {
    let objective = default_objective();
    let taste = default_taste_strict_actor();
    let comparison = diff_profiles(&objective, &taste);

    assert_eq!(comparison.feature_diffs.len(), CANONICAL_FEATURES.len());
    for window in comparison.feature_diffs.windows(2) {
        assert!(window[0].abs_delta >= window[1].abs_delta);
    }

    let top_four: Vec<&str> = comparison.feature_diffs.iter().take(4).map(|item| item.feature.as_str()).collect();
    assert_eq!(top_four, vec!["bespoke_scheduler", "leaky_pub_sync", "disjoint_clusters", "thread_spawns",]);

    let lock_across_rank = comparison
        .feature_diffs
        .iter()
        .position(|item| item.feature == "lock_across_blocking")
        .expect("lock_across_blocking present in diff");
    assert!(
        lock_across_rank >= 7,
        "both profiles agree lock_across_blocking is critical; rank should be near bottom, got {lock_across_rank}"
    );

    let report = format_diff_report(&comparison);
    assert!(report.contains("objective (objective) vs taste-strict-actor (taste)"));
    assert!(report.contains("bespoke_scheduler"));
    assert!(report.contains("Shared high-priority signals"));
    assert!(report.contains("lock_across_blocking"));

    let mut relaxed = default_objective();
    relaxed.name = "tokio-relaxed".to_owned();
    relaxed.weights.insert("bespoke_scheduler".to_owned(), -0.60);
    let opposite_diff = diff_profiles(&relaxed, &taste);
    assert!(opposite_diff.feature_diffs[0].explanation.contains("opposite polarity"));
}

#[test]
fn cli_end_to_end_init_train_diff_and_score() -> Result<(), Box<dyn Error>> {
    let binary = env!("CARGO_BIN_EXE_sabi-scorer");
    let scratch_dir = env::temp_dir().join(format!("sabi-scorer-cli-test-{}", process::id()));
    let _ = fs::remove_dir_all(&scratch_dir);
    fs::create_dir_all(&scratch_dir)?;

    let init_output = Command::new(binary).args(["init-defaults", "--out-dir"]).arg(&scratch_dir).output()?;
    assert!(init_output.status.success(), "init-defaults failed: {}", String::from_utf8_lossy(&init_output.stderr));

    let objective_path = scratch_dir.join("objective.json");
    let taste_path = scratch_dir.join("taste-strict-actor.json");
    assert!(objective_path.exists());
    assert!(taste_path.exists());

    let diff_output = Command::new(binary).arg("diff").arg(&objective_path).arg(&taste_path).output()?;
    assert!(diff_output.status.success());
    let diff_stdout = String::from_utf8(diff_output.stdout)?;
    assert!(diff_stdout.contains("Profile Diff: objective (objective) vs taste-strict-actor (taste)"));
    assert!(diff_stdout.contains("bespoke_scheduler"));

    let score_output = Command::new(binary)
        .args(["score", "--profile"])
        .arg(&objective_path)
        .args(["--features", r#"{"lock_across_blocking": 1, "nested_locks": 1}"#])
        .output()?;
    assert!(score_output.status.success());
    let score_stdout = String::from_utf8(score_output.stdout)?;
    assert!(score_stdout.contains("Salience:"));
    assert!(score_stdout.contains("lock_across_blocking"));

    let train_jsonl = scratch_dir.join("examples.jsonl");
    fs::write(
        &train_jsonl,
        concat!(
            "{\"features\": {\"lock_across_blocking\": 1, \"nested_locks\": 1}, \"reward\": 1.0, \"label\": \"positive\"}\n",
            "{\"features\": {\"short_in_memory\": 2, \"sync_fields\": 1}, \"reward\": 1.0, \"label\": \"negative\"}\n"
        ),
    )?;
    let trained_path = scratch_dir.join("trained.json");
    let train_output = Command::new(binary)
        .args(["train", "--input"])
        .arg(&train_jsonl)
        .args(["--name", "cli-trained", "--kind", "objective", "--out"])
        .arg(&trained_path)
        .output()?;
    assert!(train_output.status.success(), "train failed: {}", String::from_utf8_lossy(&train_output.stderr));
    let trained_profile = AttentionProfile::from_json(&fs::read_to_string(&trained_path)?)?;
    assert_eq!(trained_profile.name, "cli-trained");
    assert_eq!(trained_profile.trained_examples, 2);

    let _ = fs::remove_dir_all(&scratch_dir);
    Ok(())
}
