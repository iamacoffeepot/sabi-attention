//! Integration tests for Step 2 of `sabi-attention` Alpha:
//! `verdicts.jsonl` persistence, continuous forward-return targets, bounded online `taste`
//! nudges, `Missing`-masked L1/L2 proximal batch re-fitting, pairwise discovery, and golden
//! bug regression gating.

use std::fs;
use std::process;

use sabi_attention::dual_head::{
    TasteHead, WeightStats, canonical_pair_key, default_objective_head, default_taste_head,
};
use sabi_attention::schema::{FeatureBag, FeatureValue};
use sabi_attention::verdicts::{
    BatchFitConfig, OnlineNudgeConfig, SourceAnchor, VerdictEntry, VerdictKind, VerdictSource,
    append_verdict_jsonl, apply_online_nudge, check_golden_regression, default_golden_suite,
    fit_taste_batch, gated_retrain_taste, load_verdicts_jsonl,
};

fn sample_anchor(symbol: &str) -> SourceAnchor {
    SourceAnchor {
        repo: "example_app".to_owned(),
        commit_sha: "abc1234567890".to_owned(),
        crate_name: "demo_actor".to_owned(),
        symbol: symbol.to_owned(),
        span: Some("src/vault.rs:10-42".to_owned()),
        extractor_version: "v2".to_owned(),
        cost_driver_digest: Some("92186bf2e7a7".to_owned()),
    }
}

#[test]
fn verdicts_jsonl_roundtrip_preserves_anchors_continuous_targets_and_missing_values() {
    let mut bag = FeatureBag::new_zeroed_without_cost();
    bag.set_present("torn_take_replace_transition", 1);
    bag.set_missing("cost_time_class");

    let entry = VerdictEntry {
        anchor: sample_anchor("StorageVault::commit"),
        kind: VerdictKind::Continuous,
        source: VerdictSource::ForwardReturn,
        target: 0.82,
        sample_weight: VerdictSource::ForwardReturn.default_weight(),
        note: "high forward SZZ return".to_owned(),
        timestamp_unix_secs: 1_765_200_000,
        features: bag,
    };

    let tmp_path = std::env::temp_dir().join(format!(
        "sabi-attention-verdicts-test-{}.jsonl",
        process::id()
    ));
    let _ = fs::remove_file(&tmp_path);
    append_verdict_jsonl(&tmp_path, &entry).expect("append verdict");
    let loaded = load_verdicts_jsonl(&tmp_path).expect("load verdicts");
    let _ = fs::remove_file(&tmp_path);

    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].anchor, entry.anchor);
    assert_eq!(loaded[0].source, VerdictSource::ForwardReturn);
    assert!((loaded[0].target - 0.82).abs() < 1e-5);
    assert_eq!(
        loaded[0].features.get("torn_take_replace_transition"),
        FeatureValue::Present(1)
    );
    assert_eq!(loaded[0].features.get("cost_time_class"), FeatureValue::Missing);
}

#[test]
fn online_nudge_shifts_taste_shrinks_sigma_and_skips_missing_axes() {
    let mut taste = default_taste_head();
    taste.set_weight("sync_fields", WeightStats::from_sigma(1.6, 1.0, 4));
    let before_w = taste.weights["sync_fields"].weight;
    let before_sigma = taste.weights["sync_fields"].sigma();

    let mut bag = FeatureBag::new_zeroed_without_cost();
    bag.set_present("sync_fields", 1);
    bag.set_missing("async_cancel_unsafe");

    let noise_verdict = VerdictEntry {
        anchor: sample_anchor("ConfigCell"),
        kind: VerdictKind::Noise,
        source: VerdictSource::Human,
        target: 0.0,
        sample_weight: 1.0,
        note: "tiny leaf struct".to_owned(),
        timestamp_unix_secs: 1,
        features: bag,
    };

    apply_online_nudge(&mut taste, &noise_verdict, OnlineNudgeConfig::default());

    let after = taste.weights["sync_fields"];
    assert!(after.weight < before_w, "noise verdict should nudge solo mutex weight down");
    assert!(after.sigma() < before_sigma, "uncertainty should shrink after observation");
    assert_eq!(after.seen_count, 5);
    assert!(
        !taste.weights.contains_key("async_cancel_unsafe"),
        "Missing axis must never be created or mutated by online nudge"
    );
}

#[test]
fn batch_l1_l2_fit_learns_pairwise_interaction_and_respects_missing_masking() {
    let template = TasteHead::new_cold_start("taste-test", 0.35);
    let mut verdicts = Vec::new();

    // Solo sync_fields -> Noise; solo mutation_across_await -> Noise; BOTH -> RealCatch!
    // Historical rows have `async_cancel_unsafe` set to Missing (never falsely 0!).
    for idx in 0..10 {
        let mut solo_sync = FeatureBag::new_zeroed_without_cost();
        solo_sync.set_present("sync_fields", 1);
        solo_sync.set_missing("async_cancel_unsafe");
        verdicts.push(VerdictEntry {
            anchor: sample_anchor(&format!("LeafSync{idx}")),
            kind: VerdictKind::Noise,
            source: VerdictSource::Human,
            target: 0.0,
            sample_weight: 1.0,
            note: String::new(),
            timestamp_unix_secs: idx,
            features: solo_sync,
        });

        let mut solo_await = FeatureBag::new_zeroed_without_cost();
        solo_await.set_present("mutation_across_await", 1);
        solo_await.set_missing("async_cancel_unsafe");
        verdicts.push(VerdictEntry {
            anchor: sample_anchor(&format!("LeafAwait{idx}")),
            kind: VerdictKind::Noise,
            source: VerdictSource::Human,
            target: 0.0,
            sample_weight: 1.0,
            note: String::new(),
            timestamp_unix_secs: idx,
            features: solo_await,
        });

        let mut both = FeatureBag::new_zeroed_without_cost();
        both.set_present("sync_fields", 1);
        both.set_present("mutation_across_await", 1);
        both.set_missing("async_cancel_unsafe");
        verdicts.push(VerdictEntry {
            anchor: sample_anchor(&format!("SharedAsync{idx}")),
            kind: VerdictKind::RealCatch,
            source: VerdictSource::Human,
            target: 1.0,
            sample_weight: 1.0,
            note: "shared mutex across await".to_owned(),
            timestamp_unix_secs: idx,
            features: both,
        });
    }

    // Add 8 new verdicts where retroactive axis `async_cancel_unsafe` IS Present(1) -> RealCatch.
    for idx in 0..8 {
        let mut cancel_bag = FeatureBag::new_zeroed_without_cost();
        cancel_bag.set_present("async_cancel_unsafe", 1);
        verdicts.push(VerdictEntry {
            anchor: sample_anchor(&format!("StreamBridge{idx}")),
            kind: VerdictKind::RealCatch,
            source: VerdictSource::Human,
            target: 1.0,
            sample_weight: 1.0,
            note: "cancel safety bug".to_owned(),
            timestamp_unix_secs: 100 + idx,
            features: cancel_bag,
        });
    }

    let (fitted, summary) =
        fit_taste_batch("taste-fitted", &template, &verdicts, BatchFitConfig::default());
    assert_eq!(summary.verdicts_used, 38);

    let pair_key = canonical_pair_key("sync_fields", "mutation_across_await").expect("pair key");
    let pair_stats = fitted
        .interactions
        .get(&pair_key)
        .expect("expected learned sync_fields * mutation_across_await interaction");
    assert!(pair_stats.weight > 1.0, "expected strong pairwise weight, got {}", pair_stats.weight);

    let cancel_stats = fitted.weights["async_cancel_unsafe"];
    assert_eq!(cancel_stats.seen_count, 8, "only the 8 Present rows should count toward seen_count");
    assert!(cancel_stats.weight > 0.8, "retroactive axis should calibrate cleanly from Present rows");
    assert!(cancel_stats.sigma() < 1.4, "retroactive axis uncertainty should drop below novelty threshold");

    // Verify clean scoring separation: solo sync_fields stays quiet, combo fires high!
    let mut probe_solo = FeatureBag::new_zeroed_without_cost();
    probe_solo.set_present("sync_fields", 1);
    let mut probe_combo = FeatureBag::new_zeroed_without_cost();
    probe_combo.set_present("sync_fields", 1);
    probe_combo.set_present("mutation_across_await", 1);
    assert!(fitted.evaluate(&probe_combo).score > fitted.evaluate(&probe_solo).score + 40);
}

#[test]
fn golden_regression_gate_passes_defaults_and_blocks_recalled_bug_drop_or_control_noise() {
    let objective = default_objective_head();
    let taste = default_taste_head();
    let suite = default_golden_suite();

    let pass_res = check_golden_regression(&objective, &taste, &suite);
    assert!(pass_res.passed, "default heads should pass golden gate: {:?}", pass_res.failures);
    assert!((pass_res.bug_recall - 1.0).abs() < 1e-9);
    assert!((pass_res.clean_quiet_rate - 1.0).abs() < 1e-9);

    // Intentionally sabotage taste on solo `sync_fields` -> golden clean control catches false alarm!
    let mut noisy_taste = taste.clone();
    noisy_taste.set_weight("sync_fields", WeightStats::from_sigma(3.5, 0.2, 50));
    let fail_control = check_golden_regression(&objective, &noisy_taste, &suite);
    assert!(!fail_control.passed);
    assert!(fail_control.failures.iter().any(|msg| msg.contains("leaf_solo_mutex_control")));

    // Intentionally sabotage objective floor on durability -> golden bug recall catches miss!
    let mut weak_obj = objective.clone();
    weak_obj.weights.insert("unsynced_disk_mutation".to_owned(), 0.0);
    let mut weak_taste = taste.clone();
    weak_taste.set_weight("unsynced_disk_mutation", WeightStats::from_sigma(0.0, 0.2, 50));
    let fail_bug = check_golden_regression(&weak_obj, &weak_taste, &suite);
    assert!(!fail_bug.passed);
    assert!(fail_bug.bug_recall < 1.0);

    // Gated retrain returns full diff + gate outcome cleanly.
    let (_cand, _sum, diff, _gate) =
        gated_retrain_taste(&objective, &taste, &[], BatchFitConfig::default(), &suite);
    assert!(diff.format_report().contains("Taste diff:"));
}
