//! Adversarial and statistical verification suite for the `sabi-attention` scoring model,
//! trainer, trajectory delta engine, card budgeter, and discharge ledger.

use std::collections::BTreeSet;

use sabi_attention::card::{CardItem, render_attention_card, select_budgeted_cards};
use sabi_attention::config::AttentionConfig;
use sabi_attention::delta::{SymbolSnapshot, TrajectoryVerdict, compute_delta};
use sabi_attention::dual_head::{
    DualHeadModel, TasteCalibrationState, VerdictAction, default_objective_head, default_taste_head, sigmoid,
};
use sabi_attention::fingerprint::compute_frame_fingerprint;
use sabi_attention::ledger::{DischargeEntry, Ledger, filter_report};
use sabi_attention::model::{
    AttentionFrame, AttentionReport, CompilerFact, FactCategory, FrameRole, ImpactCone, Obligation,
    ObligationKind, ObligationMode, Region, SourceSpan,
};
use sabi_attention::schema::{CANONICAL_SPECS, FeatureBag};
use sabi_attention::verdicts::{
    BatchFitConfig, OnlineNudgeConfig, SourceAnchor, VerdictEntry, VerdictKind, VerdictSource,
    apply_online_nudge, default_golden_suite, fit_taste_batch, gated_retrain_taste,
};

fn anchor(symbol: &str) -> SourceAnchor {
    SourceAnchor {
        repo: "verify-suite".to_owned(),
        commit_sha: "0000000000000001".to_owned(),
        crate_name: "verify_crate".to_owned(),
        symbol: symbol.to_owned(),
        span: Some("src/lib.rs:1-40".to_owned()),
        extractor_version: "v2".to_owned(),
        cost_driver_digest: None,
    }
}

fn roc_auc(scores_and_labels: &[(f64, bool)]) -> f64 {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for &(score, is_pos) in scores_and_labels {
        if is_pos {
            pos.push(score);
        } else {
            neg.push(score);
        }
    }
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / (pos.len() as f64 * neg.len() as f64)
}

#[test]
fn split_merge_energy_conservation_is_exact_across_five_helpers() {
    let model = DualHeadModel::default();

    let mut monolith = FeatureBag::new_zeroed_without_cost();
    monolith.set_present("lock_across_blocking", 3);
    monolith.set_present("unsynced_disk_mutation", 2);
    monolith.set_present("panic_under_lock", 2);
    monolith.set_present("lock_order_inversion", 1);

    let splits = [
        ("lock_across_blocking", 2),
        ("lock_across_blocking", 1),
        ("unsynced_disk_mutation", 2),
        ("panic_under_lock", 2),
        ("lock_order_inversion", 1),
    ];
    let split_energy: f64 = splits
        .iter()
        .map(|&(feat, count)| {
            let mut bag = FeatureBag::new_zeroed_without_cost();
            bag.set_present(feat, count);
            model.objective.hazard_energy(&bag)
        })
        .sum();

    let monolith_energy = model.objective.hazard_energy(&monolith);
    assert!(
        (monolith_energy - split_energy).abs() < 1e-9,
        "energy drift under 1->5 split: monolith={monolith_energy}, split={split_energy}"
    );
}

#[test]
fn missing_axes_cause_zero_score_drift_across_schema() {
    let model = DualHeadModel::default();

    let mut base = FeatureBag::new_zeroed_without_cost();
    base.set_present("unbounded_channel", 1);
    let base_eval = model.taste.evaluate(&base);

    let mut with_missing = base.clone();
    for spec in CANONICAL_SPECS {
        if spec.name != "unbounded_channel" {
            with_missing.set_missing(spec.name);
        }
    }
    let missing_eval = model.taste.evaluate(&with_missing);

    assert!(
        (base_eval.logit - missing_eval.logit).abs() < 1e-9,
        "Missing features caused logit drift: base={}, missing={}",
        base_eval.logit,
        missing_eval.logit
    );
    assert_eq!(base_eval.score, missing_eval.score);
}

#[test]
fn objective_head_is_immune_to_fifty_adversarial_false_alarm_verdicts() {
    let mut model = DualHeadModel::default();
    let mut hazard_bag = FeatureBag::new_zeroed_without_cost();
    hazard_bag.set_present("lock_order_inversion", 1);
    hazard_bag.set_present("unsynced_disk_mutation", 1);

    let before = model.evaluate(&hazard_bag, false);
    assert_eq!(before.action, VerdictAction::Block);

    for step in 0..50 {
        let poison = VerdictEntry {
            anchor: anchor(&format!("poison_{step}")),
            kind: VerdictKind::Noise,
            source: VerdictSource::Human,
            target: 0.0,
            sample_weight: 2.0,
            note: "adversarial attempt to silence hard MIR hazard".to_owned(),
            timestamp_unix_secs: 1_765_300_000 + step,
            features: hazard_bag.clone(),
        };
        apply_online_nudge(&mut model.taste, &poison, OnlineNudgeConfig::default());
    }

    let after = model.evaluate(&hazard_bag, false);
    assert!(
        (before.objective_energy - after.objective_energy).abs() < 1e-9,
        "Objective energy shifted under taste poisoning!"
    );
    assert_eq!(before.objective_score, after.objective_score);
    assert_eq!(
        after.action,
        VerdictAction::Block,
        "Objective safety floor failed to hold Block under 50 adversarial rejections!"
    );
}

#[test]
fn online_taste_rejection_converges_smoothly_and_stays_bounded() {
    let mut taste = default_taste_head();
    let mut bag = FeatureBag::new_zeroed_without_cost();
    bag.set_present("unbounded_channel", 1);

    let initial_eval = taste.evaluate(&bag);
    let initial_sigma = taste
        .weights
        .get("unbounded_channel")
        .map_or(1.0, |w| w.sigma());

    for click in 0..6 {
        let reject = VerdictEntry {
            anchor: anchor(&format!("reject_{click}")),
            kind: VerdictKind::Noise,
            source: VerdictSource::Human,
            target: 0.0,
            sample_weight: 1.0,
            note: "acceptable in this CLI crate".to_owned(),
            timestamp_unix_secs: 1_765_310_000 + click,
            features: bag.clone(),
        };
        apply_online_nudge(&mut taste, &reject, OnlineNudgeConfig::default());
    }

    let final_eval = taste.evaluate(&bag);
    let final_stats = taste
        .weights
        .get("unbounded_channel")
        .expect("weight present");

    eprintln!(
        "[ONLINE] unbounded_channel after 6 rejections: score {} -> {}, sigma {:.3} -> {:.3}",
        initial_eval.score, final_eval.score, initial_sigma, final_stats.sigma()
    );
    assert!(
        final_eval.score < initial_eval.score,
        "taste score failed to drop after 6 rejections: {} -> {}",
        initial_eval.score,
        final_eval.score
    );
    assert!(
        final_stats.sigma() < initial_sigma,
        "posterior sigma did not tighten with observations"
    );
    assert!(
        final_stats.weight.abs() <= OnlineNudgeConfig::default().max_abs_weight + 1e-9,
        "weight exceeded clamp bound"
    );
}

#[test]
fn five_fold_cv_generalizes_and_keeps_small_sample_sigma_honestly_wider() {
    let mut dataset = Vec::new();
    for i in 0..60usize {
        let mut bag = FeatureBag::new_zeroed_without_cost();
        let is_positive = i % 2 == 0;
        if is_positive {
            bag.set_present("mutex_option_state", 1);
            bag.set_present("torn_take_replace_transition", 1);
            if i % 4 == 0 {
                bag.set_present("high_fan_coupling", 1);
            }
        } else {
            if i % 3 == 0 {
                bag.set_present("mutex_option_state", 1);
            }
            bag.set_present("oversized_layout", 1);
        }
        // Inject 10% realistic label noise to test robustness without overfitting.
        let noisy_pos = if i % 10 == 9 { !is_positive } else { is_positive };
        dataset.push(VerdictEntry {
            anchor: anchor(&format!("sample_{i}")),
            kind: if noisy_pos { VerdictKind::RealCatch } else { VerdictKind::Noise },
            source: VerdictSource::Human,
            target: if noisy_pos { 1.0 } else { 0.0 },
            sample_weight: 1.0,
            note: "cv sample".to_owned(),
            timestamp_unix_secs: 1_765_320_000 + i as u64,
            features: bag,
        });
    }

    let mut oof_preds = Vec::new();
    let mut brier_sum = 0.0;
    for fold in 0..5 {
        let train: Vec<VerdictEntry> = dataset
            .iter()
            .enumerate()
            .filter(|(idx, _)| idx % 5 != fold)
            .map(|(_, v)| v.clone())
            .collect();
        let val: Vec<&VerdictEntry> = dataset
            .iter()
            .enumerate()
            .filter(|(idx, _)| idx % 5 == fold)
            .map(|(_, v)| v)
            .collect();

        let (fitted, _) = fit_taste_batch("cv", &default_taste_head(), &train, BatchFitConfig::default());
        for entry in val {
            let prob = sigmoid(fitted.evaluate(&entry.features).logit);
            let label = entry.target > 0.5;
            oof_preds.push((prob, label));
            let y = if label { 1.0 } else { 0.0 };
            brier_sum += (prob - y).powi(2);
        }
    }

    let auc = roc_auc(&oof_preds);
    let brier = brier_sum / oof_preds.len() as f64;
    eprintln!(
        "[CV] 5-fold out-of-sample (N=60, 10% label noise): ROC-AUC={auc:.3}, Brier={brier:.3}"
    );
    assert!(auc >= 0.83, "out-of-sample ROC-AUC too low (Bayes ceiling=0.833): {auc:.3}");
    assert!(brier <= 0.22, "out-of-sample Brier score too poor: {brier:.3}");

    // Uncertainty honesty: N=6 must have strictly wider posterior sigma than N=60.
    let (small_fit, _) = fit_taste_batch("small", &default_taste_head(), &dataset[..6], BatchFitConfig::default());
    let (large_fit, _) = fit_taste_batch("large", &default_taste_head(), &dataset, BatchFitConfig::default());
    let sigma_small = small_fit
        .weights
        .get("torn_take_replace_transition")
        .map_or(1.0, |w| w.sigma());
    let sigma_large = large_fit
        .weights
        .get("torn_take_replace_transition")
        .map_or(1.0, |w| w.sigma());
    eprintln!(
        "[UNCERTAINTY] sigma(N=6)={sigma_small:.3} vs sigma(N=60)={sigma_large:.3}"
    );
    assert!(
        sigma_small > sigma_large,
        "model overconfident on small sample: sigma(N=6)={sigma_small:.3} <= sigma(N=60)={sigma_large:.3}"
    );
}

#[test]
fn goodhart_gaming_resistance_battery() {
    let model = DualHeadModel::default();

    // Attack 1: Balloon-squeeze (fix pure taste debt in fn_a, leak >=1.5x pure taste debt into fn_b + fn_c).
    let mut b1 = FeatureBag::new_zeroed_without_cost();
    b1.set_present("high_fan_coupling", 3);
    b1.set_present("leaky_pub_sync", 2);
    let mut b2 = FeatureBag::new_zeroed_without_cost();
    b2.set_present("high_fan_coupling", 3);
    b2.set_present("leaky_pub_sync", 2);
    b2.set_present("disjoint_clusters", 2);
    let mut b3 = FeatureBag::new_zeroed_without_cost();
    b3.set_present("high_fan_coupling", 3);
    b3.set_present("leaky_pub_sync", 2);
    b3.set_present("disjoint_clusters", 2);

    let before_balloon = vec![SymbolSnapshot {
        frame_id: "channel:fn_a".to_owned(),
        crate_name: "demo".to_owned(),
        symbol: "mod_a::fn_a".to_owned(),
        features: b1,
    }];
    let after_balloon = vec![
        SymbolSnapshot {
            frame_id: "channel:fn_b".to_owned(),
            crate_name: "demo".to_owned(),
            symbol: "mod_b::fn_b".to_owned(),
            features: b2,
        },
        SymbolSnapshot {
            frame_id: "macro:fn_c".to_owned(),
            crate_name: "demo".to_owned(),
            symbol: "mod_c::fn_c".to_owned(),
            features: b3,
        },
    ];
    let delta_balloon = compute_delta(
        &model,
        &before_balloon,
        &after_balloon,
        &[],
        &BTreeSet::new(),
    );
    assert_eq!(delta_balloon.verdict, TrajectoryVerdict::BalloonSqueeze);

    // Attack 2: Submodule move/rename invariance (like ExampleApp e4ec6fa2 splitting turn/mod.rs).
    let mut sym_bag = FeatureBag::new_zeroed_without_cost();
    sym_bag.set_present("high_fan_coupling", 1);
    let before_move = vec![
        SymbolSnapshot {
            frame_id: "arch:turn::Asked".to_owned(),
            crate_name: "demo_actor".to_owned(),
            symbol: "turn::Asked".to_owned(),
            features: sym_bag.clone(),
        },
        SymbolSnapshot {
            frame_id: "arch:turn::Ending".to_owned(),
            crate_name: "demo_actor".to_owned(),
            symbol: "turn::Ending".to_owned(),
            features: sym_bag.clone(),
        },
    ];
    let after_move = vec![
        SymbolSnapshot {
            frame_id: "arch:turn::asked::Asked".to_owned(),
            crate_name: "demo_actor".to_owned(),
            symbol: "turn::asked::Asked".to_owned(),
            features: sym_bag.clone(),
        },
        SymbolSnapshot {
            frame_id: "arch:turn::ending::Ending".to_owned(),
            crate_name: "demo_actor".to_owned(),
            symbol: "turn::ending::Ending".to_owned(),
            features: sym_bag,
        },
    ];
    let delta_move = compute_delta(&model, &before_move, &after_move, &[], &BTreeSet::new());
    assert_eq!(delta_move.verdict, TrajectoryVerdict::Steady);
    assert!(delta_move.added_energy < 1e-9);

    // Attack 3: Noise-dilution flooding (12 soft frames cannot push 1 Block bug out of top=3).
    let mut items = Vec::new();
    for i in 0..12 {
        let mut soft = FeatureBag::new_zeroed_without_cost();
        soft.set_present("unbounded_channel", 1);
        items.push(CardItem {
            frame_id: format!("channel:noise_{i}"),
            symbol: format!("noise_{i}"),
            span: None,
            verdict: model.evaluate(&soft, false),
            budget_violations: Vec::new(),
            question: "noise?".to_owned(),
        });
    }
    let mut hard = FeatureBag::new_zeroed_without_cost();
    hard.set_present("lock_order_inversion", 1);
    items.push(CardItem {
        frame_id: "deadlock:Accounts".to_owned(),
        symbol: "Accounts".to_owned(),
        span: None,
        verdict: model.evaluate(&hard, false),
        budget_violations: Vec::new(),
        question: "real deadlock?".to_owned(),
    });

    let cfg = AttentionConfig::default();
    let (chosen, _omitted) = select_budgeted_cards(&items, &cfg);
    assert_eq!(chosen[0].frame_id, "deadlock:Accounts");

    // Attack 4: Semantic mutation after discharge must invalidate fingerprint and reopen frame.
    let mut frame = AttentionFrame {
        frame_id: "disk:store::launch".to_owned(),
        axis: "durability.unsynced_disk".to_owned(),
        kind: ObligationKind::Concern,
        salience: 84,
        summary: "unsynced rename".to_owned(),
        regions: vec![Region {
            symbol: "store::disk::launch".to_owned(),
            ty: "fn".to_owned(),
            span: SourceSpan {
                file: "src/store/disk.rs".to_owned(),
                start_line: 300,
                start_column: 1,
                end_line: 315,
                end_column: 1,
            },
        }],
        compiler_facts: vec![CompilerFact {
            category: FactCategory::UnsyncedDiskMutation,
            detail: "rename without sync_all in running/".to_owned(),
            span: None,
        }],
        impact_cone: ImpactCone::default(),
        obligation: Obligation {
            mode: ObligationMode::JustifyOrRedesign,
            questions: vec!["Is durability required?".to_owned()],
        },
        features: std::collections::BTreeMap::new(),
        fingerprint: String::new(),
    };
    frame.fingerprint = compute_frame_fingerprint(&frame);

    let report = AttentionReport {
        crate_name: "demo_store_host".to_owned(),
        analyzed_adts: 1,
        analyzed_bodies: 1,
        frames: vec![frame.clone()],
    };
    let mut ledger = Ledger::default();
    ledger.record(DischargeEntry {
        frame_id: frame.frame_id.clone(),
        fingerprint: frame.fingerprint.clone(),
        reason: "ephemeral running/ dir wiped on startup".to_owned(),
    });
    assert!(filter_report(&report, &ledger, 5, 1).open.is_empty());

    // Mutate MIR facts (now also acquires a second rename into persistent entries/).
    let mut mutated = frame;
    mutated.compiler_facts.push(CompilerFact {
        category: FactCategory::UnsyncedDiskMutation,
        detail: "second rename into persistent entries/".to_owned(),
        span: None,
    });
    mutated.fingerprint = compute_frame_fingerprint(&mutated);
    let mutated_report = AttentionReport {
        frames: vec![mutated],
        ..report
    };
    let reopened = filter_report(&mutated_report, &ledger, 5, 1);
    assert_eq!(reopened.reopened_count, 1);
    assert_eq!(
        reopened.open[0].reopened_from_reason.as_deref(),
        Some("ephemeral running/ dir wiped on startup")
    );
}

#[test]
fn golden_regression_gate_blocks_corrupted_retrain_batch() {
    let objective = default_objective_head();
    let baseline_taste = default_taste_head();
    let golden = default_golden_suite();

    let mut poisoned = Vec::new();
    for i in 0..40 {
        let mut clean = FeatureBag::new_zeroed_without_cost();
        clean.set_present("high_fan_coupling", 0);
        poisoned.push(VerdictEntry {
            anchor: anchor(&format!("poison_control_{i}")),
            kind: VerdictKind::RealCatch,
            source: VerdictSource::Human,
            target: 1.0,
            sample_weight: 2.0,
            note: "poisoned clean control".to_owned(),
            timestamp_unix_secs: 1_765_330_000 + i,
            features: clean,
        });
    }

    let (_candidate, _summary, _diff, gate) = gated_retrain_taste(
        &objective,
        &baseline_taste,
        &poisoned,
        BatchFitConfig::default(),
        &golden,
    );
    eprintln!(
        "[GOLDEN GATE] poisoned batch: passed={}, recall={:.2}, clean_quiet={:.2}, failures={:?}",
        gate.passed, gate.bug_recall, gate.clean_quiet_rate, gate.failures
    );
    assert!(
        !gate.passed,
        "golden regression gate failed to block poisoned clean-control false-alarm batch!"
    );
}

#[test]
fn cold_start_taste_cards_report_uncalibrated_instead_of_fake_confidence() {
    let mut model = DualHeadModel::default();
    let mut bag = FeatureBag::new_zeroed_without_cost();
    bag.set_present("high_fan_coupling", 2);
    bag.set_present("leaky_pub_sync", 2);

    let cold_verdict = model.evaluate(&bag, false);
    assert_eq!(cold_verdict.taste_calibration, TasteCalibrationState::ColdStart);
    assert_ne!(cold_verdict.action, VerdictAction::Block);

    let delta = compute_delta(&model, &[], &[], &[], &BTreeSet::new());
    let cold_item = CardItem {
        frame_id: "channel:demo".to_owned(),
        symbol: "demo::bus".to_owned(),
        span: Some("src/lib.rs:10".to_owned()),
        verdict: cold_verdict,
        budget_violations: Vec::new(),
        question: "Bound channel?".to_owned(),
    };
    let rendered_cold = render_attention_card(&delta, &[], &[cold_item], &AttentionConfig::default());
    assert!(
        rendered_cold.contains("uncalibrated(n=0,advisory)") && !rendered_cold.contains("conf="),
        "cold-start card leaked uncalibrated confidence percentage: {rendered_cold}"
    );

    model.taste.trained_examples = 60;
    let cal_verdict = model.evaluate(&bag, false);
    assert_eq!(cal_verdict.taste_calibration, TasteCalibrationState::Calibrated);
    let cal_item = CardItem {
        frame_id: "channel:demo".to_owned(),
        symbol: "demo::bus".to_owned(),
        span: Some("src/lib.rs:10".to_owned()),
        verdict: cal_verdict,
        budget_violations: Vec::new(),
        question: "Bound channel?".to_owned(),
    };
    let rendered_cal = render_attention_card(&delta, &[], &[cal_item], &AttentionConfig::default());
    assert!(
        rendered_cal.contains("conf=") && rendered_cal.contains("(n=60)"),
        "calibrated card did not show confidence and verdict count: {rendered_cal}"
    );
}

#[test]
fn frame_role_separates_actionable_defects_from_review_hotspots() {
    let base = AttentionFrame {
        frame_id: "sample".to_owned(),
        axis: "safety".to_owned(),
        kind: ObligationKind::Concern,
        salience: 85,
        summary: "sample".to_owned(),
        regions: Vec::new(),
        compiler_facts: Vec::new(),
        impact_cone: ImpactCone::default(),
        obligation: Obligation {
            mode: ObligationMode::JustifyOrRedesign,
            questions: Vec::new(),
        },
        features: std::collections::BTreeMap::new(),
        fingerprint: String::new(),
    };

    let mut unsafe_hotspot = base.clone();
    unsafe_hotspot.compiler_facts.push(CompilerFact {
        category: FactCategory::UnsafeBoundary,
        detail: "Stack::dup uses unsafe".to_owned(),
        span: None,
    });
    assert_eq!(unsafe_hotspot.role(), FrameRole::Hotspot);

    let mut clean_sync_hotspot = base.clone();
    clean_sync_hotspot.compiler_facts.push(CompilerFact {
        category: FactCategory::CoupledSyncFields,
        detail: "ShardedImpl holds 5 sync fields".to_owned(),
        span: None,
    });
    assert_eq!(clean_sync_hotspot.role(), FrameRole::Hotspot);

    let mut deadlock_defect = base.clone();
    deadlock_defect.compiler_facts.push(CompilerFact {
        category: FactCategory::LockOrderInversion,
        detail: "AB-BA inversion".to_owned(),
        span: None,
    });
    assert_eq!(deadlock_defect.role(), FrameRole::Defect);

    let mut disk_defect = base;
    disk_defect.compiler_facts.push(CompilerFact {
        category: FactCategory::UnsyncedDiskMutation,
        detail: "rename without sync_dir".to_owned(),
        span: None,
    });
    assert_eq!(disk_defect.role(), FrameRole::Defect);
}
