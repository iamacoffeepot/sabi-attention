//! Integration tests for Step 1 of `sabi-attention` Alpha:
//! 4-scale `Present | Missing` schema, Option C Hybrid Dual-Head model, closed `sabi-cost`
//! proof gating, novelty detection, JSON serialization, and additive rename-safe delta tracking.

use std::collections::{BTreeMap, BTreeSet};

use sabi_attention::cost_bridge::CostEvidence;
use sabi_attention::delta::{SymbolSnapshot, TrajectoryVerdict, compute_delta};
use sabi_attention::dual_head::{
    DualHeadModel, ObjectiveHead, TasteHead, VerdictAction, WeightStats, default_objective_head,
    default_taste_embedded, default_taste_head,
};
use sabi_attention::schema::{FeatureBag, FeatureValue, SCHEMA_VERSION};

#[test]
fn objective_energy_is_strictly_invariant_under_function_split_and_merge() {
    let model = DualHeadModel::default();

    let mut combined = FeatureBag::new_zeroed_without_cost();
    combined.set_present("lock_across_blocking", 2);
    combined.set_present("panic_under_lock", 1);

    let mut helper_a = FeatureBag::new_zeroed_without_cost();
    helper_a.set_present("lock_across_blocking", 1);

    let mut helper_b = FeatureBag::new_zeroed_without_cost();
    helper_b.set_present("lock_across_blocking", 1);
    helper_b.set_present("panic_under_lock", 1);

    let energy_combined = model.objective.hazard_energy(&combined);
    let energy_split =
        model.objective.hazard_energy(&helper_a) + model.objective.hazard_energy(&helper_b);

    assert!((energy_combined - energy_split).abs() < 1e-9);
    assert!(energy_combined > 10.0);
}

#[test]
fn closed_sabi_cost_proof_discharges_quadratic_and_loop_under_lock_but_rejects_unproved() {
    let model = DualHeadModel::default();

    let mut ledger = CostEvidence::default();
    let raw_ledger = concat!(
        "sabi-cost-ledger v1\n",
        "crate\tdemo\n",
        "fn\tfast_filter\ttime=O_amortized(len(a) * log2(len(b)))\tspace=O(len(a))\tallocs=O(1)\talloc_bytes=O(len(a))\tstack=O(1)\tqualifier=amortized\tproof=static_mir:abcdef0123456789\tspan=src/lib.rs:10-20\n",
        "fn\tconditional_filter\ttime=O(len(a))\tspace=O(1)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:1111222233334444\tassumes=std::collections::HashSet::insert\tspan=src/lib.rs:30-40\n",
        "fn\tslow_filter\ttime=O(len(a) * len(b))\tspace=O(1)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:5555666677778888\tspan=src/lib.rs:50-60\n",
    );
    ledger.merge_ledger_text(raw_ledger).expect("parse ledger");

    let mut fast_bag = FeatureBag::new_zeroed_without_cost();
    fast_bag.set_present("quadratic_loop_op", 1);
    fast_bag.merge_cost_evidence(&ledger, "demo", "fast_filter");
    let fast_verdict = model.evaluate(&fast_bag, false);
    assert_eq!(fast_verdict.objective_score, 0);
    assert!((fast_verdict.objective_energy - 0.0).abs() < 1e-9);
    assert_eq!(fast_verdict.action, VerdictAction::Silent);

    let mut cond_bag = FeatureBag::new_zeroed_without_cost();
    cond_bag.set_present("quadratic_loop_op", 1);
    cond_bag.merge_cost_evidence(&ledger, "demo", "conditional_filter");
    let cond_verdict = model.evaluate(&cond_bag, false);
    assert_eq!(cond_verdict.action, VerdictAction::Block);
    assert!(cond_verdict.objective_energy > 0.0);

    let mut slow_bag = FeatureBag::new_zeroed_without_cost();
    slow_bag.set_present("quadratic_loop_op", 1);
    slow_bag.merge_cost_evidence(&ledger, "demo", "slow_filter");
    let slow_verdict = model.evaluate(&slow_bag, false);
    assert_eq!(slow_verdict.action, VerdictAction::Block);
}

#[test]
fn sparse_pairwise_taste_distinguishes_solo_mutex_from_core_context_interaction() {
    let model = DualHeadModel::default();

    let mut leaf_struct = FeatureBag::new_zeroed_without_cost();
    leaf_struct.set_present("sync_fields", 1);
    let leaf_verdict = model.evaluate(&leaf_struct, false);
    assert_eq!(leaf_verdict.action, VerdictAction::Silent);
    assert!(leaf_verdict.taste_score < 45);

    let mut core_hub = FeatureBag::new_zeroed_without_cost();
    core_hub.set_present("disjoint_clusters", 1);
    core_hub.set_present("fan_in", 25);
    let core_verdict = model.evaluate(&core_hub, false);
    assert_eq!(core_verdict.action, VerdictAction::Ask);
    assert!(core_verdict.taste_score >= 70);
    assert!(
        core_verdict
            .evidence
            .iter()
            .any(|attr| attr.is_interaction && attr.feature.contains("disjoint_clusters")),
        "expected pairwise interaction in top-3 evidence: {:?}",
        core_verdict.evidence
    );
}

#[test]
fn retroactive_axis_missing_is_masked_while_present_triggers_cold_start_novelty() {
    let model = DualHeadModel::default();

    let mut old_snapshot = FeatureBag::new_zeroed_without_cost();
    old_snapshot.set_missing("async_cancel_unsafe");
    let old_verdict = model.evaluate(&old_snapshot, false);
    assert!(old_verdict.novel_features.is_empty());
    assert_eq!(old_verdict.action, VerdictAction::Silent);

    let mut new_snapshot = FeatureBag::new_zeroed_without_cost();
    new_snapshot.set_present("async_cancel_unsafe", 1);
    let new_verdict = model.evaluate(&new_snapshot, false);
    assert_eq!(new_verdict.action, VerdictAction::Novel);
    assert_eq!(new_verdict.novel_features, vec!["async_cancel_unsafe".to_owned()]);
    assert!(new_verdict.confidence < old_verdict.confidence);
}

#[test]
fn json_round_trip_preserves_missing_values_interactions_and_legacy_v1_bags() {
    let mut bag = FeatureBag::new_zeroed_without_cost();
    bag.set_present("torn_take_replace_transition", 2);
    bag.set_missing("cost_time_class");
    let encoded = bag.to_json_string();
    let decoded = FeatureBag::from_json(&encoded).expect("decode v2 bag");
    assert_eq!(decoded.schema_version, SCHEMA_VERSION);
    assert_eq!(decoded.get("torn_take_replace_transition"), FeatureValue::Present(2));
    assert_eq!(decoded.get("cost_time_class"), FeatureValue::Missing);

    let legacy = FeatureBag::from_json("{\"sync_fields\": 1, \"fan_in\": 8}").expect("decode v1");
    assert_eq!(legacy.schema_version, 1);
    assert_eq!(legacy.get("sync_fields"), FeatureValue::Present(1));
    assert_eq!(legacy.get("torn_take_replace_transition"), FeatureValue::Missing);

    let obj = default_objective_head();
    let obj_decoded = ObjectiveHead::from_json(&obj.to_json_string()).expect("decode objective");
    assert_eq!(obj_decoded.name, obj.name);
    assert_eq!(obj_decoded.weights.len(), obj.weights.len());

    let taste = default_taste_head();
    let taste_decoded = TasteHead::from_json(&taste.to_json_string()).expect("decode taste");
    assert_eq!(taste_decoded.name, taste.name);
    assert!((taste_decoded.bias - taste.bias).abs() < 1e-5);
    assert_eq!(taste_decoded.interactions.len(), taste.interactions.len());

    let embedded = default_taste_embedded();
    let diff = taste.diff(&embedded);
    assert!(!diff.solo_changes.is_empty());
    assert!(!diff.pair_changes.is_empty());
    assert!(diff.format_report().contains("cost_allocs_class"));
}

#[test]
fn delta_engine_handles_renames_escalation_balloon_squeeze_oscillation_and_budgets() {
    let model = DualHeadModel::default();
    let empty_budgets = BTreeSet::new();

    let mut risky = FeatureBag::new_zeroed_without_cost();
    risky.set_present("disjoint_clusters", 1);
    risky.set_present("fan_in", 10);

    // 1. Submodule move (`turn::Asked -> turn::asked::Asked`) produces zero displacement.
    let before_move = vec![SymbolSnapshot {
        frame_id: "sync:turn::Asked".to_owned(),
        crate_name: "actor".to_owned(),
        symbol: "turn::Asked".to_owned(),
        features: risky.clone(),
    }];
    let after_move = vec![SymbolSnapshot {
        frame_id: "sync:turn::asked::Asked".to_owned(),
        crate_name: "actor".to_owned(),
        symbol: "turn::asked::Asked".to_owned(),
        features: risky.clone(),
    }];
    let move_delta = compute_delta(&model, &before_move, &after_move, &[], &empty_budgets);
    assert_eq!(move_delta.verdict, TrajectoryVerdict::Steady);
    assert!(move_delta.added_energy.abs() < 1e-9);
    assert!(move_delta.resolved_energy.abs() < 1e-9);

    // 2. Seam budget breach overrides cleanly to BudgetRegression.
    let mut breached = BTreeSet::new();
    breached.insert("sync:turn::asked::Asked".to_owned());
    let budget_delta = compute_delta(&model, &before_move, &after_move, &[], &breached);
    assert_eq!(budget_delta.verdict, TrajectoryVerdict::BudgetRegression);

    // 3. Introducing a new lock_across_blocking triggers ObjectiveEscalation.
    let mut escalated = risky.clone();
    escalated.set_present("lock_across_blocking", 1);
    let after_esc = vec![SymbolSnapshot {
        frame_id: "sync:turn::Asked".to_owned(),
        crate_name: "actor".to_owned(),
        symbol: "turn::Asked".to_owned(),
        features: escalated,
    }];
    let esc_delta = compute_delta(&model, &before_move, &after_esc, &[], &empty_budgets);
    assert_eq!(esc_delta.verdict, TrajectoryVerdict::ObjectiveEscalation);

    // 4. Resolving one taste smell while spawning 2.5x new taste debt triggers BalloonSqueeze.
    let mut big_taste_a = FeatureBag::new_zeroed_without_cost();
    big_taste_a.set_present("unbounded_collection", 2);
    big_taste_a.set_present("dual_index_struct", 2);
    let mut big_taste_b = FeatureBag::new_zeroed_without_cost();
    big_taste_b.set_present("shared_optional_state", 2);
    big_taste_b.set_present("leaky_pub_sync", 2);

    let after_balloon = vec![
        SymbolSnapshot {
            frame_id: "sync:turn::NewA".to_owned(),
            crate_name: "actor".to_owned(),
            symbol: "turn::NewA".to_owned(),
            features: big_taste_a,
        },
        SymbolSnapshot {
            frame_id: "sync:turn::NewB".to_owned(),
            crate_name: "actor".to_owned(),
            symbol: "turn::NewB".to_owned(),
            features: big_taste_b,
        },
    ];
    let balloon_delta = compute_delta(&model, &before_move, &after_balloon, &[], &empty_budgets);
    assert_eq!(balloon_delta.verdict, TrajectoryVerdict::BalloonSqueeze);
    assert!(balloon_delta.squeeze_ratio.unwrap_or(0.0) >= 1.5);

    // 5. Oscillation detection across checkpoint history (UP -> DOWN -> UP).
    let osc_delta =
        compute_delta(&model, &before_move, &after_move, &[12.0, 24.0, 1.0], &empty_budgets);
    assert_eq!(osc_delta.verdict, TrajectoryVerdict::Oscillating);

    // 6. Clean convergence when all hazards are removed.
    let mut custom_taste = default_taste_head();
    custom_taste.set_weight("sync_fields", WeightStats::from_sigma(0.2, 0.2, 50));
    let clean_model = DualHeadModel { objective: default_objective_head(), taste: custom_taste };
    let clean_bag = FeatureBag::from_counts(&BTreeMap::new(), false);
    let clean_after = vec![SymbolSnapshot {
        frame_id: "sync:turn::Asked".to_owned(),
        crate_name: "actor".to_owned(),
        symbol: "turn::Asked".to_owned(),
        features: clean_bag,
    }];
    let clean_delta = compute_delta(&clean_model, &before_move, &clean_after, &[], &empty_budgets);
    assert_eq!(clean_delta.verdict, TrajectoryVerdict::Clean);
}
