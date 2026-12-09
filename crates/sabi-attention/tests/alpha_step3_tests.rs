//! Integration tests for Step 3 of `sabi-attention` Alpha:
//! `.sabi-attention.toml` Seam Budgets, `telemetry.jsonl` feature health alarms,
//! `timeline` Attention-Over-Time sparklines & JSON export, and compact Attention Cards.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::process;

use sabi_attention::card::{CardItem, render_attention_card};
use sabi_attention::config::{AttentionConfig, SteeringCadence};
use sabi_attention::cost_bridge::CostEvidence;
use sabi_attention::delta::{SymbolSnapshot, TrajectoryVerdict, compute_delta};
use sabi_attention::dual_head::DualHeadModel;
use sabi_attention::json::parse_json;
use sabi_attention::schema::FeatureBag;
use sabi_attention::telemetry::{
    TelemetryEvent, TimelinePoint, append_telemetry_jsonl, diagnose_feature_health,
    load_telemetry_jsonl, render_timeline_ascii, sparkline, timeline_to_json,
};

#[test]
fn toml_config_parses_cadence_and_enforces_sabi_cost_seam_budgets() {
    let toml = r#"
[attention]
cadence = "per-compile"
max_cards = 3
novelty_slots = 1
taste_profile = "taste-embedded-v2"

[budgets."DeadlineQueue::*"]
max_time = "O(log N)"
require_closed = true

[budgets."*::hot_tick"]
max_time = "O(1)"
max_allocs = "O(0)"
require_closed = true
"#;
    let cfg = AttentionConfig::from_toml(toml).expect("parse toml");
    assert_eq!(cfg.cadence, SteeringCadence::PerCompile);
    assert_eq!(cfg.max_cards, 3);
    assert_eq!(cfg.novelty_slots, 1);
    assert_eq!(cfg.budgets.len(), 2);

    let mut cost = CostEvidence::default();
    let ledger = concat!(
        "sabi-cost-ledger v1\n",
        "crate\tembedded\n",
        "fn\tDeadlineQueue::schedule\ttime=O(log2(len(self.map)))\tspace=O(1)\tallocs=O(1)\talloc_bytes=O(1)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:1111222233334444\tspan=src/lib.rs:45-54\n",
        "fn\tDeadlineQueue::cancel\ttime=O(len(self.entries))\tspace=O(1)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:5555666677778888\tspan=src/lib.rs:56-63\n",
        "fn\tDeadlineQueue::pop_earliest\ttime=O(log2(len(self.map)))\tspace=O(1)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:9999aaaabbbbcccc\tassumes=BTreeMap::remove\tspan=src/lib.rs:65-73\n",
        "fn\tTimer::hot_tick\ttime=O(1)\tspace=O(1)\tallocs=O(1)\talloc_bytes=O(16)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:ddddeeeeffff0000\tspan=src/lib.rs:80-90\n",
    );
    cost.merge_ledger_text(ledger).expect("merge ledger");

    // Closed O(log N) passes cleanly.
    assert!(cfg.evaluate_seam_budgets("embedded", "DeadlineQueue::schedule", &cost).is_empty());

    // Naive O(N) fails max_time = O(log N).
    let cancel_breaches = cfg.evaluate_seam_budgets("embedded", "DeadlineQueue::cancel", &cost);
    assert_eq!(cancel_breaches.len(), 1);
    assert!(cancel_breaches[0].reason.contains("exceeds seam budget"));

    // Conditional assumes= fails require_closed = true.
    let pop_breaches = cfg.evaluate_seam_budgets("embedded", "DeadlineQueue::pop_earliest", &cost);
    assert_eq!(pop_breaches.len(), 1);
    assert!(pop_breaches[0].reason.contains("not closed"));

    // Allocating O(1) fails max_allocs = O(0).
    let tick_breaches = cfg.evaluate_seam_budgets("embedded", "Timer::hot_tick", &cost);
    assert_eq!(tick_breaches.len(), 1);
    assert!(tick_breaches[0].reason.contains("alloc bound"));
}

#[test]
fn telemetry_diagnoses_sick_thrashing_features_and_renders_timelines_with_spikes() {
    let tmp = std::env::temp_dir().join(format!(
        "sabi-attention-telemetry-test-{}.jsonl",
        process::id()
    ));
    let _ = fs::remove_file(&tmp);

    let events = vec![
        TelemetryEvent {
            run_id: "r1".to_owned(),
            feature: "noisy_rule".to_owned(),
            verdict: TrajectoryVerdict::BalloonSqueeze,
            resolved_cleanly: false,
            turns_to_clear: 4,
            human_reverted: true,
        },
        TelemetryEvent {
            run_id: "r2".to_owned(),
            feature: "noisy_rule".to_owned(),
            verdict: TrajectoryVerdict::Oscillating,
            resolved_cleanly: false,
            turns_to_clear: 5,
            human_reverted: false,
        },
        TelemetryEvent {
            run_id: "r3".to_owned(),
            feature: "noisy_rule".to_owned(),
            verdict: TrajectoryVerdict::BalloonSqueeze,
            resolved_cleanly: false,
            turns_to_clear: 3,
            human_reverted: true,
        },
        TelemetryEvent {
            run_id: "r4".to_owned(),
            feature: "lock_across_blocking".to_owned(),
            verdict: TrajectoryVerdict::Converging,
            resolved_cleanly: true,
            turns_to_clear: 1,
            human_reverted: false,
        },
        TelemetryEvent {
            run_id: "r5".to_owned(),
            feature: "lock_across_blocking".to_owned(),
            verdict: TrajectoryVerdict::Clean,
            resolved_cleanly: true,
            turns_to_clear: 1,
            human_reverted: false,
        },
        TelemetryEvent {
            run_id: "r6".to_owned(),
            feature: "lock_across_blocking".to_owned(),
            verdict: TrajectoryVerdict::Converging,
            resolved_cleanly: true,
            turns_to_clear: 2,
            human_reverted: false,
        },
    ];
    for ev in &events {
        append_telemetry_jsonl(&tmp, ev).expect("append telemetry");
    }
    let loaded = load_telemetry_jsonl(&tmp).expect("load telemetry");
    let _ = fs::remove_file(&tmp);
    assert_eq!(loaded.len(), events.len());

    let health = diagnose_feature_health(&loaded);
    assert_eq!(health[0].feature, "noisy_rule");
    assert!(health[0].sick_alarm);
    assert!(health[0].thrash_rate > 0.9);
    assert_eq!(health[1].feature, "lock_across_blocking");
    assert!(!health[1].sick_alarm);

    // Timeline ASCII + JSON spike check.
    assert_eq!(sparkline(&[0.0, 5.0, 10.0]).chars().count(), 3);
    let points = vec![
        TimelinePoint {
            label: "#980".to_owned(),
            objective_energy: 0.0,
            taste_energy: 14.0,
            open_cards: 1,
            verdict: TrajectoryVerdict::Steady,
            subsystem_energies: BTreeMap::from([
                ("demo-actor".to_owned(), 8.0),
                ("demo-substrate".to_owned(), 6.0),
            ]),
        },
        TimelinePoint {
            label: "#986".to_owned(),
            objective_energy: 0.0,
            taste_energy: 12.0,
            open_cards: 1,
            verdict: TrajectoryVerdict::Converging,
            subsystem_energies: BTreeMap::from([
                ("demo-actor".to_owned(), 7.0),
                ("demo-substrate".to_owned(), 5.0),
            ]),
        },
        TimelinePoint {
            label: "#991".to_owned(),
            objective_energy: 9.0,
            taste_energy: 28.0,
            open_cards: 3,
            verdict: TrajectoryVerdict::ObjectiveEscalation,
            subsystem_energies: BTreeMap::from([
                ("demo-actor".to_owned(), 32.0),
                ("demo-substrate".to_owned(), 5.0),
            ]),
        },
    ];
    let ascii = render_timeline_ascii("ExampleApp main", &points);
    assert!(ascii.contains("SPIKE at `#991`"));
    assert!(ascii.contains("demo-actor"));
    let json_text = timeline_to_json("ExampleApp main", &points);
    let parsed = parse_json(&json_text).expect("valid timeline json");
    assert_eq!(parsed.get("points").and_then(|v| v.as_array()).map(<[_]>::len), Some(3));
}

#[test]
fn attention_card_enforces_budget_priority_and_novelty_cap() {
    let model = DualHeadModel::default();
    let cfg = AttentionConfig { max_cards: 2, novelty_slots: 1, ..AttentionConfig::default() };

    let mut block_bag = FeatureBag::new_zeroed_without_cost();
    block_bag.set_present("lock_across_blocking", 1);

    let mut novel_a = FeatureBag::new_zeroed_without_cost();
    novel_a.set_present("brand_new_axis_a", 1);

    let mut novel_b = FeatureBag::new_zeroed_without_cost();
    novel_b.set_present("brand_new_axis_b", 1);

    let mut ask_bag = FeatureBag::new_zeroed_without_cost();
    ask_bag.set_present("disjoint_clusters", 1);
    ask_bag.set_present("fan_in", 30);

    let after = vec![
        SymbolSnapshot {
            frame_id: "sync:Vault".to_owned(),
            crate_name: "actor".to_owned(),
            symbol: "Vault::commit".to_owned(),
            features: block_bag.clone(),
        },
        SymbolSnapshot {
            frame_id: "sync:Hub".to_owned(),
            crate_name: "actor".to_owned(),
            symbol: "Hub::route".to_owned(),
            features: ask_bag.clone(),
        },
    ];
    let delta = compute_delta(&model, &[], &after, &[], &BTreeSet::new());

    let items = vec![
        CardItem {
            frame_id: "sync:Hub".to_owned(),
            symbol: "Hub::route".to_owned(),
            span: Some("src/hub.rs:10-40".to_owned()),
            verdict: model.evaluate(&ask_bag, false),
            budget_violations: Vec::new(),
            question: "Should disjoint clusters split into actors?".to_owned(),
        },
        CardItem {
            frame_id: "novel:A".to_owned(),
            symbol: "ProbeA".to_owned(),
            span: None,
            verdict: model.evaluate(&novel_a, false),
            budget_violations: Vec::new(),
            question: "New axis observed — label?".to_owned(),
        },
        CardItem {
            frame_id: "novel:B".to_owned(),
            symbol: "ProbeB".to_owned(),
            span: None,
            verdict: model.evaluate(&novel_b, false),
            budget_violations: Vec::new(),
            question: "New axis observed — label?".to_owned(),
        },
        CardItem {
            frame_id: "sync:Vault".to_owned(),
            symbol: "Vault::commit".to_owned(),
            span: Some("src/vault.rs:22-58".to_owned()),
            verdict: model.evaluate(&block_bag, false),
            budget_violations: Vec::new(),
            question: "Release lock before awaiting I/O?".to_owned(),
        },
    ];

    let rendered = render_attention_card(&delta, &[], &items, &cfg);
    assert!(rendered.contains("1. [BLOCK] `Vault::commit`"));
    assert!(rendered.contains("2. [NOVEL] `ProbeA`"));
    assert!(!rendered.contains("ProbeB"), "novelty_slots=1 must cap second novel card");
    assert!(rendered.contains("omitted by budget: 2"));
}
