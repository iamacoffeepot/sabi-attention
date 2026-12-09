//! AgentHost `hooks.json` protocol adapter supporting both mid-session and stop-time steering.

use std::path::Path;

use crate::json::{JsonValue, parse_json, write_json_string};
use crate::ledger::FilterOutcome;
use crate::model::FrameRole;
use crate::prompt::render_prompt;

/// Lifecycle point where attention feedback is injected into the agent loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookMode {
    /// Mid-session steering (`PostInvocation`): injects a system message right after tool calls complete.
    PostInvocation,
    /// AgentHost end-of-turn steering (`Stop`): blocks normal completion and re-enters the loop with open frames.
    Stop,
    /// Claude Code `Stop` hook: emits `{"decision": "block", "reason": ...}` guarded by `stop_hook_active`.
    ClaudeCodeStop,
}

impl HookMode {
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "post-invocation" | "mid" => Some(Self::PostInvocation),
            "stop" | "end" => Some(Self::Stop),
            "claude-stop" | "claude-code-stop" => Some(Self::ClaudeCodeStop),
            _ => None,
        }
    }
}

/// Evaluates an AgentHost or Claude Code hook invocation and produces the exact JSON payload expected on stdout.
pub fn evaluate_hook(
    mode: HookMode,
    stdin_json: &str,
    outcome: &FilterOutcome,
    source_root: Option<&Path>,
) -> Result<String, String> {
    let payload = if stdin_json.trim().is_empty() {
        JsonValue::Object(std::collections::BTreeMap::new())
    } else {
        parse_json(stdin_json)?
    };

    if outcome.open.is_empty() {
        return Ok(match mode {
            HookMode::PostInvocation => "{\n  \"injectSteps\": []\n}\n".to_owned(),
            HookMode::Stop => "{\n  \"decision\": \"allow\"\n}\n".to_owned(),
            HookMode::ClaudeCodeStop => "{}\n".to_owned(),
        });
    }

    match mode {
        HookMode::PostInvocation => {
            let message = render_prompt(outcome, source_root);
            let mut out = String::from(
                "{\n  \"injectSteps\": [\n    {\n      \"systemMessage\": {\n        \"systemMessage\": ",
            );
            write_json_string(&mut out, &message);
            out.push_str("\n      }\n    }\n  ]\n}\n");
            Ok(out)
        }
        HookMode::Stop => {
            let continuation_active = payload
                .get("continuationActive")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let termination_reason = payload
                .get("terminationReason")
                .and_then(JsonValue::as_str)
                .unwrap_or("NO_TOOL_CALL");
            let has_blocking_defect = outcome
                .open
                .iter()
                .any(|entry| entry.frame.role() == FrameRole::Defect);

            if continuation_active || termination_reason != "NO_TOOL_CALL" || !has_blocking_defect {
                return Ok("{\n  \"decision\": \"allow\"\n}\n".to_owned());
            }

            let reason = render_prompt(outcome, source_root);
            let mut out = String::from("{\n  \"decision\": \"continue\",\n  \"reason\": ");
            write_json_string(&mut out, &reason);
            out.push_str("\n}\n");
            Ok(out)
        }
        HookMode::ClaudeCodeStop => {
            let stop_hook_active = payload
                .get("stop_hook_active")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let has_blocking_defect = outcome
                .open
                .iter()
                .any(|entry| entry.frame.role() == FrameRole::Defect);
            if stop_hook_active || !has_blocking_defect {
                return Ok("{}\n".to_owned());
            }

            let reason = render_prompt(outcome, source_root);
            let mut out = String::from("{\n  \"decision\": \"block\",\n  \"reason\": ");
            write_json_string(&mut out, &reason);
            out.push_str("\n}\n");
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::fingerprint::compute_frame_fingerprint;
    use crate::json::{report_from_json, report_to_json};
    use crate::ledger::{DischargeEntry, Ledger, filter_report};
    use crate::model::{
        AttentionFrame, AttentionReport, CompilerFact, ConeSymbol, FactCategory, ImpactCone, Obligation,
        ObligationKind, ObligationMode, Region, SourceSpan,
    };

    fn sample_report() -> AttentionReport {
        let mut features = BTreeMap::new();
        features.insert("sync_fields".to_owned(), 2);
        features.insert("blocking_locks".to_owned(), 2);
        features.insert("lock_across_blocking".to_owned(), 1);
        features.insert("loop_under_lock".to_owned(), 1);

        let mut frame = AttentionFrame {
            frame_id: "sync:Ledger".to_owned(),
            axis: "concurrency.shared_mutability".to_owned(),
            kind: ObligationKind::Concern,
            salience: 92,
            summary: "Ledger holds 2 lock fields; writer holds MutexGuard across external calls.".to_owned(),
            regions: vec![Region {
                symbol: "Ledger::writer".to_owned(),
                ty: "Mutex<Connection>".to_owned(),
                span: SourceSpan {
                    file: "src/ledger.rs".to_owned(),
                    start_line: 14,
                    start_column: 5,
                    end_line: 14,
                    end_column: 30,
                },
            }],
            compiler_facts: vec![CompilerFact {
                category: FactCategory::LockAcrossBlockingOrExternal,
                detail: "Ledger::append holds MutexGuard across Connection::commit".to_owned(),
                span: None,
            }],
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: "Ledger::append".to_owned(), span: None }],
                callers: vec![ConeSymbol { name: "dispatch".to_owned(), span: None }],
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec!["Why is writer behind a Mutex instead of single-owner state?".to_owned()],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 2,
            frames: vec![frame],
        }
    }

    #[test]
    fn json_roundtrip_and_ledger_reopen_work() {
        let report = sample_report();
        let encoded = report_to_json(&report);
        let decoded = report_from_json(&encoded).expect("roundtrip report");
        assert_eq!(report, decoded);

        let mut ledger = Ledger::default();
        ledger.record(DischargeEntry {
            frame_id: "sync:Ledger".to_owned(),
            fingerprint: report.frames[0].fingerprint.clone(),
            reason: "verified".to_owned(),
        });
        let filtered = filter_report(&report, &ledger, 5, 1);
        assert!(filtered.open.is_empty());
        assert_eq!(filtered.discharged_valid, 1);

        let mut mutated = report.clone();
        mutated.frames[0].compiler_facts.push(CompilerFact {
            category: FactCategory::NestedLock,
            detail: "acquires readers while holding writer".to_owned(),
            span: None,
        });
        mutated.frames[0].fingerprint = compute_frame_fingerprint(&mutated.frames[0]);
        let reopened = filter_report(&mutated, &ledger, 5, 1);
        assert_eq!(reopened.open.len(), 1);
        assert_eq!(reopened.reopened_count, 1);
        assert_eq!(reopened.open[0].reopened_from_reason.as_deref(), Some("verified"));
    }

    #[test]
    fn legacy_json_without_features_defaults_to_empty_map() {
        let legacy = r#"{
  "crate_name": "legacy",
  "analyzed_adts": 1,
  "analyzed_bodies": 1,
  "frames": [
    {
      "frame_id": "sync:Legacy",
      "axis": "concurrency.shared_mutability",
      "kind": "taste",
      "salience": 50,
      "summary": "Legacy frame.",
      "regions": [],
      "compiler_facts": [],
      "impact_cone": {"methods": [], "callers": []},
      "obligation": {"mode": "justify_or_alternatives", "questions": []},
      "fingerprint": "00000000000000000000000000000000"
    }
  ]
}"#;
        let parsed = report_from_json(legacy).expect("legacy json without features should parse");
        assert_eq!(parsed.frames.len(), 1);
        assert!(parsed.frames[0].features.is_empty());
    }

    #[test]
    fn all_multiscale_fact_categories_roundtrip() {
        let categories = [
            FactCategory::LoopUnderLock,
            FactCategory::AllocUnderLock,
            FactCategory::DisjointFieldClusters,
            FactCategory::LeakyPubSyncField,
            FactCategory::CyclicDependency,
            FactCategory::HighFanCoupling,
            FactCategory::AsyncSyncBridge,
            FactCategory::PtrIdentityComparison,
            FactCategory::PanicUnderLock,
            FactCategory::UnboundedCollection,
            FactCategory::UnboundedIoWait,
            FactCategory::DropHazard,
            FactCategory::IgnoredIoResult,
            FactCategory::QuadraticLoopOp,
            FactCategory::UnsafeBoundary,
            FactCategory::MutationAcrossAwait,
            FactCategory::LockOrderInversion,
            FactCategory::UnboundedChannel,
            FactCategory::UnsyncedDiskMutation,
            FactCategory::OversizedLayout,
        ];
        for category in categories {
            assert_eq!(FactCategory::parse(category.as_str()), Some(category));
        }
    }

    #[test]
    fn stop_hook_respects_continuation_active() {
        let report = sample_report();
        let outcome = filter_report(&report, &Ledger::default(), 5, 1);

        let first = evaluate_hook(
            HookMode::Stop,
            r#"{"terminationReason":"NO_TOOL_CALL","continuationActive":false}"#,
            &outcome,
            None,
        )
        .expect("stop hook output");
        let parsed = parse_json(&first).expect("valid stop hook json");
        assert_eq!(parsed.get("decision").and_then(JsonValue::as_str), Some("continue"));

        let second = evaluate_hook(
            HookMode::Stop,
            r#"{"terminationReason":"NO_TOOL_CALL","continuationActive":true}"#,
            &outcome,
            None,
        )
        .expect("second stop hook output");
        let parsed_second = parse_json(&second).expect("valid second json");
        assert_eq!(parsed_second.get("decision").and_then(JsonValue::as_str), Some("allow"));
    }

    #[test]
    fn claude_code_stop_hook_respects_stop_hook_active() {
        assert_eq!(HookMode::parse("claude-stop"), Some(HookMode::ClaudeCodeStop));
        assert_eq!(HookMode::parse("claude-code-stop"), Some(HookMode::ClaudeCodeStop));

        let report = sample_report();
        let outcome = filter_report(&report, &Ledger::default(), 5, 1);

        let blocked = evaluate_hook(
            HookMode::ClaudeCodeStop,
            r#"{"stop_hook_active":false}"#,
            &outcome,
            None,
        )
        .expect("claude stop hook block output");
        let parsed = parse_json(&blocked).expect("valid claude stop json");
        assert_eq!(parsed.get("decision").and_then(JsonValue::as_str), Some("block"));
        assert!(parsed.get("reason").and_then(JsonValue::as_str).is_some_and(|r| r.contains("sync:Ledger")));

        let guarded = evaluate_hook(
            HookMode::ClaudeCodeStop,
            r#"{"stop_hook_active":true}"#,
            &outcome,
            None,
        )
        .expect("claude stop hook guarded output");
        assert_eq!(guarded.trim(), "{}");

        let mut ledger = Ledger::default();
        ledger.record(DischargeEntry {
            frame_id: "sync:Ledger".to_owned(),
            fingerprint: report.frames[0].fingerprint.clone(),
            reason: "verified".to_owned(),
        });
        let clean = filter_report(&report, &ledger, 5, 1);
        let allowed = evaluate_hook(
            HookMode::ClaudeCodeStop,
            r#"{"stop_hook_active":false}"#,
            &clean,
            None,
        )
        .expect("claude stop hook clean output");
        assert_eq!(allowed.trim(), "{}");
    }

    #[test]
    fn stop_hooks_allow_completion_when_only_hotspot_frames_are_open() {
        let mut hotspot_report = sample_report();
        hotspot_report.frames[0].frame_id = "unsafe:Stack::dup".to_owned();
        hotspot_report.frames[0].compiler_facts = vec![CompilerFact {
            category: FactCategory::UnsafeBoundary,
            detail: "`Stack::dup` contains a user-written `unsafe { ... }` block.".to_owned(),
            span: None,
        }];
        hotspot_report.frames[0].features.clear();
        hotspot_report.frames[0].features.insert("unsafe_boundary".to_owned(), 1);
        hotspot_report.frames[0].fingerprint = compute_frame_fingerprint(&hotspot_report.frames[0]);
        assert_eq!(hotspot_report.frames[0].role(), FrameRole::Hotspot);

        let outcome = filter_report(&hotspot_report, &Ledger::default(), 5, 1);
        assert_eq!(outcome.open.len(), 1);

        let agy = evaluate_hook(
            HookMode::Stop,
            r#"{"terminationReason":"NO_TOOL_CALL","continuationActive":false}"#,
            &outcome,
            None,
        )
        .expect("agy stop on hotspot");
        let parsed_agy = parse_json(&agy).expect("valid agy json");
        assert_eq!(parsed_agy.get("decision").and_then(JsonValue::as_str), Some("allow"));

        let claude = evaluate_hook(
            HookMode::ClaudeCodeStop,
            r#"{"stop_hook_active":false}"#,
            &outcome,
            None,
        )
        .expect("claude stop on hotspot");
        assert_eq!(claude.trim(), "{}");

        // PostInvocation still surfaces hotspots for reviewer awareness.
        let mid = evaluate_hook(HookMode::PostInvocation, "{}", &outcome, None).expect("mid hook");
        assert!(mid.contains("unsafe:Stack::dup"));
    }
}
