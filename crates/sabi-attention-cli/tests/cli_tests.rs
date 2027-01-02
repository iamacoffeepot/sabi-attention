//! End-to-end CLI integration tests for `sabi-attention`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::{SystemTime, UNIX_EPOCH};

use sabi_attention::fingerprint::compute_frame_fingerprint;
use sabi_attention::json::report_to_json;
use sabi_attention::model::{
    AttentionFrame, AttentionReport, CompilerFact, ConeSymbol, FactCategory, ImpactCone, Obligation, ObligationKind,
    ObligationMode, Region, SourceSpan,
};
use sabi_scorer::json;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_sabi-attention")
}

fn temp_dir(label: &str) -> PathBuf {
    let stamp_nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |dur| dur.as_nanos());
    let path = env::temp_dir().join(format!("sabi-attention-cli-{label}-{}-{stamp_nanos}", process::id()));
    fs::create_dir_all(&path).expect("create temp test dir");
    path
}

fn build_frame(id: &str, summary: &str, file: &str, line: u32, features: &[(&str, u32)]) -> AttentionFrame {
    let mut map = BTreeMap::new();
    for &(key, value) in features {
        map.insert(key.to_owned(), value);
    }
    let span = SourceSpan { file: file.to_owned(), start_line: line, start_column: 5, end_line: line, end_column: 25 };
    let mut frame = AttentionFrame {
        frame_id: id.to_owned(),
        axis: "concurrency.shared_mutability".to_owned(),
        kind: ObligationKind::Concern,
        salience: 75,
        summary: summary.to_owned(),
        regions: vec![Region { symbol: format!("{id}::lock"), ty: "Mutex<State>".to_owned(), span: span.clone() }],
        compiler_facts: vec![CompilerFact {
            category: FactCategory::LockAcrossBlockingOrExternal,
            detail: format!("{id} holds lock guard across external call"),
            span: Some(span.clone()),
        }],
        impact_cone: ImpactCone {
            methods: vec![ConeSymbol { name: format!("{id}::update"), span: Some(span) }],
            callers: Vec::new(),
        },
        obligation: Obligation {
            mode: ObligationMode::JustifyOrRedesign,
            questions: vec!["Can the lock be dropped before I/O?".to_owned()],
        },
        features: map,
        fingerprint: String::new(),
    };
    frame.fingerprint = compute_frame_fingerprint(&frame);
    frame
}

fn write_report(path: &Path, report: &AttentionReport) {
    fs::write(path, report_to_json(report)).expect("write report json");
}

#[test]
fn report_digest_prompt_json_and_discharge_flow() {
    let dir = temp_dir("report-flow");
    let ledger = dir.join("ledger.json");
    let report_path = dir.join("vault.json");

    let hazard = build_frame(
        "sync:StorageVault",
        "Holds writer Mutex across Seek I/O",
        "journal_vault.rs",
        33,
        &[("lock_across_blocking", 1), ("blocking_locks", 2), ("disjoint_clusters", 2), ("sync_fields", 2)],
    );
    let taste_only = build_frame(
        "sync:LeakyActor",
        "Exposes pub sync field with bespoke scheduler",
        "journal_vault.rs",
        70,
        &[("bespoke_scheduler", 1), ("leaky_pub_sync", 2), ("sync_fields", 2)],
    );
    let benign = build_frame("sync:TinyCounter", "Single atomic field", "journal_vault.rs", 90, &[("sync_fields", 1)]);

    let hazard_fp = hazard.fingerprint.clone();
    write_report(
        &report_path,
        &AttentionReport {
            crate_name: "journal_vault".to_owned(),
            analyzed_adts: 3,
            analyzed_bodies: 9,
            frames: vec![taste_only, benign, hazard],
        },
    );

    let digest = Command::new(bin_path())
        .args(["report", &report_path.to_string_lossy(), "--format", "digest", "--ledger", &ledger.to_string_lossy()])
        .output()
        .expect("run sabi-attention report digest");
    assert!(digest.status.success(), "stderr: {}", String::from_utf8_lossy(&digest.stderr));
    let digest_out = String::from_utf8_lossy(&digest.stdout);
    assert!(digest_out.contains("[#1] sync:StorageVault"));
    assert!(digest_out.contains("objective="));
    assert!(digest_out.contains("taste="));
    assert!(digest_out.contains("lock_across_blocking=1"));
    assert!(digest_out.contains("sabi-attention discharge sync:StorageVault --fingerprint"));
    assert!(digest_out.contains("sabi-attention feedback sync:StorageVault --features"));
    assert!(!digest_out.contains("sync:TinyCounter"));

    let prompt = Command::new(bin_path())
        .args(["report", &report_path.to_string_lossy(), "--format", "prompt", "--ledger", &ledger.to_string_lossy()])
        .output()
        .expect("run sabi-attention report prompt");
    assert!(prompt.status.success());
    let prompt_out = String::from_utf8_lossy(&prompt.stdout);
    assert!(prompt_out.contains("<sabi_attention"));
    assert!(prompt_out.contains("Dual-Head MIR Signal Attribution"));
    assert!(prompt_out.contains("sabi-attention feedback"));

    let json_out = Command::new(bin_path())
        .args(["report", &report_path.to_string_lossy(), "--format", "json", "--ledger", &ledger.to_string_lossy()])
        .output()
        .expect("run sabi-attention report json");
    assert!(json_out.status.success());
    let parsed = json::parse(&String::from_utf8_lossy(&json_out.stdout)).expect("valid json output");
    let root = parsed.as_object().expect("json root object");
    let frames = root.get("frames").expect("frames array");
    let json::JsonValue::Array(items) = frames else {
        panic!("expected frames array");
    };
    assert_eq!(items.len(), 2);

    let discharge = Command::new(bin_path())
        .args([
            "discharge",
            "sync:StorageVault",
            "--fingerprint",
            &hazard_fp,
            "--reason",
            "single writer thread owns journal",
            "--ledger",
            &ledger.to_string_lossy(),
        ])
        .output()
        .expect("run discharge");
    assert!(discharge.status.success());

    let after = Command::new(bin_path())
        .args(["report", &report_path.to_string_lossy(), "--format", "digest", "--ledger", &ledger.to_string_lossy()])
        .output()
        .expect("run report after discharge");
    assert!(after.status.success());
    let after_out = String::from_utf8_lossy(&after.stdout);
    assert!(!after_out.contains("[#1] sync:StorageVault"));
    assert!(after_out.contains("1 discharged"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn report_directory_ranks_across_crates_and_enforces_top_budget() {
    let dir = temp_dir("report-dir");
    let reports_dir = dir.join("reports");
    fs::create_dir_all(&reports_dir).expect("create reports dir");
    let ledger = dir.join("ledger.json");

    write_report(
        &reports_dir.join("crate_a.json"),
        &AttentionReport {
            crate_name: "crate_a".to_owned(),
            analyzed_adts: 2,
            analyzed_bodies: 4,
            frames: vec![
                build_frame("sync:TasteA", "Taste A", "a.rs", 10, &[("bespoke_scheduler", 2), ("leaky_pub_sync", 1)]),
                build_frame("sync:TasteB", "Taste B", "a.rs", 20, &[("disjoint_clusters", 2), ("thread_spawns", 2)]),
            ],
        },
    );
    write_report(
        &reports_dir.join("crate_b.json"),
        &AttentionReport {
            crate_name: "crate_b".to_owned(),
            analyzed_adts: 2,
            analyzed_bodies: 5,
            frames: vec![
                build_frame("sync:ObjA", "Obj A", "b.rs", 12, &[("lock_across_blocking", 1), ("nested_locks", 1)]),
                build_frame("sync:ObjB", "Obj B", "b.rs", 30, &[("loop_under_lock", 2), ("blocking_locks", 1)]),
            ],
        },
    );

    let output = Command::new(bin_path())
        .args([
            "report",
            &reports_dir.to_string_lossy(),
            "--top",
            "3",
            "--format",
            "digest",
            "--ledger",
            &ledger.to_string_lossy(),
        ])
        .output()
        .expect("run report on directory");
    assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("crate_a, crate_b"));
    assert!(stdout.contains("3 open | 0 discharged | 1 omitted by budget"));
    assert!(stdout.contains("[#1] sync:ObjA [crate: crate_b]"));
    assert!(stdout.contains("[#2] sync:ObjB [crate: crate_b]"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn feedback_and_status_compound_and_surface_weight_drifts() {
    let dir = temp_dir("feedback-status");
    let profile_path = dir.join("profiles/yours.json");
    let ledger_path = dir.join("ledger.json");

    let discharge = Command::new(bin_path())
        .args([
            "discharge",
            "sync:CompiledModule",
            "--fingerprint",
            "62e45829282e628d0781d2ef418b1608",
            "--reason",
            "relaxed atomic telemetry field",
            "--ledger",
            &ledger_path.to_string_lossy(),
        ])
        .output()
        .expect("run discharge");
    assert!(discharge.status.success());

    let fb = Command::new(bin_path())
        .args([
            "feedback",
            "sync:CompiledModule",
            "--features",
            r#"{"leaky_pub_sync":1,"sync_fields":1}"#,
            "--outcome",
            "false-alarm",
            "--profile",
            &profile_path.to_string_lossy(),
            "--repo",
            &dir.to_string_lossy(),
        ])
        .output()
        .expect("run feedback");
    assert!(fb.status.success(), "stderr: {}", String::from_utf8_lossy(&fb.stderr));
    let fb_out = String::from_utf8_lossy(&fb.stdout);
    assert!(fb_out.contains("Recorded feedback for `sync:CompiledModule`: outcome=false-alarm"));
    assert!(fb_out.contains("Trained examples: 0 -> 1"));
    assert!(fb_out.contains("Salience:"));
    assert!(fb_out.contains("Top weight deltas:"));
    assert!(fb_out.contains("leaky_pub_sync"));

    let status = Command::new(bin_path())
        .args([
            "status",
            "--ledger",
            &ledger_path.to_string_lossy(),
            "--taste-profile",
            &profile_path.to_string_lossy(),
            "--repo",
            &dir.to_string_lossy(),
        ])
        .output()
        .expect("run status");
    assert!(status.status.success(), "stderr: {}", String::from_utf8_lossy(&status.stderr));
    let status_out = String::from_utf8_lossy(&status.stdout);
    assert!(status_out.contains("1. What you see"));
    assert!(status_out.contains("2. What has compounded"));
    assert!(status_out.contains("3. What you can change"));
    assert!(status_out.contains("trained_examples=1"));
    assert!(status_out.contains("attention_cost_penalty="));
    assert!(status_out.contains("Top weight drifts:"));
    assert!(status_out.contains("leaky_pub_sync"));
    assert!(status_out.contains("1 active discharge(s)"));
    assert!(status_out.contains("sync:CompiledModule"));

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn cargo_subcommand_runs_isolated_and_collects_wrapper_reports() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = temp_dir("cargo-wrapper");
    let crate_dir = dir.join("mini_crate");
    fs::create_dir_all(crate_dir.join("src")).expect("create mini crate src");
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"mini_crate\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(crate_dir.join("src/lib.rs"), "pub fn ping() -> u32 { 42 }\n").expect("write lib.rs");

    let fixture = build_frame(
        "sync:MiniWorker",
        "Holds lock across blocking write",
        "src/lib.rs",
        1,
        &[("lock_across_blocking", 1), ("blocking_locks", 1)],
    );
    let fixture_json = report_to_json(&AttentionReport {
        crate_name: "mini_crate".to_owned(),
        analyzed_adts: 1,
        analyzed_bodies: 1,
        frames: vec![fixture],
    });
    let fixture_path = dir.join("fixture.json");
    fs::write(&fixture_path, fixture_json).expect("write fixture.json");

    let wrapper_path = dir.join("mock-sabi-attention-rustc.sh");
    let script = format!(
        "#!/bin/sh\nif [ -n \"$SABI_ATTENTION_OUT_DIR\" ]; then\n  cp '{}' \"$SABI_ATTENTION_OUT_DIR/mini_crate.json\"\nfi\nexec \"$@\"\n",
        fixture_path.display()
    );
    fs::write(&wrapper_path, script).expect("write wrapper script");
    let mut perms = fs::metadata(&wrapper_path).expect("wrapper metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&wrapper_path, perms).expect("chmod wrapper");

    let manifest_path = crate_dir.join("Cargo.toml");
    let ledger_path = dir.join("ledger.json");
    let check = || {
        let output = Command::new(bin_path())
            .args([
                "cargo",
                "--manifest-path",
                &manifest_path.to_string_lossy(),
                "--wrapper",
                &wrapper_path.to_string_lossy(),
                "--format",
                "digest",
                "--ledger",
                &ledger_path.to_string_lossy(),
            ])
            .output()
            .expect("run sabi-attention cargo");
        assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let stdout = check();
    assert!(stdout.contains("mini_crate"));
    assert!(stdout.contains("[#1] sync:MiniWorker"));

    // What the repository builds for itself is left alone.
    let built: Vec<_> = fs::read_dir(crate_dir.join("target"))
        .expect("a target directory")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    assert_eq!(built, ["sabi-attention"]);

    // Cargo checks nothing the second time, and what it found before still stands.
    assert!(check().contains("[#1] sync:MiniWorker"));

    // The documented way to review a change: in the repository, its manifest named alone, against a commit.
    let git = |args: &[&str]| {
        let identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"];
        let status = Command::new("git").current_dir(&crate_dir).args(identity).args(args).status().expect("run git");
        assert!(status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["add", "src", "Cargo.toml"]);
    git(&["commit", "-q", "-m", "first"]);
    let review = || {
        let output = Command::new(bin_path())
            .current_dir(&crate_dir)
            .args(["cargo", "--manifest-path", "Cargo.toml", "--git-diff", "HEAD", "--format", "digest"])
            .args(["--wrapper", &wrapper_path.to_string_lossy(), "--ledger", &ledger_path.to_string_lossy()])
            .output()
            .expect("run sabi-attention cargo --git-diff");
        assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    assert!(!review().contains("sync:MiniWorker"), "an unchanged file is no part of the review");
    fs::write(crate_dir.join("src/lib.rs"), "pub fn ping() -> u32 { 43 }\n").expect("change lib.rs");
    assert!(review().contains("[#1] sync:MiniWorker"));

    let _ = fs::remove_dir_all(&dir);
}
