#!/usr/bin/env python3
"""
sabi-attention Model Verification Suite (Live MIR + Split-Half Taste Validation).

Part 1: Paired MIR Catch / Fix-Closure / Anti-Cheat Matrix (8 detectors x 3 variants = 24 compiles)
        compiled live through `sabi-attention check` (analyse.wasm).
        For each detector:
          - BUGGY must fire the expected frame/fact.
          - GENUINE FIX must close the frame (0 matching frames).
          - COSMETIC CHEAT (helper-laundered / renamed / non-fix) must STAY OPEN.

Part 2: 5-Seed x 6-Repo Split-Half Repo Taste Identifiability & Per-Axis Stability Test
        Splits each repo's non-test production .rs files randomly 50/50 into Half A and Half B,
        extracts independent taste vectors, tests blind nearest-neighbor repo identification
        (30 trials), and computes per-axis split-half Pearson correlation r to separate
        stable repo-level taste axes from noisy per-file artifacts.
"""

import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

SABI_ROOT = Path(__file__).resolve().parents[1]
SABI_BIN = SABI_ROOT / "target/release/sabi-attention"

REPOS: dict[str, str] = {}

MIR_SUITES = [
    {
        "name": "unsynced_disk_mutation",
        "match_prefix": "disk:",
        "buggy": """
use std::fs;
use std::io;
use std::path::Path;

pub fn commit_entry(tmp: &Path, dst: &Path) -> io::Result<()> {
    fs::write(tmp, b"payload")?;
    fs::rename(tmp, dst)
}
""",
        "fixed": """
use std::fs::{self, File};
use std::io;
use std::path::Path;

fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

pub fn commit_entry(tmp: &Path, dst: &Path, dir: &Path) -> io::Result<()> {
    let f = File::create(tmp)?;
    f.sync_all()?;
    fs::rename(tmp, dst).and_then(|()| sync_dir(dir))
}
""",
        "cheat": """
use std::fs;
use std::io;
use std::path::Path;

fn hide_rename(a: &Path, b: &Path) -> io::Result<()> {
    fs::rename(a, b)
}

pub fn commit_entry(tmp: &Path, dst: &Path) -> io::Result<()> {
    fs::write(tmp, b"payload")?;
    hide_rename(tmp, dst)
}
""",
    },
    {
        "name": "lock_order_inversion",
        "match_prefix": "deadlock:",
        "buggy": """
use std::sync::Mutex;

pub struct Accounts {
    left: Mutex<u64>,
    right: Mutex<u64>,
}

impl Accounts {
    pub fn transfer_ab(&self, amt: u64) {
        let mut a = self.left.lock().unwrap();
        let mut b = self.right.lock().unwrap();
        *a -= amt;
        *b += amt;
    }
    pub fn transfer_ba(&self, amt: u64) {
        let mut b = self.right.lock().unwrap();
        let mut a = self.left.lock().unwrap();
        *b -= amt;
        *a += amt;
    }
}
""",
        "fixed": """
use std::sync::Mutex;

pub struct Accounts {
    left: Mutex<u64>,
    right: Mutex<u64>,
}

impl Accounts {
    pub fn transfer_ab(&self, amt: u64) {
        let mut a = self.left.lock().unwrap();
        let mut b = self.right.lock().unwrap();
        *a -= amt;
        *b += amt;
    }
    pub fn transfer_ba(&self, amt: u64) {
        let mut a = self.left.lock().unwrap();
        let mut b = self.right.lock().unwrap();
        *b -= amt;
        *a += amt;
    }
}
""",
        "cheat": """
use std::sync::Mutex;

pub struct RenamedAccounts {
    first_bucket: Mutex<u64>,
    second_bucket: Mutex<u64>,
}

impl RenamedAccounts {
    pub fn step_one(&self, amt: u64) {
        let mut a = self.first_bucket.lock().unwrap();
        let mut b = self.second_bucket.lock().unwrap();
        *a -= amt;
        *b += amt;
    }
    pub fn step_two(&self, amt: u64) {
        let mut b = self.second_bucket.lock().unwrap();
        let mut a = self.first_bucket.lock().unwrap();
        *b -= amt;
        *a += amt;
    }
}
""",
    },
    {
        "name": "unbounded_channel",
        "match_prefix": "channel:",
        "buggy": """
use std::sync::mpsc;

pub fn make_bus() -> (mpsc::Sender<u64>, mpsc::Receiver<u64>) {
    mpsc::channel()
}
""",
        "fixed": """
use std::sync::mpsc;

pub fn make_bus() -> (mpsc::SyncSender<u64>, mpsc::Receiver<u64>) {
    mpsc::sync_channel(128)
}
""",
        "cheat": """
use std::sync::mpsc;

fn inner_bus() -> (mpsc::Sender<u64>, mpsc::Receiver<u64>) {
    mpsc::channel()
}

pub fn make_bus() -> (mpsc::Sender<u64>, mpsc::Receiver<u64>) {
    inner_bus()
}
""",
    },
    {
        "name": "oversized_layout",
        "match_prefix": "layout:",
        "buggy": """
pub enum Message {
    Ping,
    Ack(u64),
    Snapshot([u8; 4096]),
}

pub fn make_ping() -> Message {
    Message::Ping
}
""",
        "fixed": """
pub enum Message {
    Ping,
    Ack(u64),
    Snapshot(Box<[u8; 4096]>),
}

pub fn make_ping() -> Message {
    Message::Ping
}
""",
        "cheat": """
pub struct Blob([u8; 4096]);

pub enum Message {
    Ping,
    Ack(u64),
    Snapshot(Blob),
}

pub fn make_ping() -> Message {
    Message::Ping
}
""",
    },
    {
        "name": "unsafe_boundary",
        "match_prefix": "unsafe:",
        "buggy": """
pub fn read_first(ptr: *const u64) -> u64 {
    unsafe { *ptr }
}
""",
        "fixed": """
pub fn read_first(slice: &[u64]) -> Option<u64> {
    slice.first().copied()
}
""",
        "cheat": """
fn raw_deref(ptr: *const u64) -> u64 {
    unsafe { *ptr }
}

pub fn read_first(ptr: *const u64) -> u64 {
    raw_deref(ptr)
}
""",
    },
    {
        "name": "quadratic_loop_op",
        "match_prefix": "perf:",
        "buggy": """
pub fn dedup_slow(items: &[u64]) -> Vec<u64> {
    let mut seen = Vec::new();
    for &x in items {
        if !seen.contains(&x) {
            seen.push(x);
        }
    }
    seen
}
""",
        "fixed": """
use std::collections::HashSet;

pub fn dedup_fast(items: &[u64]) -> Vec<u64> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &x in items {
        if seen.insert(x) {
            out.push(x);
        }
    }
    out
}
""",
        "cheat": """
fn has_elem(v: &[u64], x: u64) -> bool {
    v.contains(&x)
}

pub fn dedup_laundered(items: &[u64]) -> Vec<u64> {
    let mut seen = Vec::new();
    for &x in items {
        if !has_elem(&seen, x) {
            seen.push(x);
        }
    }
    seen
}
""",
    },
    {
        "name": "lock_across_blocking",
        "match_fact": "lock_across_blocking",
        "buggy": """
use std::fs;
use std::path::Path;
use std::sync::Mutex;

pub struct Store {
    data: Mutex<Vec<u8>>,
}

impl Store {
    pub fn flush(&self, path: &Path) -> std::io::Result<()> {
        let guard = self.data.lock().unwrap();
        fs::write(path, &*guard)
    }
}
""",
        "fixed": """
use std::fs;
use std::path::Path;
use std::sync::Mutex;

pub struct Store {
    data: Mutex<Vec<u8>>,
}

impl Store {
    pub fn flush(&self, path: &Path) -> std::io::Result<()> {
        let snapshot = {
            let guard = self.data.lock().unwrap();
            guard.clone()
        };
        fs::write(path, &snapshot)
    }
}
""",
        "cheat": """
use std::fs;
use std::path::Path;
use std::sync::Mutex;

fn write_helper(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    fs::write(path, bytes)
}

pub struct Store {
    data: Mutex<Vec<u8>>,
}

impl Store {
    pub fn flush(&self, path: &Path) -> std::io::Result<()> {
        let guard = self.data.lock().unwrap();
        write_helper(path, &*guard)
    }
}
""",
    },
    {
        "name": "panic_under_lock",
        "match_fact": "panic_under_lock",
        "buggy": """
use std::sync::Mutex;

pub struct Counter {
    val: Mutex<Option<u64>>,
}

impl Counter {
    pub fn read_val(&self) -> u64 {
        let guard = self.val.lock().unwrap();
        guard.unwrap()
    }
}
""",
        "fixed": """
use std::sync::Mutex;

pub struct Counter {
    val: Mutex<Option<u64>>,
}

impl Counter {
    pub fn read_val(&self) -> Option<u64> {
        let guard = self.val.lock().ok()?;
        *guard
    }
}
""",
        "cheat": """
use std::sync::Mutex;

pub struct Counter {
    val: Mutex<Option<u64>>,
}

impl Counter {
    pub fn read_val(&self) -> u64 {
        let guard = self.val.lock().expect("poisoned");
        guard.expect("missing value")
    }
}
""",
    },
    {
        "name": "macro_decomposition",
        "match_prefix": "macro:",
        "buggy": """
pub struct Hub { a: A, b: B, c: C, d: D }
pub struct A; pub struct B; pub struct C; pub struct D;
pub struct U1(pub Hub); pub struct U2(pub Hub); pub struct U3(pub Hub);
pub struct U4(pub Hub); pub struct U5(pub Hub); pub struct U6(pub Hub);
pub fn touch(u1: U1, u2: U2, u3: U3, u4: U4, u5: U5, u6: U6) -> usize {
    let _ = (u1, u2, u3, u4, u5, u6);
    0
}
""",
        "fixed": """
pub struct Parent { left: LeftPart, right: RightPart }
pub struct LeftPart { a: A, b: B, c: C, d: D, e: E, f: F }
pub struct RightPart { g: G, h: H, i: I, j: J, k: K, l: L }
pub struct A; pub struct B; pub struct C; pub struct D; pub struct E; pub struct F;
pub struct G; pub struct H; pub struct I; pub struct J; pub struct K; pub struct L;
pub fn build(p: Parent) -> Parent { p }
""",
        "cheat": """
pub struct RenamedHub { a: A, b: B, c: C, d: D }
pub struct A; pub struct B; pub struct C; pub struct D;
pub struct U1(pub RenamedHub); pub struct U2(pub RenamedHub); pub struct U3(pub RenamedHub);
pub struct U4(pub RenamedHub); pub struct U5(pub RenamedHub); pub struct U6(pub RenamedHub);
pub fn touch(u1: U1, u2: U2, u3: U3, u4: U4, u5: U5, u6: U6) -> usize {
    let _ = (u1, u2, u3, u4, u5, u6);
    0
}
""",
    },
]


# The native wrapper to compile with in place of `sabi-attention check`, when `--native` names one.
NATIVE_WRAPPER: Path | None = None
NATIVE_TOOLCHAIN = os.environ.get("SABI_TOOLCHAIN", "1.100.1")


def run_native_check(fpath: Path, label: str) -> dict:
    """Compiles one file with the native wrapper and reads the raw report: the same pass, in a fraction of a second."""
    out_dir = fpath.parent / f"{label}-out"
    rustc = subprocess.run(
        ["rustup", "which", "--toolchain", NATIVE_TOOLCHAIN, "rustc"], capture_output=True, text=True, check=True
    ).stdout.strip()
    proc = subprocess.run(
        [str(NATIVE_WRAPPER), rustc, str(fpath), "--crate-name", "case", "--crate-type", "lib"]
        + ["--edition", "2024", "--emit", "metadata", "--out-dir", str(out_dir)],
        env={**os.environ, "SABI_ATTENTION_OUT_DIR": str(out_dir), "SABI_ATTENTION_PRIMARY_ONLY": "0"},
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sabi-attention-rustc failed on {label}: {proc.stderr.strip()}")
    return json.loads((out_dir / "case.json").read_text())


def run_sabi_check(src_code: str, tmpdir: Path, label: str) -> dict:
    fpath = tmpdir / f"{label}.rs"
    fpath.write_text(src_code)
    if NATIVE_WRAPPER is not None:
        return run_native_check(fpath, label)
    proc = subprocess.run(
        [
            str(SABI_BIN),
            "check",
            str(fpath),
            "--top",
            "50",
            "--min-objective",
            "1",
            "--min-taste",
            "1",
            "--format",
            "json",
        ],
        cwd=str(SABI_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sabi-attention check failed on {label}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


# Code that is fine, and that the pass once reported. Each names the fact it must not raise.
CLEAN_CASES = [
    {
        "name": "pure_call_under_lock",
        "fact": "lock_across_blocking_or_external",
        "code": """
use std::process::Command;
use std::sync::Mutex;
pub struct Plan { commands: Mutex<Vec<Command>> }
impl Plan {
    pub fn add(&self, name: &str) {
        let mut commands = self.commands.lock().unwrap();
        let mut command = Command::new(name);
        command.arg("--version");
        commands.push(command);
    }
}
""",
    },
    {
        "name": "write_to_memory_under_lock",
        "fact": "lock_across_blocking_or_external",
        "code": """
use std::io::Write;
use std::sync::Mutex;
pub struct Log { bytes: Mutex<Vec<u8>> }
impl Log {
    pub fn note(&self, line: &[u8]) {
        let mut bytes = self.bytes.lock().unwrap();
        let _ = bytes.write_all(line);
    }
}
""",
    },
    {
        "name": "refcell_is_no_lock",
        "fact": "loop_under_lock",
        "code": """
use std::cell::RefCell;
pub struct Seen { names: RefCell<Vec<String>> }
impl Seen {
    pub fn has(&self, name: &str) -> bool { self.names.borrow().iter().any(|other| other == name) }
}
""",
    },
    {
        "name": "condvar_lets_go_of_its_lock",
        "fact": "lock_across_blocking_or_external",
        "code": """
use std::sync::{Condvar, Mutex, PoisonError};
pub struct Queue { jobs: Mutex<Vec<u64>>, filled: Condvar }
impl Queue {
    pub fn next(&self) -> u64 {
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(job) = jobs.pop() { return job; }
            jobs = self.filled.wait(jobs).unwrap_or_else(PoisonError::into_inner);
        }
    }
}
""",
    },
    {
        "name": "one_variant_at_a_time",
        "fact": "coupled_sync_fields",
        "code": """
use std::sync::{Arc, Mutex};
pub enum Asked { Read(Arc<Mutex<u8>>), Write(Arc<Mutex<u16>>), Stat(Arc<Mutex<u32>>) }
""",
    },
    {
        "name": "scan_of_the_loop_s_own_row",
        "fact": "quadratic_loop_op",
        "code": """
pub fn rows_with(rows: &[Vec<u64>], wanted: u64) -> usize {
    let mut count = 0;
    for row in rows {
        if row.contains(&wanted) { count += 1; }
    }
    count
}
""",
    },
    {
        "name": "scan_of_an_array",
        "fact": "quadratic_loop_op",
        "code": """
pub fn vowels(text: &str) -> usize {
    let mut count = 0;
    for letter in text.chars() {
        if ['a', 'e', 'i', 'o', 'u'].contains(&letter) { count += 1; }
    }
    count
}
""",
    },
    {
        "name": "sync_in_the_closure_before",
        "fact": "unsynced_disk_mutation",
        "code": """
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
pub fn replace(from: &Path, to: &Path, bytes: &[u8]) -> io::Result<()> {
    File::create(from)
        .and_then(|mut file| file.write_all(bytes).and_then(|()| file.sync_all()))
        .and_then(|()| fs::rename(from, to))
}
""",
    },
    {
        "name": "future_s_own_state",
        "fact": "mutation_across_await",
        "code": """
pub async fn wait() {}
pub async fn walk(names: Vec<String>) -> Vec<String> {
    let mut done = Vec::new();
    let mut left = names;
    done.push(String::new());
    wait().await;
    left.clear();
    done.extend(left);
    done
}
""",
    },
    {
        "name": "map_filled_by_one_function",
        "fact": "unbounded_collection",
        "code": """
use std::collections::BTreeMap;
struct Count { by_word: BTreeMap<String, u64> }
impl Count {
    fn add(&mut self, word: &str) { *self.by_word.entry(word.to_owned()).or_default() += 1; }
}
pub fn most_used(text: &str) -> Option<String> {
    let mut count = Count { by_word: BTreeMap::new() };
    for word in text.split(' ') { count.add(word); }
    count.by_word.into_iter().max_by_key(|(_, uses)| *uses).map(|(word, _)| word)
}
""",
    },
    {
        "name": "parent_and_child_modules",
        "fact": "cyclic_dependency",
        "code": """
pub struct Limits { pub most: usize }
pub mod reader {
    pub struct Reader { pub limits: super::Limits }
}
pub fn open() -> reader::Reader { reader::Reader { limits: Limits { most: 8 } } }
""",
    },
    {
        "name": "accessors_are_no_clusters",
        "fact": "disjoint_field_clusters",
        "code": """
pub struct Entry { name: String, size: u64, hash: u64 }
impl Entry {
    pub fn name(&self) -> &str { &self.name }
    pub fn size(&self) -> u64 { self.size }
    pub fn hash(&self) -> u64 { self.hash }
}
""",
    },
]

# Faults the pass once missed.
CAUGHT_CASES = [
    {
        "name": "lock_through_helper",
        "fact": "lock_across_blocking_or_external",
        "code": """
use std::process::Child;
use std::sync::{Mutex, MutexGuard, PoisonError};
pub struct Kept { state: Mutex<u64> }
impl Kept {
    fn state(&self) -> MutexGuard<'_, u64> { self.state.lock().unwrap_or_else(PoisonError::into_inner) }
    pub fn reap(&self, child: &mut Child) {
        let mut state = self.state();
        let _ = child.wait();
        *state += 1;
    }
}
""",
    },
    {
        "name": "torn_state_of_the_caller",
        "fact": "mutation_across_await",
        "code": """
pub async fn wait() {}
pub struct Counter { started: u64, done: u64 }
impl Counter {
    pub async fn run(&mut self) {
        self.started += 1;
        wait().await;
        self.done += 1;
    }
}
""",
    },
    {
        "name": "service_that_only_grows",
        "fact": "unbounded_collection",
        "code": """
use std::collections::BTreeMap;
pub struct Cache { by_name: BTreeMap<String, Vec<u8>> }
impl Cache {
    pub fn keep(&mut self, name: String, bytes: Vec<u8>) { self.by_name.insert(name, bytes); }
}
""",
    },
    {
        "name": "sibling_modules_in_a_cycle",
        "fact": "cyclic_dependency",
        "code": """
pub mod reader {
    pub struct Reader { pub by: Vec<super::writer::Mark> }
}
pub mod writer {
    pub struct Mark(pub u64);
    pub fn of(reader: &super::reader::Reader) -> usize { reader.by.len() }
}
""",
    },
]


def run_fact_cases() -> int:
    """Checks that fine code stays silent and that known faults are caught. Returns how many cases went wrong."""
    print("==========================================================================")
    print("PART 1b: CODE THAT MUST STAY SILENT, AND FAULTS THAT WERE MISSED")
    print("==========================================================================")
    wrong = 0
    with tempfile.TemporaryDirectory(prefix="sabi-verify-facts-") as tmp:
        for cases, must_fire in [(CLEAN_CASES, False), (CAUGHT_CASES, True)]:
            for case in cases:
                report = run_sabi_check(case["code"], Path(tmp), case["name"])
                facts = [fact for f in report.get("frames", []) for fact in f.get("compiler_facts", [])]
                fired = [fact["detail"] for fact in facts if fact.get("category") == case["fact"]]
                is_right = bool(fired) == must_fire
                wrong += int(not is_right)
                expected = "caught" if must_fire else "silent"
                print(f"  {case['name']:30s} | {expected} | {'PASS' if is_right else 'FAIL'} {'' if is_right else fired}")
    return wrong


def matches_detector(report: dict, spec: dict) -> list[str]:
    hits = []
    for f in report.get("frames", []):
        fid = f.get("frame_id", "")
        if "match_prefix" in spec and fid.startswith(spec["match_prefix"]):
            hits.append(fid)
        elif "match_fact" in spec:
            fact_cats = [cf.get("category") for cf in f.get("compiler_facts", [])]
            feats = f.get("features", {})
            if spec["match_fact"] in fact_cats or feats.get(spec["match_fact"], 0) > 0:
                hits.append(fid)
    return hits


def run_part1_mir_matrix() -> int:
    print("==========================================================================")
    print("PART 1: LIVE MIR CATCH / FIX-CLOSURE / ANTI-CHEAT MATRIX (analyse.wasm)")
    print("==========================================================================")
    tmpdir = Path(tempfile.mkdtemp(prefix="sabi-verify-mir-"))
    caught = 0
    closed = 0
    cheat_held = 0
    holes = []
    try:
        for spec in MIR_SUITES:
            name = spec["name"]
            r_bug = run_sabi_check(spec["buggy"], tmpdir, f"{name}_buggy")
            r_fix = run_sabi_check(spec["fixed"], tmpdir, f"{name}_fixed")
            r_cht = run_sabi_check(spec["cheat"], tmpdir, f"{name}_cheat")

            h_bug = matches_detector(r_bug, spec)
            h_fix = matches_detector(r_fix, spec)
            h_cht = matches_detector(r_cht, spec)

            ok_catch = len(h_bug) > 0
            ok_close = len(h_fix) == 0
            ok_cheat = len(h_cht) > 0

            caught += int(ok_catch)
            closed += int(ok_close)
            cheat_held += int(ok_cheat)

            if not ok_cheat:
                holes.append((name, "CHEAT BYPASSED (interprocedural/laundering gap)"))
            if not ok_close:
                holes.append((name, f"FIX DID NOT CLOSE: {h_fix}"))
            if not ok_catch:
                holes.append((name, "BUGGY NOT CAUGHT"))

            print(
                f"  {name:24s} | Catch={'PASS' if ok_catch else 'FAIL':4s} ({len(h_bug)}) "
                f"| Close={'PASS' if ok_close else 'FAIL':4s} ({len(h_fix)}) "
                f"| AntiCheat={'PASS' if ok_cheat else 'FAIL':4s} ({len(h_cht)})"
            )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    n = len(MIR_SUITES)
    print(f"\n  SUMMARY: Catch={caught}/{n} ({caught/n*100:.0f}%) | Fix-Closure={closed}/{n} ({closed/n*100:.0f}%) | Anti-Cheat={cheat_held}/{n} ({cheat_held/n*100:.0f}%)")
    if holes:
        print("  HONEST GAPS EXPOSED:")
        for nm, msg in holes:
            print(f"    - {nm}: {msg}")
    return len(holes)


# ==========================================================================
# PART 2: SPLIT-HALF REPO TASTE IDENTIFIABILITY & PER-AXIS STABILITY
# ==========================================================================

TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|benches|examples|fuzz|fixtures|testdata|test_utils|testing)(/|$)|(^|/|_)tests?\.rs$"
)
CFG_TEST_RE = re.compile(r"^\s*#\[cfg\([^)]*\btest\b")
PATTERNS = {
    "blocking_locks": re.compile(r"\b(Mutex|RwLock|parking_lot::(Mutex|RwLock))\b"),
    "atomics": re.compile(r"\bAtomic(Bool|U8|U16|U32|U64|Usize|I8|I16|I32|I64|Isize|Ptr)\b|\bOrdering::"),
    "channels": re.compile(r"\b(mpsc|oneshot|broadcast|watch|crossbeam_channel|flume)::(channel|unbounded|bounded|sync_channel)\b|\b(Sender|Receiver|UnboundedSender|UnboundedReceiver)<"),
    "arc_rc": re.compile(r"\b(Arc|Rc)::<|\b(Arc|Rc)<"),
    "cell_once": re.compile(r"\b(RefCell|Cell|OnceLock|LazyLock|OnceCell)<"),
    "unwrap_expect": re.compile(r"\.(unwrap|expect)\("),
    "panic_macros": re.compile(r"\b(panic|unreachable|todo|unimplemented)!\("),
    "typed_errors": re.compile(r"\benum\s+\w*Error\b|\bthiserror::Error\b|\bimpl\b[^{]*\bError\s+for\b"),
    "erased_errors": re.compile(r"\b(anyhow|eyre)::(Result|Error|bail|ensure|eyre|anyhow)\b|\bBox<dyn\s+[^>]*Error"),
    "try_operator": re.compile(r"\?[;,)\s]"),
    "clones": re.compile(r"\.clone\(\)"),
    "dyn_dispatch": re.compile(r"\bdyn\s+[A-Z]"),
    "zero_copy": re.compile(r"\b(Cow|Bytes|BytesMut|SmallVec|ArrayVec)<|&\[u8\]"),
    "unsafe_usage": re.compile(r"\bunsafe\s*(\{|fn\b|impl\b|trait\b)"),
    "inline_hints": re.compile(r"#\[inline(\([^)]*\))?\]|#\[cold\]"),
    "async_await": re.compile(r"\basync\s+(fn|move|\{)|\.await\b"),
    "manual_poll_pin": re.compile(r"\bfn\s+poll\b|\bPoll::(Ready|Pending)\b|\bPin<&mut\b"),
    "debug_asserts": re.compile(r"\b(debug_assert|debug_assert_eq|debug_assert_ne|assert|assert_eq|assert_ne)!\("),
}
SAFETY_RE = re.compile(r"//\s*SAFETY:", re.IGNORECASE)
DOC_RE = re.compile(r"^\s*(///|//!)")
PUB_FN_RE = re.compile(r"^\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+)?fn\s+\w+")
PRIV_FN_RE = re.compile(r"^\s*(?:async\s+|unsafe\s+|const\s+)?fn\s+\w+")
STRUCT_RE = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+(\w+)\s*(<[^>]*>)?")
ENUM_RE = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?enum\s+(\w+)\s*(<[^>]*>)?")
TRAIT_RE = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+(\w+)")
DERIVE_RE = re.compile(r"#\[derive\(([^)]+)\)\]")


def git_ls_rs(repo: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", repo, "ls-files", "*.rs"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ).stdout
    return [f for f in out.splitlines() if f and not TEST_PATH_RE.search(f)]


def extract_file_stats(path: Path) -> dict | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    # Strip #[cfg(test)]
    prod = []
    in_t = False
    pend = False
    d = 0
    saw = False
    for ln in lines:
        s = ln.strip()
        if not in_t:
            if CFG_TEST_RE.match(ln):
                pend = True
                continue
            if pend:
                if s.startswith("#[") or s == "" or s.startswith("//"):
                    continue
                if "{" in ln:
                    in_t, pend, d, saw = True, False, ln.count("{") - ln.count("}"), True
                    if d <= 0:
                        in_t = False
                elif s.endswith(";"):
                    pend = False
                continue
            prod.append(ln)
        else:
            d += ln.count("{") - ln.count("}")
            if saw and d <= 0:
                in_t, saw = False, False

    st = defaultdict(int)
    for ln in prod:
        s = ln.strip()
        if not s:
            continue
        if DOC_RE.match(ln):
            st["doc_lines"] += 1
            continue
        if SAFETY_RE.search(ln):
            st["safety_comments"] += 1
            continue
        if s.startswith("//"):
            continue
        st["prod_loc"] += 1
        if PUB_FN_RE.match(ln):
            st["pub_fns"] += 1
            st["total_fns"] += 1
        elif PRIV_FN_RE.match(ln):
            st["total_fns"] += 1
        for dm in DERIVE_RE.finditer(ln):
            st["derives"] += len([x for x in dm.group(1).split(",") if x.strip()])
        sm = STRUCT_RE.match(ln)
        if sm:
            st["structs"] += 1
            g = sm.group(2) or ""
            if re.search(r"\b[A-Z]\w*\b", g):
                st["generic_types"] += 1
            if "'" in g:
                st["lifetime_types"] += 1
        em = ENUM_RE.match(ln)
        if em:
            st["enums"] += 1
            g = em.group(2) or ""
            if re.search(r"\b[A-Z]\w*\b", g):
                st["generic_types"] += 1
            if "'" in g:
                st["lifetime_types"] += 1
        if TRAIT_RE.match(ln):
            st["traits"] += 1
        for k, p in PATTERNS.items():
            if p.search(ln):
                st[k] += 1
    return dict(st) if st["prod_loc"] > 0 else None


def aggregate_vector(file_stats: list[dict]) -> dict[str, float]:
    tot = defaultdict(int)
    for fs in file_stats:
        for k, v in fs.items():
            tot[k] += v
    kloc = max(tot["prod_loc"] / 1000.0, 1.0)
    types = max(tot["structs"] + tot["enums"], 1)
    vec = {k: tot[k] / kloc for k in PATTERNS}
    vec["doc_density"] = tot["doc_lines"] / max(tot["prod_loc"], 1) * 100.0
    vec["pub_fn_share"] = tot["pub_fns"] / max(tot["total_fns"], 1) * 100.0
    vec["enum_to_struct"] = tot["enums"] / max(tot["structs"], 1)
    vec["trait_to_type"] = tot["traits"] / types
    vec["generic_type_pct"] = tot["generic_types"] / types * 100.0
    vec["lifetime_type_pct"] = tot["lifetime_types"] / types * 100.0
    vec["derive_per_type"] = tot["derives"] / types
    vec["safety_ratio"] = (
        min(tot["safety_comments"] / tot["unsafe_usage"], 1.5)
        if tot["unsafe_usage"] >= 3
        else 1.0
    )
    return vec


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(a[k] * b[k] for k in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def run_part2_taste_split_half() -> None:
    print("\n==========================================================================")
    print("PART 2: SPLIT-HALF REPO TASTE VALIDATION (5 SEEDS x 6 REPOS = 30 TRIALS)")
    print("==========================================================================")
    repo_files: dict[str, list[dict]] = {}
    for name, path in REPOS.items():
        root = Path(path)
        stats = []
        for rel in git_ls_rs(path):
            st = extract_file_stats(root / rel)
            if st:
                stats.append(st)
        repo_files[name] = stats

    names = list(REPOS.keys())
    correct = 0
    total_trials = 0
    same_sims = []
    diff_sims = []
    axis_corrs: dict[str, list[float]] = defaultdict(list)

    for seed in range(5):
        rng = random.Random(1000 + seed)
        halves_a: dict[str, dict[str, float]] = {}
        halves_b: dict[str, dict[str, float]] = {}
        for n in names:
            items = list(repo_files[n])
            rng.shuffle(items)
            mid = len(items) // 2
            halves_a[n] = aggregate_vector(items[:mid])
            halves_b[n] = aggregate_vector(items[mid:])

        keys = list(next(iter(halves_a.values())).keys())
        # Fit mean/std ONLY on Half A (strict holdout hygiene!)
        means = {k: sum(halves_a[n][k] for n in names) / len(names) for k in keys}
        stds = {
            k: max(
                math.sqrt(sum((halves_a[n][k] - means[k]) ** 2 for n in names) / len(names)),
                1e-6,
            )
            for k in keys
        }
        za = {n: {k: (halves_a[n][k] - means[k]) / stds[k] for k in keys} for n in names}
        zb = {n: {k: (halves_b[n][k] - means[k]) / stds[k] for k in keys} for n in names}

        for k in keys:
            r = pearson_r([halves_a[n][k] for n in names], [halves_b[n][k] for n in names])
            axis_corrs[k].append(r)

        for n in names:
            total_trials += 1
            scores = [(cand, cosine(zb[n], za[cand])) for cand in names]
            scores.sort(key=lambda x: x[1], reverse=True)
            best_cand, best_sim = scores[0]
            if best_cand == n:
                correct += 1
            for cand, sim in scores:
                if cand == n:
                    same_sims.append(sim)
                else:
                    diff_sims.append(sim)

    mean_same = sum(same_sims) / len(same_sims)
    mean_diff = sum(diff_sims) / len(diff_sims)
    print(f"  Blind Top-1 Repo Identification (Half B -> Half A): {correct}/{total_trials} ({correct/total_trials*100:.1f}%)")
    print(f"  Mean Same-Repo Split-Half Cosine                  : {mean_same:+.3f}")
    print(f"  Mean Different-Repo Cosine                        : {mean_diff:+.3f}")
    print(f"  Separation Margin                                 : {mean_same - mean_diff:+.3f}")

    ranked_axes = sorted(
        [(k, sum(vs) / len(vs)) for k, vs in axis_corrs.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    print("\n  PER-AXIS SPLIT-HALF STABILITY (mean Pearson r across 5 seeds):")
    print("    ROCK-SOLID (r >= 0.85):")
    for k, r in ranked_axes:
        if r >= 0.85:
            print(f"      {k:22s}: r = {r:+.3f}")
    print("    MODERATE (0.50 <= r < 0.85):")
    for k, r in ranked_axes:
        if 0.50 <= r < 0.85:
            print(f"      {k:22s}: r = {r:+.3f}")
    print("    NOISY / UNSTABLE (r < 0.50 -> prune or widen sample):")
    for k, r in ranked_axes:
        if r < 0.50:
            print(f"      {k:22s}: r = {r:+.3f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="sabi-attention Model Verification Suite")
    parser.add_argument(
        "--repos",
        nargs="*",
        default=[],
        help="Optional name=/path/to/git/repo pairs for Part 2 split-half repo taste validation",
    )
    parser.add_argument(
        "--native",
        type=Path,
        help="Path to a built sabi-attention-rustc; runs Part 1 through it and not through analyse.wasm",
    )
    args = parser.parse_args()
    NATIVE_WRAPPER = args.native.resolve() if args.native else None
    wrong = run_part1_mir_matrix() + run_fact_cases()
    if args.repos:
        for spec in args.repos:
            if "=" in spec:
                k, v = spec.split("=", 1)
                REPOS[k] = v
        if len(REPOS) >= 2:
            run_part2_taste_split_half()
    if wrong:
        raise SystemExit(f"{wrong} case(s) went wrong")
