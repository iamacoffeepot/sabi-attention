//! Tier 1 formal proof bridge between `sabi-cost` ledgers/surveys and `sabi-attention` frames.
//!
//! Consumes canonical `sabi-cost-ledger v1` (`.cost.ledger`) and `.cost.survey` files produced by
//! `sabi-cost` to:
//! 1. Mechanically auto-discharge complexity frames (`quadratic_loop_op`, `loop_under_lock`,
//!    `alloc_under_lock`) **only** when a closed (`assumes=[]`) `static_mir:<sha256>` proof
//!    establishes a bound that genuinely eliminates the flagged hazard.
//! 2. Refuse auto-discharge and attach verifiable facts for conditional (`assumes=[...]`),
//!    empirical (`wasm_empirical`), axiom (`trusted_axiom`), `UNPROVED`, or confirmed super-linear
//!    (`O(n^2)` / `unbounded`) entries.
//! 3. Synthesize `cost:<fn_id>` `FormalFailure` frames when a closed `static_mir` proof in the same
//!    crate proves a function is super-linear (`degree >= 2`) or `unbounded` and MIR heuristics did
//!    not already flag it.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::fingerprint::compute_frame_fingerprint;
use crate::ledger::{DischargeEntry, Ledger};
use crate::model::{
    AttentionFrame, AttentionReport, CompilerFact, ConeSymbol, FactCategory, ImpactCone, Obligation, ObligationKind,
    ObligationMode, Region, SourceSpan,
};

const LEDGER_HEADER_V1: &str = "sabi-cost-ledger v1";

/// Provenance of a verified cost summary emitted by `sabi-cost`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CostProofMethod {
    /// Statically verified from MIR/Cost-CFG with a content-addressed SHA-256 certificate hash.
    StaticMir { certificate_hash: String },
    /// Declared trait method cost contract.
    TraitContract,
    /// Manually audited trusted axiom with justification text.
    TrustedAxiom(String),
    /// Measured empirically via WebAssembly fuel/heap metering (non-proof telemetry tier).
    WasmEmpirical,
}

impl CostProofMethod {
    /// Returns a concise stable label for display in facts and discharges.
    #[must_use]
    pub fn short_label(&self) -> String {
        match self {
            Self::StaticMir { certificate_hash } => {
                let prefix = &certificate_hash[..certificate_hash.len().min(12)];
                format!("static_mir:{prefix}")
            }
            Self::TraitContract => "trait_contract".to_owned(),
            Self::TrustedAxiom(reason) => format!("trusted_axiom({reason})"),
            Self::WasmEmpirical => "wasm_empirical".to_owned(),
        }
    }
}

/// Coarse asymptotic complexity class derived from a canonical `sabi-cost` bound expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AsymptoticClass {
    /// Strictly zero cost (`O(0)`).
    ConstantZero,
    /// Constant bound (`O(1)`, `O_amortized(1)`, `O_expected(1)`).
    Constant,
    /// Logarithmic bound (`O(log2(len(x)))`).
    Logarithmic,
    /// Linear or log-linear bound (`O(len(x))`, `O(len(x) + len(y))`, `O(len(x) * log2(len(x)))`).
    LinearOrNLogN,
    /// Quadratic, polynomial degree >= 2, or exponential (`O(len(x)^2)`, `O(len(a) * len(b))`, `O(2^n)`).
    SuperLinear,
    /// Explicitly unbounded (`unbounded`).
    Unbounded,
}

impl AsymptoticClass {
    /// Returns `true` when this bound is strictly sub-quadratic (`<= O(N log N)`).
    #[must_use]
    pub const fn is_sub_quadratic(self) -> bool {
        matches!(self, Self::ConstantZero | Self::Constant | Self::Logarithmic | Self::LinearOrNLogN)
    }

    /// Returns `true` when this bound is strictly constant (`O(0)` or `O(1)`).
    #[must_use]
    pub const fn is_constant(self) -> bool {
        matches!(self, Self::ConstantZero | Self::Constant)
    }

    /// Returns `true` when this bound confirms a super-linear or unbounded scaling hazard.
    #[must_use]
    pub const fn is_super_linear_or_unbounded(self) -> bool {
        matches!(self, Self::SuperLinear | Self::Unbounded)
    }
}

/// One parsed function entry from a `sabi-cost-ledger v1` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostLedgerEntry {
    pub crate_name: String,
    pub fn_id: String,
    pub time: String,
    pub space: String,
    pub allocs: String,
    pub alloc_bytes: String,
    pub stack: String,
    pub qualifier: String,
    pub proof: CostProofMethod,
    pub assumes: Vec<String>,
    pub jumps: BTreeMap<String, String>,
    pub span: Option<SourceSpan>,
}

impl CostLedgerEntry {
    /// Returns `true` iff this entry is a closed end-to-end static MIR proof (`assumes` empty).
    #[must_use]
    pub fn is_closed_static_proof(&self) -> bool {
        matches!(self.proof, CostProofMethod::StaticMir { .. }) && self.assumes.is_empty()
    }

    /// Classifies this entry's canonical `time` bound.
    #[must_use]
    pub fn time_class(&self) -> AsymptoticClass {
        classify_asymptotic_bound(&self.time)
    }

    /// Classifies this entry's canonical `allocs` bound.
    #[must_use]
    pub fn allocs_class(&self) -> AsymptoticClass {
        classify_asymptotic_bound(&self.allocs)
    }

    /// Classifies this entry's canonical `space` bound.
    #[must_use]
    pub fn space_class(&self) -> AsymptoticClass {
        classify_asymptotic_bound(&self.space)
    }
}

/// One `UNPROVED` entry parsed from a `.cost.survey` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostSurveyEntry {
    pub crate_name: String,
    pub fn_id: String,
    pub reason: String,
    pub span: Option<SourceSpan>,
}

/// Aggregated `sabi-cost` ledgers and survey records ready for Tier 1 bridge evaluation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CostEvidence {
    pub ledger_files: usize,
    pub survey_files: usize,
    pub entries: BTreeMap<(String, String), CostLedgerEntry>,
    pub normalized_index: BTreeMap<String, Vec<(String, String)>>,
    pub unproved: BTreeMap<(String, String), CostSurveyEntry>,
    pub unproved_normalized: BTreeMap<String, Vec<(String, String)>>,
}

impl CostEvidence {
    /// Loads one or more `.cost.ledger` / `.cost.survey` files (or directories containing them).
    pub fn load_paths(paths: &[PathBuf]) -> Result<Self, String> {
        let mut expanded = Vec::new();
        for path in paths {
            collect_cost_files(path, &mut expanded)?;
        }
        expanded.sort();
        expanded.dedup();

        let mut evidence = Self::default();
        for file in expanded {
            let content = fs::read_to_string(&file)
                .map_err(|error| format!("failed to read cost file {}: {error}", file.display()))?;
            if is_survey_file(&file, &content) {
                evidence.merge_survey_text(&content)?;
                evidence.survey_files += 1;
            } else {
                evidence.merge_ledger_text(&content)?;
                evidence.ledger_files += 1;
            }
        }
        Ok(evidence)
    }

    /// Parses and merges one `sabi-cost-ledger v1` text document into this evidence bundle.
    pub fn merge_ledger_text(&mut self, input: &str) -> Result<(), String> {
        let mut lines = input.lines().enumerate().filter(|(_, line)| !line.trim().is_empty());
        let Some((header_idx, header_line)) = lines.next() else {
            return Err("empty cost ledger input".to_owned());
        };
        if header_line.trim() != LEDGER_HEADER_V1 {
            return Err(format!(
                "line {}: unsupported cost ledger header {:?}",
                header_idx + 1,
                header_line
            ));
        }

        let mut crate_name = String::new();
        for (idx, line) in lines {
            let line_no = idx + 1;
            let fields: Vec<&str> = line.split('\t').collect();
            match fields.first().copied() {
                Some("crate") => {
                    if fields.len() != 2 {
                        return Err(format!("line {line_no}: expected 2 fields in crate header"));
                    }
                    crate_name = unescape_field(fields[1]);
                }
                Some("fn") => {
                    if fields.len() < 9 {
                        return Err(format!("line {line_no}: expected >= 9 fields in fn record"));
                    }
                    let fn_id = unescape_field(fields[1]);
                    let time = strip_kv(fields[2], "time", line_no)?;
                    let space = strip_kv(fields[3], "space", line_no)?;
                    let allocs = strip_kv(fields[4], "allocs", line_no)?;
                    let alloc_bytes = strip_kv(fields[5], "alloc_bytes", line_no)?;
                    let stack = strip_kv(fields[6], "stack", line_no)?;
                    let qualifier = strip_kv(fields[7], "qualifier", line_no)?;
                    let proof_raw = strip_kv(fields[8], "proof", line_no)?;
                    let proof = parse_proof_method(&proof_raw);

                    let mut assumes = Vec::new();
                    let mut jumps = BTreeMap::new();
                    let mut row_crate = crate_name.clone();
                    let mut span = None;
                    for &extra in &fields[9..] {
                        if let Some(raw) = extra.strip_prefix("assumes=") {
                            let decoded = unescape_field(raw);
                            assumes = decoded
                                .split('|')
                                .filter(|part| !part.is_empty())
                                .map(str::to_owned)
                                .collect();
                        } else if let Some(raw) = extra.strip_prefix("jumps=") {
                            let decoded = unescape_field(raw);
                            for item in decoded.split('|').filter(|part| !part.is_empty()) {
                                if let Some((callee, mult)) = item.split_once("=>") {
                                    jumps.insert(callee.to_owned(), mult.to_owned());
                                }
                            }
                        } else if let Some(raw) = extra.strip_prefix("crate=") {
                            let decoded = unescape_field(raw);
                            if !decoded.is_empty() {
                                row_crate = decoded;
                            }
                        } else if let Some(raw) = extra.strip_prefix("span=") {
                            span = parse_cost_span(&unescape_field(raw));
                        }
                    }

                    let entry = CostLedgerEntry {
                        crate_name: row_crate,
                        fn_id: fn_id.clone(),
                        time,
                        space,
                        allocs,
                        alloc_bytes,
                        stack,
                        qualifier,
                        proof,
                        assumes,
                        jumps,
                        span,
                    };
                    self.insert_entry(entry);
                }
                Some("trait") => {}
                Some(other) => {
                    return Err(format!("line {line_no}: unknown cost ledger record `{other}`"));
                }
                None => {}
            }
        }
        Ok(())
    }

    /// Parses and merges one `.cost.survey` text document (`crate` + `UNPROVED` rows).
    pub fn merge_survey_text(&mut self, input: &str) -> Result<(), String> {
        let mut crate_name = String::new();
        for line in input.lines().filter(|line| !line.trim().is_empty()) {
            let fields: Vec<&str> = line.split('\t').collect();
            match fields.first().copied() {
                Some("crate") if fields.len() >= 2 => {
                    crate_name = unescape_field(fields[1]);
                }
                Some("UNPROVED") if fields.len() >= 3 => {
                    let fn_id = unescape_field(fields[1]);
                    let reason = unescape_field(fields[2]);
                    let mut row_crate = crate_name.clone();
                    let mut span = None;
                    for &extra in &fields[3..] {
                        if let Some(raw) = extra.strip_prefix("crate=") {
                            let decoded = unescape_field(raw);
                            if !decoded.is_empty() {
                                row_crate = decoded;
                            }
                        } else if let Some(raw) = extra.strip_prefix("span=") {
                            span = parse_cost_span(&unescape_field(raw));
                        }
                    }
                    let key = (row_crate.clone(), fn_id.clone());
                    let norm = normalize_cost_symbol(&fn_id);
                    let bucket = self.unproved_normalized.entry(norm).or_default();
                    if !bucket.contains(&key) {
                        bucket.push(key.clone());
                    }
                    self.unproved.insert(
                        key,
                        CostSurveyEntry { crate_name: row_crate, fn_id, reason, span },
                    );
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn insert_entry(&mut self, entry: CostLedgerEntry) {
        let key = (entry.crate_name.clone(), entry.fn_id.clone());
        let replace = match self.entries.get(&key) {
            None => true,
            Some(existing) => entry_strength(&entry) >= entry_strength(existing),
        };
        if replace {
            let norm = normalize_cost_symbol(&entry.fn_id);
            let bucket = self.normalized_index.entry(norm).or_default();
            if !bucket.contains(&key) {
                bucket.push(key.clone());
            }
            self.entries.insert(key, entry);
        }
    }

    /// Looks up a function symbol, preferring an exact `(crate_name, fn_id)` match when `crate_name`
    /// is given, then falling back to normalized lifetime/impl-block matching across crates.
    #[must_use]
    pub fn lookup_for_crate(&self, crate_name: &str, symbol: &str) -> Option<&CostLedgerEntry> {
        if let Some(entry) = self.entries.get(&(crate_name.to_owned(), symbol.to_owned())) {
            return Some(entry);
        }
        let norm = normalize_cost_symbol(symbol);
        let candidates = self.normalized_index.get(&norm)?;
        // First prefer candidates from the exact matching crate.
        if let Some(best_same_crate) = candidates
            .iter()
            .filter(|(c, _)| c == crate_name)
            .filter_map(|k| self.entries.get(k))
            .max_by_key(|entry| entry_strength(entry))
        {
            return Some(best_same_crate);
        }
        // Only fall back across crates if unambiguous (1 candidate) or single-file (`lib` crate name).
        if candidates.len() == 1 || crate_name == "lib" {
            return candidates
                .iter()
                .filter_map(|k| self.entries.get(k))
                .max_by_key(|entry| entry_strength(entry));
        }
        None
    }

    /// Looks up a `.cost.survey` `UNPROVED` entry for `(crate_name, symbol)`.
    #[must_use]
    pub fn lookup_unproved_for_crate(&self, crate_name: &str, symbol: &str) -> Option<&CostSurveyEntry> {
        if let Some(entry) = self.unproved.get(&(crate_name.to_owned(), symbol.to_owned())) {
            return Some(entry);
        }
        let norm = normalize_cost_symbol(symbol);
        let candidates = self.unproved_normalized.get(&norm)?;
        if let Some(same_crate) = candidates
            .iter()
            .find(|(c, _)| c == crate_name)
            .and_then(|k| self.unproved.get(k))
        {
            return Some(same_crate);
        }
        if candidates.len() == 1 || crate_name == "lib" {
            return self.unproved.get(&candidates[0]);
        }
        None
    }
}

/// Summary of Tier 1 mechanical discharges, confirmations, and annotations applied from `sabi-cost`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CostBridgeSummary {
    pub ledger_entries_loaded: usize,
    pub survey_unproved_loaded: usize,
    pub auto_discharged_frames: Vec<String>,
    pub feature_discharged_frames: Vec<String>,
    pub confirmed_superlinear_frames: Vec<String>,
    pub synthesized_cost_frames: Vec<String>,
    pub conditional_refused_frames: Vec<String>,
    pub telemetry_refused_frames: Vec<String>,
    pub unproved_annotated_frames: Vec<String>,
}

impl CostBridgeSummary {
    /// Returns `true` when at least one cost ledger or survey file was loaded.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.ledger_entries_loaded > 0 || self.survey_unproved_loaded > 0
    }
}

/// Applies `sabi-cost` evidence to one or more [`AttentionReport`]s and an in-memory [`Ledger`].
///
/// Closed `static_mir` proofs discharge eligible complexity frames in `ledger` without mutating
/// any file on disk; conditional, empirical, axiom, `UNPROVED`, and confirmed super-linear entries
/// are never auto-discharged and instead enrich the frame with verifiable facts.
pub fn apply_cost_evidence(
    reports: &mut [AttentionReport],
    ledger: &mut Ledger,
    evidence: &CostEvidence,
) -> CostBridgeSummary {
    let mut summary = CostBridgeSummary {
        ledger_entries_loaded: evidence.entries.len(),
        survey_unproved_loaded: evidence.unproved.len(),
        ..CostBridgeSummary::default()
    };

    for report in reports.iter_mut() {
        let mut existing_perf_symbols: BTreeSet<String> = BTreeSet::new();

        for frame in &mut report.frames {
            let symbol = strip_frame_prefix(&frame.frame_id).to_owned();
            if frame.frame_id.starts_with("perf:") || frame.frame_id.starts_with("cost:") {
                existing_perf_symbols.insert(normalize_cost_symbol(&symbol));
            }

            // 1. Function-level `quadratic_loop_op` (`perf:*`) frames.
            if frame.features.get("quadratic_loop_op").copied().unwrap_or(0) > 0 {
                evaluate_quadratic_frame(frame, &report.crate_name, &symbol, ledger, evidence, &mut summary);
            }

            // 2. Lock-held `loop_under_lock` and `alloc_under_lock` on `sync:*` frames.
            if frame.features.get("loop_under_lock").copied().unwrap_or(0) > 0
                || frame.features.get("alloc_under_lock").copied().unwrap_or(0) > 0
            {
                evaluate_lock_cost_frame(frame, &report.crate_name, evidence, &mut summary);
            }

            // 3. Struct-level `unbounded_collection`: annotate per-method bounds (NEVER falsely discharge
            //    unbounded lifetime growth from a per-call O(1) insertion bound!).
            if frame.features.get("unbounded_collection").copied().unwrap_or(0) > 0 {
                annotate_collection_methods(frame, &report.crate_name, evidence);
            }
        }

        // 4. Two-way synthesis: if `sabi-cost` has a closed `static_mir` proof of super-linear or
        //    unbounded time for a function in THIS crate not already flagged, synthesize a FormalFailure frame.
        let mut synthesized = Vec::new();
        for entry in evidence.entries.values() {
            if entry.crate_name != report.crate_name || !entry.is_closed_static_proof() {
                continue;
            }
            if !entry.time_class().is_super_linear_or_unbounded() {
                continue;
            }
            let norm = normalize_cost_symbol(&entry.fn_id);
            if existing_perf_symbols.contains(&norm) {
                continue;
            }
            existing_perf_symbols.insert(norm);

            let frame_id = format!("cost:{}", entry.fn_id);
            let mut features = BTreeMap::new();
            features.insert("quadratic_loop_op".to_owned(), 1);
            let fallback_span = SourceSpan { file: String::new(), start_line: 0, start_column: 0, end_line: 0, end_column: 0 };
            let span_opt = entry.span.clone();
            let region_span = span_opt.clone().unwrap_or(fallback_span);
            let mut frame = AttentionFrame {
                frame_id: frame_id.clone(),
                axis: "costproof.superlinear".to_owned(),
                kind: ObligationKind::FormalFailure,
                salience: 75,
                summary: format!(
                    "`{}` is formally proven {} by `sabi-cost` ({}).",
                    entry.fn_id,
                    entry.time,
                    entry.proof.short_label()
                ),
                regions: vec![Region { symbol: entry.fn_id.clone(), ty: entry.time.clone(), span: region_span }],
                compiler_facts: vec![CompilerFact {
                    category: FactCategory::CostproofConfirmed,
                    detail: format!(
                        "`sabi-cost` closed proof ({}) established time={}, space={}, allocs={} ({}).",
                        entry.proof.short_label(),
                        entry.time,
                        entry.space,
                        entry.allocs,
                        entry.qualifier
                    ),
                    span: span_opt.clone(),
                }],
                impact_cone: ImpactCone {
                    methods: vec![ConeSymbol { name: entry.fn_id.clone(), span: span_opt }],
                    callers: Vec::new(),
                },
                obligation: Obligation {
                    mode: ObligationMode::FixRequired,
                    questions: vec![format!(
                        "`sabi-cost` proved `{}` scales as `{}` ({}) — reduce asymptotic complexity or prove input size is bounded.",
                        entry.fn_id, entry.time, entry.qualifier
                    )],
                },
                features,
                fingerprint: String::new(),
            };
            frame.fingerprint = compute_frame_fingerprint(&frame);
            summary.synthesized_cost_frames.push(frame_id);
            synthesized.push(frame);
        }
        report.frames.extend(synthesized);
    }

    summary
}

fn evaluate_quadratic_frame(
    frame: &mut AttentionFrame,
    crate_name: &str,
    symbol: &str,
    ledger: &mut Ledger,
    evidence: &CostEvidence,
    summary: &mut CostBridgeSummary,
) {
    let default_span = frame.regions.first().map(|r| r.span.clone());

    if let Some(entry) = evidence.lookup_for_crate(crate_name, symbol) {
        if entry.is_closed_static_proof() {
            let class = entry.time_class();
            if class.is_sub_quadratic() {
                let reason = format!(
                    "costproof Tier-1 auto-discharge: {} proves time={} ({}, closed, assumes=[])",
                    entry.proof.short_label(),
                    entry.time,
                    entry.qualifier
                );
                frame.compiler_facts.push(CompilerFact {
                    category: FactCategory::CostproofDischarged,
                    detail: reason.clone(),
                    span: default_span,
                });
                ledger.record(DischargeEntry {
                    frame_id: frame.frame_id.clone(),
                    fingerprint: frame.fingerprint.clone(),
                    reason,
                });
                summary.auto_discharged_frames.push(frame.frame_id.clone());
            } else {
                frame.kind = ObligationKind::FormalFailure;
                frame.compiler_facts.push(CompilerFact {
                    category: FactCategory::CostproofConfirmed,
                    detail: format!(
                        "`sabi-cost` CONFIRMED super-linear/unbounded scaling: time={} ({}, {}) — auto-discharge refused.",
                        entry.time,
                        entry.qualifier,
                        entry.proof.short_label()
                    ),
                    span: default_span,
                });
                summary.confirmed_superlinear_frames.push(frame.frame_id.clone());
            }
        } else if matches!(entry.proof, CostProofMethod::StaticMir { .. }) && !entry.assumes.is_empty() {
            frame.compiler_facts.push(CompilerFact {
                category: FactCategory::CostproofConditional,
                detail: format!(
                    "`sabi-cost` modular proof time={} ({}) is CONDITIONAL on assumes=[{}] — run `sabi-cost resolve` to close before Tier-1 auto-discharge.",
                    entry.time,
                    entry.proof.short_label(),
                    entry.assumes.join(", ")
                ),
                span: default_span,
            });
            summary.conditional_refused_frames.push(frame.frame_id.clone());
        } else {
            frame.compiler_facts.push(CompilerFact {
                category: FactCategory::CostproofTelemetry,
                detail: format!(
                    "`sabi-cost` non-proof telemetry ({}) reports time={}, space={} ({}) — requires closed `static_mir` proof or Tier-2 audit; auto-discharge refused.",
                    entry.proof.short_label(),
                    entry.time,
                    entry.space,
                    entry.qualifier
                ),
                span: default_span,
            });
            summary.telemetry_refused_frames.push(frame.frame_id.clone());
        }
    } else if let Some(unproved) = evidence.lookup_unproved_for_crate(crate_name, symbol) {
        frame.compiler_facts.push(CompilerFact {
            category: FactCategory::CostproofUnproved,
            detail: format!("`sabi-cost` survey marked `{}` UNPROVED: {}", unproved.fn_id, unproved.reason),
            span: default_span,
        });
        summary.unproved_annotated_frames.push(frame.frame_id.clone());
    }
}

fn evaluate_lock_cost_frame(frame: &mut AttentionFrame, crate_name: &str, evidence: &CostEvidence, summary: &mut CostBridgeSummary) {
    let methods: Vec<(String, Option<SourceSpan>)> =
        frame.impact_cone.methods.iter().map(|m| (m.name.clone(), m.span.clone())).collect();
    if methods.is_empty() {
        return;
    }

    let mut all_matched = true;
    let mut all_closed_constant_time = true;
    let mut all_closed_zero_alloc = true;
    let mut matched_entries: Vec<(&CostLedgerEntry, Option<SourceSpan>)> = Vec::new();

    for (sym, span) in &methods {
        if let Some(entry) = evidence.lookup_for_crate(crate_name, sym) {
            if !(entry.is_closed_static_proof() && entry.time_class().is_constant()) {
                all_closed_constant_time = false;
            }
            if !(entry.is_closed_static_proof() && entry.allocs_class() == AsymptoticClass::ConstantZero) {
                all_closed_zero_alloc = false;
            }
            matched_entries.push((entry, span.clone()));
        } else {
            all_matched = false;
            all_closed_constant_time = false;
            all_closed_zero_alloc = false;
        }
    }

    if matched_entries.is_empty() {
        return;
    }

    let mut discharged_any = false;
    if all_matched && all_closed_constant_time && frame.features.get("loop_under_lock").copied().unwrap_or(0) > 0 {
        frame.features.insert("loop_under_lock".to_owned(), 0);
        let certs: Vec<String> = matched_entries
            .iter()
            .map(|(e, _)| format!("{}={} ({})", e.fn_id, e.time, e.proof.short_label()))
            .collect();
        frame.compiler_facts.push(CompilerFact {
            category: FactCategory::CostproofDischarged,
            detail: format!("`sabi-cost` Tier-1 closed proof discharged `loop_under_lock`: {}", certs.join("; ")),
            span: matched_entries[0].1.clone(),
        });
        discharged_any = true;
    }
    if all_matched && all_closed_zero_alloc && frame.features.get("alloc_under_lock").copied().unwrap_or(0) > 0 {
        frame.features.insert("alloc_under_lock".to_owned(), 0);
        let certs: Vec<String> = matched_entries
            .iter()
            .map(|(e, _)| format!("{}:allocs={} ({})", e.fn_id, e.allocs, e.proof.short_label()))
            .collect();
        frame.compiler_facts.push(CompilerFact {
            category: FactCategory::CostproofDischarged,
            detail: format!("`sabi-cost` Tier-1 closed proof discharged `alloc_under_lock`: {}", certs.join("; ")),
            span: matched_entries[0].1.clone(),
        });
        discharged_any = true;
    }

    if discharged_any {
        summary.feature_discharged_frames.push(frame.frame_id.clone());
    } else {
        // Surface non-constant lock hold time or conditional/unproved cost telemetry for the reviewer.
        for (entry, span) in matched_entries.into_iter().take(2) {
            if entry.is_closed_static_proof() && !entry.time_class().is_constant() {
                frame.compiler_facts.push(CompilerFact {
                    category: FactCategory::CostproofConfirmed,
                    detail: format!(
                        "`sabi-cost` proved non-constant lock-holder `{}`: time={}, allocs={} ({}).",
                        entry.fn_id,
                        entry.time,
                        entry.allocs,
                        entry.proof.short_label()
                    ),
                    span,
                });
            }
        }
    }
}

fn annotate_collection_methods(frame: &mut AttentionFrame, crate_name: &str, evidence: &CostEvidence) {
    let mut added = 0usize;
    for m in &frame.impact_cone.methods {
        if added >= 2 {
            break;
        }
        if let Some(entry) = evidence.lookup_for_crate(crate_name, &m.name) {
            frame.compiler_facts.push(CompilerFact {
                category: FactCategory::CostproofTelemetry,
                detail: format!(
                    "`sabi-cost` per-call bound for `{}`: time={}, space={}, allocs={} ({}) — note: per-call bound alone does not bound lifetime collection cardinality.",
                    entry.fn_id,
                    entry.time,
                    entry.space,
                    entry.allocs,
                    entry.proof.short_label()
                ),
                span: m.span.clone(),
            });
            added += 1;
        }
    }
}

/// Classifies a canonical `sabi-cost` bound expression (`O(1)`, `O_amortized(len(x) + log2(n))`,
/// `O(len(a) * len(b))`, `O(len(x)^2)`, `unbounded`) into an [`AsymptoticClass`].
#[must_use]
pub fn classify_asymptotic_bound(raw: &str) -> AsymptoticClass {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unbounded") || trimmed.contains("unbounded") {
        return AsymptoticClass::Unbounded;
    }

    // Strip outer `O(...)`, `O_amortized(...)`, `O_expected(...)`, `Theta(...)`, `Omega(...)`.
    let inner = strip_big_o_wrapper(trimmed);
    let degree = eval_poly_degree(inner);
    match degree {
        PolyDegree::Zero => AsymptoticClass::ConstantZero,
        PolyDegree::Const => AsymptoticClass::Constant,
        PolyDegree::Log => AsymptoticClass::Logarithmic,
        PolyDegree::LinearOrNLogN => AsymptoticClass::LinearOrNLogN,
        PolyDegree::SuperLinear => AsymptoticClass::SuperLinear,
        PolyDegree::Unbounded => AsymptoticClass::Unbounded,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PolyDegree {
    Zero,
    Const,
    Log,
    LinearOrNLogN,
    SuperLinear,
    Unbounded,
}

impl PolyDegree {
    fn add(self, other: Self) -> Self {
        self.max(other)
    }

    fn mul(self, other: Self) -> Self {
        use PolyDegree::{Const, LinearOrNLogN, Log, SuperLinear, Unbounded, Zero};
        match (self, other) {
            (Unbounded, _) | (_, Unbounded) => Unbounded,
            (Zero, _) | (_, Zero) => Zero,
            (Const, x) | (x, Const) => x,
            (Log, Log) => Log,
            (LinearOrNLogN, Log) | (Log, LinearOrNLogN) => LinearOrNLogN,
            (LinearOrNLogN, LinearOrNLogN) | (SuperLinear, _) | (_, SuperLinear) => SuperLinear,
        }
    }

    fn pow(self, exponent: u32) -> Self {
        use PolyDegree::{Const, LinearOrNLogN, Log, SuperLinear, Unbounded, Zero};
        if exponent == 0 {
            return Const;
        }
        if exponent == 1 {
            return self;
        }
        match self {
            Zero => Zero,
            Const => Const,
            Log => Log,
            LinearOrNLogN | SuperLinear => SuperLinear,
            Unbounded => Unbounded,
        }
    }
}

fn strip_big_o_wrapper(s: &str) -> &str {
    let s = s.trim();
    if let Some(open) = s.find('(') {
        let prefix = s[..open].trim();
        let is_big_o = matches!(
            prefix,
            "O" | "O_amortized" | "O_expected" | "O_worst_case" | "Theta" | "Omega"
        );
        if is_big_o && s.ends_with(')') && matching_close_paren(s, open) == Some(s.len() - 1) {
            return s[open + 1..s.len() - 1].trim();
        }
    }
    s
}

fn matching_close_paren(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, ch) in s[open_idx..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(open_idx + idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '<' => depth += 1,
            ')' | ']' | '>' => depth = depth.saturating_sub(1),
            c if c == sep && depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(s[start..].trim());
    parts
}

fn eval_poly_degree(expr: &str) -> PolyDegree {
    let mut s = expr.trim();
    if s.is_empty() {
        return PolyDegree::Zero;
    }
    // Strip redundant outer parentheses.
    while s.starts_with('(') && s.ends_with(')') && matching_close_paren(s, 0) == Some(s.len() - 1) {
        s = s[1..s.len() - 1].trim();
    }

    // Addition: degree(a + b) = max(degree(a), degree(b))
    let sum_parts = split_top_level(s, '+');
    if sum_parts.len() > 1 {
        return sum_parts.into_iter().fold(PolyDegree::Zero, |acc, part| acc.add(eval_poly_degree(part)));
    }

    // Multiplication: degree(a * b) = degree(a) * degree(b)
    let mul_parts = split_top_level(s, '*');
    if mul_parts.len() > 1 {
        return mul_parts.into_iter().fold(PolyDegree::Const, |acc, part| acc.mul(eval_poly_degree(part)));
    }

    // Exponentiation: `base^exp`
    let pow_parts = split_top_level(s, '^');
    if pow_parts.len() == 2 {
        let base_deg = eval_poly_degree(pow_parts[0]);
        if let Ok(exp_num) = pow_parts[1].parse::<u32>() {
            return base_deg.pow(exp_num);
        }
        // Symbolic exponent (e.g. `2^n`): exponential -> SuperLinear
        return PolyDegree::SuperLinear;
    }

    // Function calls: `log2(...)`, `log(...)`, `max(a, b)`, `min(a, b)`, `len(...)`, `val(...)`
    if let Some(open) = s.find('(')
        && s.ends_with(')')
        && matching_close_paren(s, open) == Some(s.len() - 1)
    {
        let name = s[..open].trim();
        let arg = s[open + 1..s.len() - 1].trim();
        match name {
            "log" | "log2" | "ln" => {
                let inner = eval_poly_degree(arg);
                return match inner {
                    PolyDegree::Zero | PolyDegree::Const => PolyDegree::Const,
                    PolyDegree::Unbounded => PolyDegree::Unbounded,
                    _ => PolyDegree::Log,
                };
            }
            "max" | "min" => {
                let args = split_top_level(arg, ',');
                return args.into_iter().fold(PolyDegree::Zero, |acc, a| acc.add(eval_poly_degree(a)));
            }
            "len" | "val" | "cap" | "size" => {
                return PolyDegree::LinearOrNLogN;
            }
            "pow" => {
                let args = split_top_level(arg, ',');
                if args.len() == 2 {
                    let b = eval_poly_degree(args[0]);
                    if let Ok(e) = args[1].parse::<u32>() {
                        return b.pow(e);
                    }
                    return PolyDegree::SuperLinear;
                }
            }
            _ => {}
        }
    }

    // Numeric constants (`0`, `1`, `42`)
    if let Ok(num) = s.parse::<u64>() {
        return if num == 0 { PolyDegree::Zero } else { PolyDegree::Const };
    }

    // Symbolic variable (e.g., `n`, `k`, `m`)
    PolyDegree::LinearOrNLogN
}

fn entry_strength(entry: &CostLedgerEntry) -> u8 {
    match (&entry.proof, entry.assumes.is_empty()) {
        (CostProofMethod::StaticMir { .. }, true) => 4,
        (CostProofMethod::StaticMir { .. }, false) => 3,
        (CostProofMethod::TraitContract, _) => 2,
        (CostProofMethod::TrustedAxiom(_), _) => 1,
        (CostProofMethod::WasmEmpirical, _) => 0,
    }
}

fn strip_frame_prefix(frame_id: &str) -> &str {
    frame_id.split_once(':').map_or(frame_id, |(_, rest)| rest)
}

fn normalize_cost_symbol(symbol: &str) -> String {
    let mut out = String::with_capacity(symbol.len());
    let chars: Vec<char> = symbol.chars().collect();
    let mut idx = 0usize;
    while idx < chars.len() {
        // Normalize lifetime names `'a` -> `'_` so `Since<'a>` matches `Since<'_>`.
        if chars[idx] == '\'' && idx + 1 < chars.len() && (chars[idx + 1].is_alphabetic() || chars[idx + 1] == '_') {
            out.push('\'');
            out.push('_');
            idx += 1;
            while idx < chars.len() && (chars[idx].is_alphanumeric() || chars[idx] == '_') {
                idx += 1;
            }
            continue;
        }
        out.push(chars[idx]);
        idx += 1;
    }
    // Strip inherent `<impl Type>::method` wrappers to `Type::method` when unambiguous.
    if let Some(pos) = out.find("::<impl ")
        && let Some(end) = out[pos + 8..].find(">::")
    {
        let prefix = &out[..pos];
        let inner = &out[pos + 8..pos + 8 + end];
        let tail = &out[pos + 8 + end + 3..];
        if !inner.contains(" for ") {
            return format!("{prefix}::{inner}::{tail}");
        }
    }
    out
}

fn collect_cost_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !path.exists() {
        return Err(format!("cost ledger path does not exist: {}", path.display()));
    }
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if path.is_dir() {
        let entries = fs::read_dir(path)
            .map_err(|error| format!("failed to read cost directory {}: {error}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|error| format!("failed to iterate {}: {error}", path.display()))?;
            let p = entry.path();
            if p.is_file() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.ends_with(".cost.ledger") || name.ends_with(".cost.survey") {
                    out.push(p);
                }
            }
        }
        return Ok(());
    }
    Err(format!("unsupported cost path: {}", path.display()))
}

fn is_survey_file(path: &Path, content: &str) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.ends_with(".cost.survey") {
        return true;
    }
    content.lines().find(|l| !l.trim().is_empty()).is_some_and(|first| !first.starts_with("sabi-cost-ledger"))
}

fn strip_kv(field: &str, key: &str, line_no: usize) -> Result<String, String> {
    let prefix = format!("{key}=");
    let raw = field
        .strip_prefix(&prefix)
        .ok_or_else(|| format!("line {line_no}: expected `{key}=...`, got {field:?}"))?;
    Ok(unescape_field(raw))
}

fn parse_proof_method(raw: &str) -> CostProofMethod {
    if let Some(hash) = raw.strip_prefix("static_mir:") {
        CostProofMethod::StaticMir { certificate_hash: hash.to_owned() }
    } else if raw == "trait_contract" {
        CostProofMethod::TraitContract
    } else if raw == "wasm_empirical" {
        CostProofMethod::WasmEmpirical
    } else if let Some(reason) = raw.strip_prefix("trusted_axiom:") {
        CostProofMethod::TrustedAxiom(reason.to_owned())
    } else {
        CostProofMethod::TrustedAxiom(raw.to_owned())
    }
}

fn parse_cost_span(raw: &str) -> Option<SourceSpan> {
    let trimmed = raw.trim();
    let (file, range) = trimmed.rsplit_once(':')?;
    if file.is_empty() || range.is_empty() {
        return None;
    }
    let (start_line, end_line) = if let Some((s, e)) = range.split_once('-') {
        (s.parse::<u32>().ok()?, e.parse::<u32>().ok()?)
    } else {
        let line = range.parse::<u32>().ok()?;
        (line, line)
    };
    Some(SourceSpan {
        file: file.to_owned(),
        start_line,
        start_column: 1,
        end_line: end_line.max(start_line),
        end_column: 1,
    })
}

fn unescape_field(raw: &str) -> String {
    raw.replace("\\t", "\t").replace("\\n", "\n").replace("\\\\", "\\")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_perf_report(fn_name: &str) -> AttentionReport {
        let mut features = BTreeMap::new();
        features.insert("quadratic_loop_op".to_owned(), 1);
        let span = SourceSpan { file: "demo.rs".to_owned(), start_line: 10, start_column: 1, end_line: 14, end_column: 2 };
        let mut frame = AttentionFrame {
            frame_id: format!("perf:{fn_name}"),
            axis: "performance.quadratic_loop".to_owned(),
            kind: ObligationKind::Concern,
            salience: 71,
            summary: format!("`{fn_name}` executes O(N) op in a loop."),
            regions: vec![Region { symbol: fn_name.to_owned(), ty: "slice::contains".to_owned(), span: span.clone() }],
            compiler_facts: Vec::new(),
            impact_cone: ImpactCone { methods: vec![ConeSymbol { name: fn_name.to_owned(), span: Some(span) }], callers: Vec::new() },
            obligation: Obligation { mode: ObligationMode::JustifyOrRedesign, questions: Vec::new() },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        AttentionReport { crate_name: "demo".to_owned(), analyzed_adts: 1, analyzed_bodies: 2, frames: vec![frame] }
    }

    #[test]
    fn classifies_canonical_sabi_cost_bounds_accurately() {
        assert_eq!(classify_asymptotic_bound("O(0)"), AsymptoticClass::ConstantZero);
        assert_eq!(classify_asymptotic_bound("O(1)"), AsymptoticClass::Constant);
        assert_eq!(classify_asymptotic_bound("O_amortized(1)"), AsymptoticClass::Constant);
        assert_eq!(classify_asymptotic_bound("O_expected(1)"), AsymptoticClass::Constant);
        assert_eq!(classify_asymptotic_bound("O(log2(val(n)))"), AsymptoticClass::Logarithmic);
        assert_eq!(classify_asymptotic_bound("O(len(xs) + len(ys))"), AsymptoticClass::LinearOrNLogN);
        assert_eq!(
            classify_asymptotic_bound("O_amortized(len(self.a) + log2(len(self.b)))"),
            AsymptoticClass::LinearOrNLogN
        );
        assert_eq!(classify_asymptotic_bound("O(len(xs) * log2(len(xs)))"), AsymptoticClass::LinearOrNLogN);
        assert_eq!(classify_asymptotic_bound("O(len(xs) * len(ys))"), AsymptoticClass::SuperLinear);
        assert_eq!(classify_asymptotic_bound("O(len(xs)^2)"), AsymptoticClass::SuperLinear);
        assert_eq!(classify_asymptotic_bound("O(2^val(n))"), AsymptoticClass::SuperLinear);
        assert_eq!(classify_asymptotic_bound("unbounded"), AsymptoticClass::Unbounded);
    }

    #[test]
    fn closed_static_mir_subquadratic_discharges_while_conditional_empirical_and_quadratic_refuse() {
        let ledger_text = "\
sabi-cost-ledger v1
crate\tdemo
fn\tfixed_window\ttime=O(1)\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:abcdef0123456789
fn\tdrain_quad\ttime=O(len(xs) * len(xs))\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:9999888877776666
fn\tcond_fn\ttime=O(1)\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:1111222233334444\tassumes=unknown::helper
fn\temp_fn\ttime=O(len(xs))\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=wasm_empirical
fn\thidden_quad\ttime=O(len(a) * len(b))\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:5555444433332222
";
        let mut evidence = CostEvidence::default();
        evidence.merge_ledger_text(ledger_text).expect("parse ledger");

        let mut reports = vec![
            sample_perf_report("fixed_window"),
            sample_perf_report("drain_quad"),
            sample_perf_report("cond_fn"),
            sample_perf_report("emp_fn"),
        ];
        // Combine into one report so synthesis runs once cleanly.
        let combined = AttentionReport {
            crate_name: "demo".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 5,
            frames: reports.drain(..).flat_map(|r| r.frames).collect(),
        };
        let mut reps = vec![combined];
        let mut discharge_ledger = Ledger::default();
        let summary = apply_cost_evidence(&mut reps, &mut discharge_ledger, &evidence);

        assert_eq!(summary.auto_discharged_frames, vec!["perf:fixed_window"]);
        assert!(discharge_ledger.get("perf:fixed_window").is_some());
        assert!(discharge_ledger.get("perf:drain_quad").is_none(), "proven O(n^2) must NEVER auto-discharge");
        assert!(discharge_ledger.get("perf:cond_fn").is_none(), "conditional assumes= must NEVER auto-discharge");
        assert!(discharge_ledger.get("perf:emp_fn").is_none(), "wasm_empirical must NEVER auto-discharge");
        assert_eq!(summary.confirmed_superlinear_frames, vec!["perf:drain_quad"]);
        assert_eq!(summary.conditional_refused_frames, vec!["perf:cond_fn"]);
        assert_eq!(summary.telemetry_refused_frames, vec!["perf:emp_fn"]);
        assert_eq!(summary.synthesized_cost_frames, vec!["cost:hidden_quad"]);
        assert!(reps[0].frames.iter().any(|f| f.frame_id == "cost:hidden_quad" && f.kind == ObligationKind::FormalFailure));
    }

    #[test]
    fn parses_merged_ledger_per_crate_provenance_and_full_body_spans() {
        let ledger_text = "\
sabi-cost-ledger v1
crate\tresolved
fn\tshared_name\ttime=O(1)\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:1111111111111111\tcrate=crate_a\tspan=src/a.rs:10-20
fn\tshared_name\ttime=O(len(xs) * len(xs))\tspace=O(0)\tallocs=O(0)\talloc_bytes=O(0)\tstack=O(1)\tqualifier=worst_case\tproof=static_mir:2222222222222222\tcrate=crate_b\tspan=src/b.rs:40-58
";
        let mut evidence = CostEvidence::default();
        evidence.merge_ledger_text(ledger_text).expect("parse merged ledger");
        assert_eq!(evidence.entries.len(), 2, "cross-crate FnId collision must preserve both rows");

        let entry_a = evidence.lookup_for_crate("crate_a", "shared_name").expect("crate_a entry");
        assert_eq!(entry_a.time_class(), AsymptoticClass::Constant);
        assert_eq!(entry_a.span.as_ref().map(|s| (s.file.as_str(), s.start_line, s.end_line)), Some(("src/a.rs", 10, 20)));

        // Synthesizing against crate_b should emit `cost:shared_name` WITH exact span `src/b.rs:40-58`!
        let mut reps = vec![AttentionReport {
            crate_name: "crate_b".to_owned(),
            analyzed_adts: 0,
            analyzed_bodies: 1,
            frames: Vec::new(),
        }];
        let mut ledger = Ledger::default();
        let summary = apply_cost_evidence(&mut reps, &mut ledger, &evidence);
        assert_eq!(summary.synthesized_cost_frames, vec!["cost:shared_name"]);
        let fr = &reps[0].frames[0];
        assert_eq!(fr.regions[0].span.file, "src/b.rs");
        assert_eq!(fr.regions[0].span.start_line, 40);
        assert_eq!(fr.regions[0].span.end_line, 58);
    }
}
