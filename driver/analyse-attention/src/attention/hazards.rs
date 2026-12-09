//! Deep MIR hazard extractors: `Drop` hazards, silently discarded I/O/channel `Result`s,
//! quadratic loop operations, `unsafe` escape hatches, and cancel-unsafe mutations across `.await`.

use std::collections::VecDeque;

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::{self as hir, BlockCheckMode, UnsafeSource};
use rustc_hir::intravisit::{self, Visitor};
use rustc_middle::mir::{
    BasicBlock, Body, Local, Operand, ProjectionElem, Rvalue, START_BLOCK, StatementKind, TerminatorKind,
};
use rustc_middle::ty::{self, TyCtxt, TypingEnv};
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

use super::classify::{
    CalleeClass, canonical_def_path, classify_callee, is_async_sync_bridge_callee, is_explicit_panic_callee,
    span_to_source_span,
};

/// Whether a `Drop::drop` hazard is an abort-on-unwind panic or a blocking/lock operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropHazardKind {
    PanicInDrop,
    BlockingInDrop,
}

/// One hazard discovered inside a `Drop::drop` implementation.
#[derive(Clone, Debug)]
pub(crate) struct DropHazardSite {
    pub(crate) drop_fn_def_id: LocalDefId,
    pub(crate) drop_fn_name: String,
    pub(crate) callee_name: String,
    pub(crate) kind: DropHazardKind,
    pub(crate) span: SourceSpan,
}

/// One I/O, durability, or channel-send `Result` silently discarded (`let _ = ...`) without inspection.
#[derive(Clone, Debug)]
pub(crate) struct IgnoredIoResultSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
}

/// One O(N) container operation or whole-collection clone inside a MIR CFG loop.
#[derive(Clone, Debug)]
pub(crate) struct QuadraticLoopSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
}

/// One `unsafe` operation (`transmute`, raw-pointer deref, `from_raw_parts`, or `unsafe impl Send/Sync`).
#[derive(Clone, Debug)]
pub(crate) struct UnsafeBoundarySite {
    pub(crate) owner_def_id: LocalDefId,
    pub(crate) owner_name: String,
    pub(crate) detail: String,
    pub(crate) span: SourceSpan,
}

/// One `async fn` / coroutine that mutates `&mut` state both before and after a `.await` yield point.
#[derive(Clone, Debug)]
pub(crate) struct CancelUnsafeAwaitSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) before_span: SourceSpan,
    pub(crate) yield_span: SourceSpan,
    pub(crate) after_span: SourceSpan,
}

/// One unbounded channel constructor call (`mpsc::channel`, `unbounded_channel`, etc.).
#[derive(Clone, Debug)]
pub(crate) struct UnboundedChannelSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
}

/// One disk rename/write mutation with no `sync_all`/`sync_data` durability call in scope.
#[derive(Clone, Debug)]
pub(crate) struct UnsyncedDiskSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
}

/// One oversized enum (large variant skew) or large async future layout (>= 4096 bytes).
#[derive(Clone, Debug)]
pub(crate) struct OversizedLayoutSite {
    pub(crate) item_def_id: LocalDefId,
    pub(crate) item_name: String,
    pub(crate) size_bytes: u64,
    pub(crate) detail: String,
    pub(crate) span: SourceSpan,
}

/// Crate-wide summary of deep MIR hazards.
#[derive(Clone, Debug, Default)]
pub(crate) struct HazardsSummary {
    pub(crate) drop_hazards: Vec<DropHazardSite>,
    pub(crate) ignored_io_results: Vec<IgnoredIoResultSite>,
    pub(crate) quadratic_loop_ops: Vec<QuadraticLoopSite>,
    pub(crate) unsafe_boundaries: Vec<UnsafeBoundarySite>,
    pub(crate) cancel_unsafe_awaits: Vec<CancelUnsafeAwaitSite>,
    pub(crate) unbounded_channels: Vec<UnboundedChannelSite>,
    pub(crate) unsynced_disk_mutations: Vec<UnsyncedDiskSite>,
    pub(crate) oversized_layouts: Vec<OversizedLayoutSite>,
}

/// Runs all 5 deep MIR hazard extractors in a single pass over local bodies and trait impls.
pub(crate) fn analyze_deep_hazards(tcx: TyCtxt<'_>) -> HazardsSummary {
    let mut summary = HazardsSummary::default();

    // Scan oversized local enums (missing `Box` on large variant) via rustc layout engine.
    scan_oversized_enums(tcx, &mut summary.oversized_layouts);

    // Scan `unsafe impl Send` / `unsafe impl Sync` items.
    for item_id in tcx.hir_crate_items(()).free_items() {
        let local_def_id = item_id.owner_id.def_id;
        if let DefKind::Impl { of_trait: true } = tcx.def_kind(local_def_id) {
            let header = tcx.impl_trait_header(local_def_id.to_def_id());
            if header.safety == rustc_hir::Safety::Unsafe {
                let trait_ref = header.trait_ref.skip_binder();
                let trait_path = tcx.def_path_str(trait_ref.def_id);
                let tail = trait_path.rsplit("::").next().unwrap_or(&trait_path);
                if matches!(tail, "Send" | "Sync") {
                    let self_ty = trait_ref.self_ty();
                    summary.unsafe_boundaries.push(UnsafeBoundarySite {
                        owner_def_id: local_def_id,
                        owner_name: format!("{self_ty}"),
                        detail: format!("`unsafe impl {tail} for {self_ty}` bypasses compiler thread-safety proofs."),
                        span: span_to_source_span(tcx, tcx.def_span(local_def_id.to_def_id())),
                    });
                }
            }
        }
    }

    let body_owners: Vec<LocalDefId> = tcx
        .hir_body_owners()
        .filter(|&def_id| {
            matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
                && tcx.is_mir_available(def_id.to_def_id())
        })
        .collect();

    let direct_sync_fns = collect_transitive_sync_fns(tcx, &body_owners);
    let transitive_linear_scans = collect_transitive_linear_scan_fns(tcx, &body_owners);

    for def_id in body_owners {
        let body = tcx.optimized_mir(def_id.to_def_id());
        let caller_name = tcx.def_path_str(def_id.to_def_id());

        if is_drop_impl_fn(tcx, def_id) {
            scan_drop_hazards(tcx, def_id, &caller_name, body, &mut summary.drop_hazards);
        }

        scan_ignored_io_results(tcx, def_id, &caller_name, body, &mut summary.ignored_io_results);
        scan_quadratic_loops(
            tcx,
            def_id,
            &caller_name,
            body,
            &transitive_linear_scans,
            &mut summary.quadratic_loop_ops,
        );
        scan_unsafe_ops(tcx, def_id, &caller_name, &mut summary.unsafe_boundaries);
        scan_unbounded_channels(tcx, def_id, &caller_name, body, &mut summary.unbounded_channels);
        scan_unsynced_disk_mutations(
            tcx,
            def_id,
            &caller_name,
            body,
            &direct_sync_fns,
            &mut summary.unsynced_disk_mutations,
        );

        if body.coroutine.is_some() {
            scan_oversized_coroutine(tcx, def_id, &caller_name, &mut summary.oversized_layouts);
            scan_cancel_unsafe_await(tcx, def_id, &caller_name, body, &mut summary.cancel_unsafe_awaits);
        }
    }

    summary
}

fn is_drop_impl_fn(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
    if tcx.def_kind(def_id) != DefKind::AssocFn {
        return false;
    }
    let Some(trait_item) = tcx.associated_item(def_id.to_def_id()).trait_item_def_id() else {
        return false;
    };
    let canonical = canonical_def_path(tcx, trait_item);
    canonical.ends_with("::drop::Drop::drop") || tcx.def_path_str(trait_item).ends_with("Drop::drop")
}

fn scan_drop_hazards<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    drop_fn_name: &str,
    body: &Body<'tcx>,
    out: &mut Vec<DropHazardSite>,
) {
    let mut seen = FxHashSet::default();
    for bb_data in body.basic_blocks.iter() {
        if bb_data.is_cleanup {
            continue;
        }
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, fn_span, .. } = &term.kind else { continue };
        let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_did);
        let display = tcx.def_path_str(callee_did);

        let kind = if is_explicit_panic_callee(&canonical, &display) {
            Some(DropHazardKind::PanicInDrop)
        } else if matches!(
            classify_callee(tcx, callee_did),
            CalleeClass::BlockingOrIo | CalleeClass::LockAcquire | CalleeClass::ThreadOrPoolSpawn
        ) || is_async_sync_bridge_callee(&canonical, &display)
        {
            Some(DropHazardKind::BlockingInDrop)
        } else {
            None
        };

        if let Some(hazard_kind) = kind {
            let span = span_to_source_span(tcx, *fn_span);
            if seen.insert((display.clone(), span.start_line)) {
                out.push(DropHazardSite {
                    drop_fn_def_id: def_id,
                    drop_fn_name: drop_fn_name.to_owned(),
                    callee_name: display,
                    kind: hazard_kind,
                    span,
                });
            }
        }
    }
}

fn scan_ignored_io_results<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    caller_name: &str,
    body: &Body<'tcx>,
    out: &mut Vec<IgnoredIoResultSite>,
) {
    // Collect every local that is ever inspected (Discriminant), passed into a call, returned via _0,
    // or copied/moved/borrowed into another assignment.
    let mut used_locals: FxHashSet<Local> = FxHashSet::default();
    used_locals.insert(Local::from_usize(0));

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (_, rvalue) = assign.as_ref();
                collect_rvalue_locals(rvalue, &mut used_locals);
            }
        }
        if let Some(term) = &bb_data.terminator {
            match &term.kind {
                TerminatorKind::Call { func, args, .. } => {
                    collect_operand_local(func, &mut used_locals);
                    for arg in args.iter() {
                        collect_operand_local(&arg.node, &mut used_locals);
                    }
                }
                TerminatorKind::SwitchInt { discr, .. } => {
                    collect_operand_local(discr, &mut used_locals);
                }
                TerminatorKind::Assert { cond, .. } => {
                    collect_operand_local(cond, &mut used_locals);
                }
                TerminatorKind::Yield { value, .. } => {
                    collect_operand_local(value, &mut used_locals);
                }
                _ => {}
            }
        }
    }

    let mut seen = FxHashSet::default();
    for bb_data in body.basic_blocks.iter() {
        if bb_data.is_cleanup {
            continue;
        }
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, destination, fn_span, .. } = &term.kind else { continue };
        if !destination.projection.is_empty() || used_locals.contains(&destination.local) {
            continue;
        }
        let dest_ty = body.local_decls[destination.local].ty;
        if !is_result_ty(tcx, dest_ty) {
            continue;
        }
        let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_did);
        let display = tcx.def_path_str(callee_did);
        if is_critical_result_callee(&canonical, &display) {
            let span = span_to_source_span(tcx, *fn_span);
            if seen.insert((display.clone(), span.start_line)) {
                out.push(IgnoredIoResultSite {
                    caller_def_id: def_id,
                    caller_name: caller_name.to_owned(),
                    callee_name: display,
                    span,
                });
            }
        }
    }
}

/// Computes the fixed-point map of local functions and closures that transitively invoke a
/// linear-time collection operation (such as `slice::contains` or `Vec::remove`) across helper
/// calls and combinator closures.
fn collect_transitive_linear_scan_fns(
    tcx: TyCtxt<'_>,
    body_owners: &[LocalDefId],
) -> FxHashMap<LocalDefId, String> {
    let mut linear_fns: FxHashMap<LocalDefId, String> = FxHashMap::default();
    let mut local_deps: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();

    for &def_id in body_owners {
        let body = tcx.optimized_mir(def_id.to_def_id());
        let mut deps = Vec::new();
        for bb_data in body.basic_blocks.iter() {
            if bb_data.is_cleanup {
                continue;
            }
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind
                    && let (_, Rvalue::Aggregate(kind, _)) = assign.as_ref()
                    && let rustc_middle::mir::AggregateKind::Closure(c_did, _) = kind.as_ref()
                    && let Some(local_c) = c_did.as_local()
                {
                    deps.push(local_c);
                }
            }
            let Some(term) = &bb_data.terminator else { continue };
            let TerminatorKind::Call { func, .. } = &term.kind else { continue };
            let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
            if let Some(local_callee) = callee_did.as_local() {
                deps.push(local_callee);
            }
            let canonical = canonical_def_path(tcx, callee_did);
            let display = tcx.def_path_str(callee_did);
            if is_linear_op_in_loop_callee(&canonical, &display) {
                linear_fns.entry(def_id).or_insert(display);
            }
        }
        if !deps.is_empty() {
            local_deps.insert(def_id, deps);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for (&def_id, deps) in &local_deps {
            if linear_fns.contains_key(&def_id) {
                continue;
            }
            if let Some(underlying) = deps.iter().find_map(|dep| linear_fns.get(dep)).cloned() {
                linear_fns.insert(def_id, underlying);
                changed = true;
            }
        }
    }
    linear_fns
}

fn scan_quadratic_loops<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    caller_name: &str,
    body: &Body<'tcx>,
    transitive_linear_scans: &FxHashMap<LocalDefId, String>,
    out: &mut Vec<QuadraticLoopSite>,
) {
    let loop_blocks = compute_natural_loop_blocks(body);
    if loop_blocks.is_empty() {
        return;
    }

    let mut seen = FxHashSet::default();
    for bb in loop_blocks {
        let bb_data = &body.basic_blocks[bb];
        if bb_data.is_cleanup {
            continue;
        }
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, fn_span, .. } = &term.kind else { continue };
        let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_did);
        let display = tcx.def_path_str(callee_did);
        let matched_callee = if is_linear_op_in_loop_callee(&canonical, &display) {
            Some(display)
        } else if let Some(local_callee) = callee_did.as_local()
            && let Some(underlying) = transitive_linear_scans.get(&local_callee)
        {
            Some(format!("{display} -> {underlying}"))
        } else {
            None
        };
        if let Some(callee_label) = matched_callee {
            let span = span_to_source_span(tcx, *fn_span);
            if seen.insert((callee_label.clone(), span.start_line)) {
                out.push(QuadraticLoopSite {
                    caller_def_id: def_id,
                    caller_name: caller_name.to_owned(),
                    callee_name: callee_label,
                    span,
                });
            }
        }
    }
}

struct UnsafeBlockCollector {
    spans: Vec<rustc_span::Span>,
}

impl<'hir> Visitor<'hir> for UnsafeBlockCollector {
    fn visit_block(&mut self, block: &'hir hir::Block<'hir>) {
        if matches!(block.rules, BlockCheckMode::UnsafeBlock(UnsafeSource::UserProvided)) {
            self.spans.push(block.span);
        }
        intravisit::walk_block(self, block);
    }
}

/// Returns `true` when `span` was synthesized by an external macro (such as `pin_project!`)
/// or a `#[derive(...)]` macro rather than user-written code or a local `macro_rules!` helper.
fn is_external_macro_or_derive(span: rustc_span::Span) -> bool {
    if !span.from_expansion() {
        return false;
    }
    let expn = span.ctxt().outer_expn_data();
    if matches!(
        expn.kind,
        rustc_span::ExpnKind::Macro(rustc_span::MacroKind::Derive, _)
    ) {
        return true;
    }
    match expn.macro_def_id {
        Some(macro_did) => !macro_did.is_local(),
        None => true,
    }
}

fn scan_unsafe_ops<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    caller_name: &str,
    out: &mut Vec<UnsafeBoundarySite>,
) {
    let mut seen_lines = FxHashSet::default();

    // Flag user-written `unsafe fn` declarations explicitly, skipping external macro/derive codegen.
    let def_raw_span = tcx.def_span(def_id.to_def_id());
    if !is_external_macro_or_derive(def_raw_span)
        && let Some(sig) = tcx.hir_node_by_def_id(def_id).fn_sig()
        && sig.header.is_unsafe()
    {
        let span = span_to_source_span(tcx, def_raw_span);
        if seen_lines.insert(span.start_line) {
            out.push(UnsafeBoundarySite {
                owner_def_id: def_id,
                owner_name: caller_name.to_owned(),
                detail: format!("`{caller_name}` is declared `unsafe fn` and imposes caller-upheld safety invariants."),
                span,
            });
        }
    }

    // Visit the HIR body (never touching compiler-synthesized `ElaborateBoxDerefs` or inlined stdlib MIR).
    let Some(hir_body) = tcx.hir_maybe_body_owned_by(def_id) else {
        return;
    };
    let mut collector = UnsafeBlockCollector { spans: Vec::new() };
    collector.visit_body(hir_body);
    for raw_span in collector.spans {
        if is_external_macro_or_derive(raw_span) {
            continue;
        }
        let span = span_to_source_span(tcx, raw_span);
        if seen_lines.insert(span.start_line) {
            out.push(UnsafeBoundarySite {
                owner_def_id: def_id,
                owner_name: caller_name.to_owned(),
                detail: format!("`{caller_name}` contains a user-written `unsafe {{ ... }}` block."),
                span,
            });
        }
    }
}

fn scan_cancel_unsafe_await<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    caller_name: &str,
    body: &Body<'tcx>,
    out: &mut Vec<CancelUnsafeAwaitSite>,
) {
    if body.coroutine_layout_raw().is_none() {
        return;
    }

    // Lowered async coroutines dispatch on `discriminant(*_coroutine)` in START_BLOCK:
    // state 0 = Unresumed (before first `.await`), states >= 3 = Suspend0.. (resuming after `.await`).
    let Some(start_term) = &body.basic_blocks[START_BLOCK].terminator else {
        return;
    };
    let TerminatorKind::SwitchInt { targets, .. } = &start_term.kind else {
        return;
    };
    let mut unresumed_bb: Option<BasicBlock> = None;
    let mut resume_bbs: Vec<BasicBlock> = Vec::new();
    for (val, target_bb) in targets.iter() {
        if val == 0 {
            unresumed_bb = Some(target_bb);
        } else if val >= 3 {
            resume_bbs.push(target_bb);
        }
    }
    let Some(unresumed_start) = unresumed_bb else {
        return;
    };
    if resume_bbs.is_empty() {
        return;
    }

    // Identify `&mut T` locals pointing to user state (excluding the coroutine itself and `task::Context`).
    let mut mut_ref_locals: FxHashSet<Local> = FxHashSet::default();
    for (local, decl) in body.local_decls.iter_enumerated() {
        if let ty::Ref(_, inner, ty::Mutability::Mut) = decl.ty.kind() {
            if matches!(inner.kind(), ty::Coroutine(_, _)) {
                continue;
            }
            let inner_str = format!("{inner}");
            if inner_str.contains("task::Context") || inner_str.contains("Future") {
                continue;
            }
            mut_ref_locals.insert(local);
        }
    }
    if mut_ref_locals.is_empty() {
        return;
    }

    let mut mutating_bb: FxHashMap<BasicBlock, SourceSpan> = FxHashMap::default();
    let mut suspend_bb: FxHashMap<BasicBlock, SourceSpan> = FxHashMap::default();
    for (bb, bb_data) in body.basic_blocks.iter_enumerated() {
        if bb_data.is_cleanup {
            continue;
        }
        for stmt in &bb_data.statements {
            match &stmt.kind {
                StatementKind::Assign(assign) => {
                    let (lhs, _) = assign.as_ref();
                    if mut_ref_locals.contains(&lhs.local)
                        && lhs.projection.iter().any(|p| matches!(p, ProjectionElem::Deref))
                    {
                        mutating_bb
                            .entry(bb)
                            .or_insert_with(|| span_to_source_span(tcx, stmt.source_info.span));
                    }
                }
                StatementKind::SetDiscriminant { variant_index, .. } if variant_index.as_u32() >= 3 => {
                    suspend_bb
                        .entry(bb)
                        .or_insert_with(|| span_to_source_span(tcx, stmt.source_info.span));
                }
                _ => {}
            }
        }
        if let Some(term) = &bb_data.terminator
            && let TerminatorKind::Call { func, args, fn_span, .. } = &term.kind
            && let Some(callee_did) = resolve_call_target_did(body, func)
        {
            let canonical = canonical_def_path(tcx, callee_did);
            let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());
            let is_mut_op = matches!(
                tail,
                "insert" | "remove" | "push" | "push_back" | "pop" | "pop_front" | "clear" | "retain" | "set"
            );
            let touches_mut_ref = args.first().is_some_and(|arg| match arg.node {
                Operand::Copy(place) | Operand::Move(place) => mut_ref_locals.contains(&place.local),
                _ => false,
            });
            if is_mut_op && touches_mut_ref {
                mutating_bb.entry(bb).or_insert_with(|| span_to_source_span(tcx, *fn_span));
            }
        }
    }

    if mutating_bb.is_empty() || suspend_bb.is_empty() {
        return;
    }

    let mut succs: FxHashMap<BasicBlock, Vec<BasicBlock>> = FxHashMap::default();
    let mut preds: FxHashMap<BasicBlock, Vec<BasicBlock>> = FxHashMap::default();
    for (bb, bb_data) in body.basic_blocks.iter_enumerated() {
        if bb_data.is_cleanup {
            continue;
        }
        if let Some(term) = &bb_data.terminator {
            for succ in term.successors() {
                if !body.basic_blocks[succ].is_cleanup {
                    succs.entry(bb).or_default().push(succ);
                    preds.entry(succ).or_default().push(bb);
                }
            }
        }
    }

    let resume_set: FxHashSet<BasicBlock> = resume_bbs.iter().copied().collect();

    // Collect blocks reachable from Unresumed(0) without entering resume arms, and the suspend blocks they reach.
    let mut unresumed_reachable = FxHashSet::default();
    let mut reached_suspends: Vec<(BasicBlock, SourceSpan)> = Vec::new();
    let mut queue = VecDeque::new();
    queue.push_back(unresumed_start);
    unresumed_reachable.insert(unresumed_start);
    while let Some(cur) = queue.pop_front() {
        if resume_set.contains(&cur) {
            continue;
        }
        if let Some(sp) = suspend_bb.get(&cur) {
            reached_suspends.push((cur, sp.clone()));
            continue;
        }
        if let Some(nexts) = succs.get(&cur) {
            for &next in nexts {
                if unresumed_reachable.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }

    // Walk BACKWARD from each reached suspend block (within Unresumed(0)) so only mutations strictly
    // BEFORE `.await` count—never mutations on the `Poll::Ready` fast path after `.await`!
    let mut before_span: Option<SourceSpan> = None;
    let mut yield_span: Option<SourceSpan> = None;
    'suspend_search: for (susp_bb, susp_sp) in reached_suspends {
        let mut back_vis = FxHashSet::default();
        let mut back_q = VecDeque::new();
        back_vis.insert(susp_bb);
        back_q.push_back(susp_bb);
        while let Some(cur) = back_q.pop_front() {
            if let Some(sp) = mutating_bb.get(&cur) {
                before_span = Some(sp.clone());
                yield_span = Some(susp_sp);
                break 'suspend_search;
            }
            if cur == unresumed_start {
                continue;
            }
            if let Some(ps) = preds.get(&cur) {
                for &p in ps {
                    if unresumed_reachable.contains(&p) && back_vis.insert(p) {
                        back_q.push_back(p);
                    }
                }
            }
        }
    }

    let (Some(before_sp), Some(yield_sp)) = (before_span, yield_span) else {
        return;
    };

    // Check Resume(>=3) phase: does any resume arm also mutate user `&mut` state after `.await`?
    let mut after_span: Option<SourceSpan> = None;
    let mut r_visited = FxHashSet::default();
    let mut r_queue = VecDeque::new();
    for rb in resume_bbs {
        if r_visited.insert(rb) {
            r_queue.push_back(rb);
        }
    }
    while let Some(cur) = r_queue.pop_front() {
        if let Some(sp) = mutating_bb.get(&cur) {
            after_span = Some(sp.clone());
            break;
        }
        if let Some(nexts) = succs.get(&cur) {
            for &next in nexts {
                if r_visited.insert(next) {
                    r_queue.push_back(next);
                }
            }
        }
    }

    if let Some(after_sp) = after_span {
        out.push(CancelUnsafeAwaitSite {
            caller_def_id: def_id,
            caller_name: caller_name.to_owned(),
            before_span: before_sp,
            yield_span: yield_sp,
            after_span: after_sp,
        });
    }
}

fn compute_natural_loop_blocks(body: &Body<'_>) -> FxHashSet<BasicBlock> {
    let mut preds: FxHashMap<BasicBlock, Vec<BasicBlock>> = FxHashMap::default();
    let mut succs: FxHashMap<BasicBlock, Vec<BasicBlock>> = FxHashMap::default();
    for (bb, data) in body.basic_blocks.iter_enumerated() {
        if data.is_cleanup {
            continue;
        }
        if let Some(term) = &data.terminator {
            for succ in term.successors() {
                if !body.basic_blocks[succ].is_cleanup {
                    succs.entry(bb).or_default().push(succ);
                    preds.entry(succ).or_default().push(bb);
                }
            }
        }
    }

    // DFS to discover back-edges (u -> v where v is an active ancestor of u).
    let mut state: FxHashMap<BasicBlock, u8> = FxHashMap::default();
    let mut back_edges: Vec<(BasicBlock, BasicBlock)> = Vec::new();
    let mut stack: Vec<(BasicBlock, usize)> = vec![(START_BLOCK, 0)];
    state.insert(START_BLOCK, 1);

    while let Some((node, idx)) = stack.last_mut() {
        let cur = *node;
        let nexts = succs.get(&cur).map_or(&[][..], Vec::as_slice);
        if *idx < nexts.len() {
            let next = nexts[*idx];
            *idx += 1;
            match state.get(&next).copied().unwrap_or(0) {
                0 => {
                    state.insert(next, 1);
                    stack.push((next, 0));
                }
                1 => {
                    back_edges.push((cur, next));
                }
                _ => {}
            }
        } else {
            state.insert(cur, 2);
            stack.pop();
        }
    }

    let mut loop_blocks = FxHashSet::default();
    for (latch, header) in back_edges {
        loop_blocks.insert(header);
        if loop_blocks.insert(latch) {
            let mut work = VecDeque::new();
            work.push_back(latch);
            while let Some(cur) = work.pop_front() {
                if let Some(ps) = preds.get(&cur) {
                    for &p in ps {
                        if loop_blocks.insert(p) {
                            work.push_back(p);
                        }
                    }
                }
            }
        }
    }
    loop_blocks
}

fn is_result_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: rustc_middle::ty::Ty<'tcx>) -> bool {
    if let ty::Adt(adt_def, _) = ty.kind() {
        let path = tcx.def_path_str(adt_def.did());
        path.ends_with("::Result") || path == "Result"
    } else {
        false
    }
}

fn is_critical_result_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    let is_io_or_channel = canonical.contains("::io::")
        || canonical.contains("::fs::")
        || canonical.contains("::net::")
        || canonical.contains("::sync::mpsc::")
        || canonical.contains("::sync::oneshot::")
        || canonical.contains("::sync::broadcast::")
        || display.contains("Write::write")
        || display.contains("Write::flush")
        || display.contains("File::sync")
        || display.contains("Sender::send")
        || display.contains("Sender::try_send");
    is_io_or_channel
        && matches!(
            tail,
            "write"
                | "write_all"
                | "flush"
                | "sync_all"
                | "sync_data"
                | "rename"
                | "create_dir_all"
                | "send"
                | "try_send"
                | "send_timeout"
                | "shutdown"
        )
}

fn is_linear_op_in_loop_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    let is_vec_shift = matches!(tail, "remove" | "insert" | "retain")
        && (canonical.contains("::vec::") || display.contains("Vec::<") || display.contains("Vec::"));
    let is_linear_contains = tail == "contains"
        && (canonical.contains("::slice::")
            || canonical.contains("::vec::")
            || display.contains("slice::")
            || display.contains("[T]>::contains"));
    let is_collection_clone = tail == "clone"
        && (display.contains("Vec<")
            || display.contains("HashMap<")
            || display.contains("BTreeMap<")
            || display.contains("HashSet<")
            || display.contains("BTreeSet<")
            || display.contains("VecDeque<"));
    is_vec_shift || is_linear_contains || is_collection_clone
}

fn collect_operand_local(op: &Operand<'_>, out: &mut FxHashSet<Local>) {
    match op {
        Operand::Copy(place) | Operand::Move(place) => {
            out.insert(place.local);
        }
        Operand::Constant(_) | Operand::RuntimeChecks(_) => {}
    }
}

fn collect_rvalue_locals(rvalue: &Rvalue<'_>, out: &mut FxHashSet<Local>) {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Repeat(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
            collect_operand_local(op, out);
        }
        Rvalue::Ref(_, _, place)
        | Rvalue::RawPtr(_, place)
        | Rvalue::Discriminant(place)
        | Rvalue::CopyForDeref(place) => {
            out.insert(place.local);
        }
        Rvalue::BinaryOp(_, pair) => {
            collect_operand_local(&pair.0, out);
            collect_operand_local(&pair.1, out);
        }
        Rvalue::Aggregate(_, ops) => {
            for op in ops.iter() {
                collect_operand_local(op, out);
            }
        }
        _ => {}
    }
}

fn resolve_call_target_did<'tcx>(body: &Body<'tcx>, func: &Operand<'tcx>) -> Option<DefId> {
    let ty = match func {
        Operand::Constant(box_const) => box_const.ty(),
        Operand::Copy(place) | Operand::Move(place) => body.local_decls[place.local].ty,
        Operand::RuntimeChecks(_) => return None,
    };
    if let ty::FnDef(def_id, _) = ty.kind() { Some(*def_id) } else { None }
}


fn scan_unbounded_channels<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    caller_name: &str,
    body: &Body<'tcx>,
    out: &mut Vec<UnboundedChannelSite>,
) {
    let mut seen = FxHashSet::default();
    for bb_data in body.basic_blocks.iter() {
        if bb_data.is_cleanup {
            continue;
        }
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, fn_span, .. } = &term.kind else { continue };
        let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_did);
        let display = tcx.def_path_str(callee_did);
        let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

        let is_unbounded = (tail == "channel" && canonical.starts_with("std::sync::mpsc::"))
            || tail == "unbounded_channel"
            || (tail == "unbounded"
                && (canonical.contains("channel") || canonical.contains("mpsc") || canonical.starts_with("flume::")));
        if is_unbounded {
            let span = span_to_source_span(tcx, *fn_span);
            if seen.insert((display.clone(), span.start_line)) {
                out.push(UnboundedChannelSite {
                    caller_def_id: def_id,
                    caller_name: caller_name.to_owned(),
                    callee_name: display,
                    span,
                });
            }
        }
    }
}

fn is_sync_callee(tcx: TyCtxt<'_>, callee_did: DefId, transitive_sync_fns: &FxHashSet<LocalDefId>) -> bool {
    if let Some(local_did) = callee_did.as_local()
        && transitive_sync_fns.contains(&local_did)
    {
        return true;
    }
    let canonical = canonical_def_path(tcx, callee_did);
    let display = tcx.def_path_str(callee_did);
    let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());
    matches!(tail, "sync_all" | "sync_data") || display.contains("sync_all") || display.contains("sync_data")
}

fn block_constructs_sync_closure(
    bb_data: &rustc_middle::mir::BasicBlockData<'_>,
    transitive_sync_fns: &FxHashSet<LocalDefId>,
) -> bool {
    for stmt in &bb_data.statements {
        if let StatementKind::Assign(assign) = &stmt.kind
            && let (_, Rvalue::Aggregate(kind, _)) = assign.as_ref()
            && let rustc_middle::mir::AggregateKind::Closure(c_did, _) = kind.as_ref()
            && let Some(local_c) = c_did.as_local()
            && transitive_sync_fns.contains(&local_c)
        {
            return true;
        }
    }
    false
}

/// Computes the fixed-point set of local functions and closures that transitively invoke
/// `sync_all` or `sync_data` across direct calls and combinator closures (e.g. `.and_then(|()| sync_dir(..))`).
fn collect_transitive_sync_fns(tcx: TyCtxt<'_>, body_owners: &[LocalDefId]) -> FxHashSet<LocalDefId> {
    let mut sync_fns = FxHashSet::default();
    let mut local_deps: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();

    for &def_id in body_owners {
        let body = tcx.optimized_mir(def_id.to_def_id());
        let mut deps = Vec::new();
        for bb_data in body.basic_blocks.iter() {
            if bb_data.is_cleanup {
                continue;
            }
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind
                    && let (_, Rvalue::Aggregate(kind, _)) = assign.as_ref()
                    && let rustc_middle::mir::AggregateKind::Closure(c_did, _) = kind.as_ref()
                    && let Some(local_c) = c_did.as_local()
                {
                    deps.push(local_c);
                }
            }
            let Some(term) = &bb_data.terminator else { continue };
            let TerminatorKind::Call { func, .. } = &term.kind else { continue };
            let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
            if let Some(local_callee) = callee_did.as_local() {
                deps.push(local_callee);
            }
            let canonical = canonical_def_path(tcx, callee_did);
            let display = tcx.def_path_str(callee_did);
            let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());
            if matches!(tail, "sync_all" | "sync_data")
                || display.contains("sync_all")
                || display.contains("sync_data")
            {
                sync_fns.insert(def_id);
            }
        }
        if !deps.is_empty() {
            local_deps.insert(def_id, deps);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for (&def_id, deps) in &local_deps {
            if sync_fns.contains(&def_id) {
                continue;
            }
            if deps.iter().any(|dep| sync_fns.contains(dep)) {
                sync_fns.insert(def_id);
                changed = true;
            }
        }
    }

    sync_fns
}

fn parent_syncs_after_closure(
    tcx: TyCtxt<'_>,
    closure_def_id: LocalDefId,
    transitive_sync_fns: &FxHashSet<LocalDefId>,
) -> bool {
    let mut current = closure_def_id;
    while tcx.def_kind(current) == DefKind::Closure {
        let parent_did = tcx.parent(current.to_def_id());
        if !tcx.is_mir_available(parent_did) {
            return false;
        }
        let parent_body = tcx.optimized_mir(parent_did);

        let mut closure_bbs = Vec::new();
        for (bb, bb_data) in parent_body.basic_blocks.iter_enumerated() {
            if bb_data.is_cleanup {
                continue;
            }
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind
                    && let (_, Rvalue::Aggregate(kind, _)) = assign.as_ref()
                    && let rustc_middle::mir::AggregateKind::Closure(c_did, _) = kind.as_ref()
                    && *c_did == current.to_def_id()
                {
                    closure_bbs.push(bb);
                }
            }
        }

        let mut visited = FxHashSet::default();
        let mut queue = VecDeque::new();
        for bb in closure_bbs {
            if visited.insert(bb) {
                queue.push_back(bb);
            }
        }
        while let Some(cur) = queue.pop_front() {
            let bb_data = &parent_body.basic_blocks[cur];
            if bb_data.is_cleanup {
                continue;
            }
            if block_constructs_sync_closure(bb_data, transitive_sync_fns) {
                return true;
            }
            if let Some(term) = &bb_data.terminator {
                if let TerminatorKind::Call { func, .. } = &term.kind
                    && let Some(callee_did) = resolve_call_target_did(parent_body, func)
                    && is_sync_callee(tcx, callee_did, transitive_sync_fns)
                {
                    return true;
                }
                for succ in term.successors() {
                    if !parent_body.basic_blocks[succ].is_cleanup && visited.insert(succ) {
                        queue.push_back(succ);
                    }
                }
            }
        }

        let Some(parent_local) = parent_did.as_local() else {
            break;
        };
        current = parent_local;
    }
    false
}

fn scan_unsynced_disk_mutations<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    caller_name: &str,
    body: &Body<'tcx>,
    transitive_sync_fns: &FxHashSet<LocalDefId>,
    out: &mut Vec<UnsyncedDiskSite>,
) {
    let mut disk_muts: Vec<(String, SourceSpan)> = Vec::new();
    let mut has_sync = false;

    for bb_data in body.basic_blocks.iter() {
        if bb_data.is_cleanup {
            continue;
        }
        if block_constructs_sync_closure(bb_data, transitive_sync_fns) {
            has_sync = true;
        }
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, fn_span, .. } = &term.kind else { continue };
        let Some(callee_did) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_did);
        let display = tcx.def_path_str(callee_did);
        let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

        if is_sync_callee(tcx, callee_did, transitive_sync_fns) {
            has_sync = true;
        } else if matches!(tail, "rename")
            && (canonical.starts_with("std::fs::") || canonical.starts_with("tokio::fs::"))
        {
            disk_muts.push((display, span_to_source_span(tcx, *fn_span)));
        }
    }

    if !disk_muts.is_empty()
        && !has_sync
        && !parent_syncs_after_closure(tcx, def_id, transitive_sync_fns)
    {
        for (callee_name, span) in disk_muts {
            out.push(UnsyncedDiskSite {
                caller_def_id: def_id,
                caller_name: caller_name.to_owned(),
                callee_name,
                span,
            });
        }
    }
}

fn scan_oversized_enums(tcx: TyCtxt<'_>, out: &mut Vec<OversizedLayoutSite>) {
    for item_id in tcx.hir_crate_items(()).free_items() {
        let local_def_id = item_id.owner_id.def_id;
        if tcx.def_kind(local_def_id) != DefKind::Enum {
            continue;
        }
        let generics = tcx.generics_of(local_def_id.to_def_id());
        if generics.requires_monomorphization(tcx) {
            continue;
        }
        let ty = tcx.type_of(local_def_id.to_def_id()).skip_binder();
        let typing_env = TypingEnv::post_analysis(tcx, local_def_id.to_def_id());
        let Ok(layout) = tcx.layout_of(typing_env.as_query_input(ty)) else {
            continue;
        };
        let total_bytes = layout.size.bytes();
        if total_bytes < 512 {
            continue;
        }
        let adt_def = tcx.adt_def(local_def_id.to_def_id());
        if adt_def.variants().len() < 2 {
            continue;
        }
        // Compute per-variant payload sizes to spot huge unboxed variant skew.
        let mut variant_sizes: Vec<u64> = Vec::new();
        for variant in adt_def.variants() {
            let mut sum = 0u64;
            for field in &variant.fields {
                let f_ty = tcx.type_of(field.did).skip_binder();
                if let Ok(fl) = tcx.layout_of(typing_env.as_query_input(f_ty)) {
                    sum = sum.saturating_add(fl.size.bytes());
                }
            }
            variant_sizes.push(sum);
        }
        variant_sizes.sort_unstable();
        let max_v = variant_sizes.last().copied().unwrap_or(0);
        let median_v = variant_sizes[variant_sizes.len() / 2];
        if max_v >= 512 && (median_v == 0 || max_v >= median_v.saturating_mul(4)) {
            let name = tcx.def_path_str(local_def_id.to_def_id());
            out.push(OversizedLayoutSite {
                item_def_id: local_def_id,
                item_name: name.clone(),
                size_bytes: total_bytes,
                detail: format!(
                    "enum `{name}` is {total_bytes} bytes (largest variant {max_v} bytes vs median {median_v} bytes; consider `Box<T>` on the large variant)."
                ),
                span: span_to_source_span(tcx, tcx.def_span(local_def_id.to_def_id())),
            });
        }
    }
}

fn scan_oversized_coroutine(
    tcx: TyCtxt<'_>,
    def_id: LocalDefId,
    caller_name: &str,
    out: &mut Vec<OversizedLayoutSite>,
) {
    let generics = tcx.generics_of(def_id.to_def_id());
    if generics.requires_monomorphization(tcx) {
        return;
    }
    let ty = tcx.type_of(def_id.to_def_id()).skip_binder();
    let typing_env = TypingEnv::post_analysis(tcx, def_id.to_def_id());
    let Ok(layout) = tcx.layout_of(typing_env.as_query_input(ty)) else {
        return;
    };
    let size_bytes = layout.size.bytes();
    if size_bytes >= 4096 {
        out.push(OversizedLayoutSite {
            item_def_id: def_id,
            item_name: caller_name.to_owned(),
            size_bytes,
            detail: format!(
                "async coroutine `{caller_name}` has a {size_bytes}-byte stack/future layout (>= 4096 bytes; consider `Box::pin` or shrinking state held across `.await`)."
            ),
            span: span_to_source_span(tcx, tcx.source_span(def_id)),
        });
    }
}
