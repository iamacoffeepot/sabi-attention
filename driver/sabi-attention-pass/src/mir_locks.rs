//! MIR control-flow guard-liveness, loop/alloc compounding, and call-graph analysis.

use super::classify::{
    is_async_sync_bridge_callee, is_explicit_panic_callee, is_ptr_eq_callee, is_timeout_or_deadline_callee,
    is_unbounded_io_wait_callee,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_middle::mir::{
    BasicBlock, Body, Local, Operand, Place, ProjectionElem, Rvalue, START_BLOCK, StatementKind, TerminatorKind,
};
use rustc_middle::ty::{self, Ty, TyCtxt, TypingEnv};
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

use super::blocking::Blocking;
use super::classify::{
    AdtInventory, CalleeClass, call_receiver, canonical_def_path, classify_callee, is_alloc_callee, is_iterator_loop_callee,
    is_non_trivial_drop, is_owned_guard_wrapper_ty, is_owned_lock_guard_ty, span_to_source_span,
};

/// One lock critical-section finding discovered in a MIR body.
#[derive(Clone, Debug)]
pub(crate) struct CriticalSectionFinding {
    pub(crate) owner_adt: Option<LocalDefId>,
    pub(crate) field_name: Option<String>,
    pub(crate) method_name: String,
    pub(crate) acquire_span: SourceSpan,
    pub(crate) nested_locks: Vec<(String, SourceSpan)>,
    pub(crate) lock_order_edges: Vec<LockOrderEdge>,
    pub(crate) blocking_or_external_calls: Vec<(String, SourceSpan)>,
    pub(crate) loops_under_lock: Vec<(String, SourceSpan)>,
    pub(crate) allocs_under_lock: Vec<(String, SourceSpan)>,
    pub(crate) panics_under_lock: Vec<(String, SourceSpan)>,
    pub(crate) non_trivial_drops: Vec<(String, SourceSpan)>,
    pub(crate) short_in_memory_calls: Vec<String>,
}

/// One thread or global pool spawn discovered in a MIR body.
#[derive(Clone, Debug)]
pub(crate) struct ThreadSpawnSite {
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
}

/// One sync/async runtime bridge (`block_on` / `block_in_place`) discovered in a MIR body.
#[derive(Clone, Debug)]
pub(crate) struct RuntimeBridgeSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
    pub(crate) ptr_eq_spans: Vec<SourceSpan>,
}

/// One blocking network/DNS/process wait discovered in a MIR body with no timeout or deadline.
#[derive(Clone, Debug)]
pub(crate) struct UnboundedWaitSite {
    pub(crate) caller_def_id: LocalDefId,
    pub(crate) caller_name: String,
    pub(crate) callee_name: String,
    pub(crate) span: SourceSpan,
}

/// One directed lock-acquisition edge (`outer_lock -> inner_lock`) observed while holding a guard.
#[derive(Clone, Debug)]
pub(crate) struct LockOrderEdge {
    pub(crate) outer_lock: String,
    pub(crate) inner_lock: String,
    pub(crate) method_def_id: LocalDefId,
    pub(crate) method_name: String,
    pub(crate) span: SourceSpan,
}

/// Static AB-BA lock-order inversion cycle discovered across crate MIR bodies.
#[derive(Clone, Debug)]
pub(crate) struct LockOrderInversionCycle {
    pub(crate) lock_a: String,
    pub(crate) lock_b: String,
    pub(crate) ab_method_def_id: LocalDefId,
    pub(crate) ab_method: String,
    pub(crate) ab_span: SourceSpan,
    pub(crate) ba_method: String,
    pub(crate) ba_span: SourceSpan,
}

/// Complete MIR analysis results for the crate.
#[derive(Clone, Debug)]
pub(crate) struct MirSummary {
    pub(crate) analyzed_bodies: u64,
    pub(crate) findings: Vec<CriticalSectionFinding>,
    pub(crate) thread_spawns: Vec<ThreadSpawnSite>,
    pub(crate) runtime_bridges: Vec<RuntimeBridgeSite>,
    pub(crate) unbounded_waits: Vec<UnboundedWaitSite>,
    pub(crate) lock_order_inversions: Vec<LockOrderInversionCycle>,
    pub(crate) callers_of: FxHashMap<LocalDefId, FxHashSet<LocalDefId>>,
    pub(crate) adt_methods: FxHashMap<LocalDefId, FxHashSet<LocalDefId>>,
}

/// Runs interprocedural call-graph + guard-liveness analysis across all local MIR bodies.
///
/// `blocking` comes with what the crates this one depends on were found to do, and leaves with this crate's functions in
/// it too.
pub(crate) fn analyze_crate_mir(tcx: TyCtxt<'_>, adts: &AdtInventory, blocking: &mut Blocking) -> MirSummary {
    let body_owners: Vec<LocalDefId> = tcx
        .hir_body_owners()
        .filter(|&def_id| {
            matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
                && tcx.is_mir_available(def_id.to_def_id())
        })
        .collect();

    let mut callers_of: FxHashMap<LocalDefId, FxHashSet<LocalDefId>> = FxHashMap::default();
    let mut callees_of: FxHashMap<LocalDefId, FxHashSet<LocalDefId>> = FxHashMap::default();
    let mut direct_blocking_local: FxHashMap<LocalDefId, String> = FxHashMap::default();
    let mut adt_methods: FxHashMap<LocalDefId, FxHashSet<LocalDefId>> = FxHashMap::default();
    let mut thread_spawns = Vec::new();
    let mut raw_bridges: Vec<(LocalDefId, bool, Vec<(String, SourceSpan)>)> = Vec::new();
    let mut raw_unbounded_waits: Vec<(LocalDefId, Vec<(String, SourceSpan)>)> = Vec::new();
    let mut child_closures: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();
    let mut block_in_place_closures: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut calls_try_current: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut calls_runtime_flavor: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut calls_block_in_place: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut direct_ptr_eq_spans: FxHashMap<LocalDefId, Vec<SourceSpan>> = FxHashMap::default();
    let mut direct_has_timeout: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut makes_sockets_nonblocking = false;

    for &def_id in &body_owners {
        let body = tcx.optimized_mir(def_id.to_def_id());
        record_adt_membership(tcx, def_id, body, adts, &mut adt_methods);
        if tcx.def_kind(def_id) == DefKind::AssocFn {
            if let Some(trait_item) = tcx.associated_item(def_id.to_def_id()).trait_item_def_id() {
                if let Some(local_trait_fn) = trait_item.as_local() {
                    callees_of.entry(local_trait_fn).or_default().insert(def_id);
                    callers_of.entry(def_id).or_default().insert(local_trait_fn);
                }
            }
        }

        let mut body_bridges: Vec<(String, SourceSpan)> = Vec::new();
        let mut body_unbounded_waits: Vec<(String, SourceSpan)> = Vec::new();

        for bb_data in body.basic_blocks.iter() {
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind
                    && let (_, Rvalue::Aggregate(kind, _)) = assign.as_ref()
                    && let rustc_middle::mir::AggregateKind::Closure(c_did, _) = kind.as_ref()
                    && let Some(local_c) = c_did.as_local()
                {
                    child_closures.entry(def_id).or_default().push(local_c);
                }
            }

            let Some(terminator) = &bb_data.terminator else { continue };
            let TerminatorKind::Call { func, args, fn_span, .. } = &terminator.kind else { continue };
            let Some(callee_def_id) = resolve_call_target(tcx, body, func) else { continue };

            let canonical = canonical_def_path(tcx, callee_def_id);
            let display = tcx.def_path_str(callee_def_id);
            let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

            if is_async_sync_bridge_callee(&canonical, &display) {
                body_bridges.push((display.clone(), span_to_source_span(tcx, *fn_span)));
                if tail == "block_in_place" {
                    calls_block_in_place.insert(def_id);
                    for arg in args {
                        let arg_ty = arg.node.ty(body, tcx);
                        match arg_ty.kind() {
                            ty::Closure(c_did, _) | ty::FnDef(c_did, _) => {
                                if let Some(local_c) = c_did.as_local() {
                                    block_in_place_closures.insert(local_c);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            if tail == "try_current" && (canonical.contains("tokio") || display.contains("Handle::try_current")) {
                calls_try_current.insert(def_id);
            }
            if tail == "runtime_flavor" && (canonical.contains("tokio") || display.contains("runtime_flavor")) {
                calls_runtime_flavor.insert(def_id);
            }
            if is_ptr_eq_callee(&canonical, &display) {
                direct_ptr_eq_spans
                    .entry(def_id)
                    .or_default()
                    .push(span_to_source_span(tcx, *fn_span));
            }
            makes_sockets_nonblocking |= tail == "set_nonblocking";
            if is_timeout_or_deadline_callee(&canonical, &display) {
                direct_has_timeout.insert(def_id);
            }
            if is_unbounded_io_wait_callee(&canonical, &display) {
                body_unbounded_waits.push((display.clone(), span_to_source_span(tcx, *fn_span)));
            }

            let class = classify_callee(tcx, callee_def_id, call_receiver(tcx, func.ty(body, tcx)));
            match class {
                CalleeClass::LocalFunction => {
                    if let Some(local_callee) = callee_def_id.as_local() {
                        callers_of.entry(local_callee).or_default().insert(def_id);
                        callees_of.entry(def_id).or_default().insert(local_callee);
                    }
                }
                CalleeClass::BlockingOrIo => {
                    direct_blocking_local.entry(def_id).or_insert_with(|| display.clone());
                }
                CalleeClass::ExternalCall => {
                    if let Some(operation) = blocking.reached_by(tcx, callee_def_id) {
                        direct_blocking_local.entry(def_id).or_insert_with(|| operation.to_owned());
                    }
                }
                CalleeClass::ThreadOrPoolSpawn => {
                    thread_spawns.push(ThreadSpawnSite {
                        caller_name: tcx.def_path_str(def_id.to_def_id()),
                        callee_name: canonical_def_path(tcx, callee_def_id),
                        span: span_to_source_span(tcx, *fn_span),
                    });
                }
                CalleeClass::LockAcquire | CalleeClass::GuardInternal | CalleeClass::ShortInMemory => {}
            }
        }
        if !body_unbounded_waits.is_empty() {
            raw_unbounded_waits.push((def_id, body_unbounded_waits));
        }
        if !body_bridges.is_empty() {
            raw_bridges.push((def_id, body.coroutine.is_some(), body_bridges));
        }
    }

    // Interprocedural propagation of runtime_flavor, ptr_eq, and timeout guards across local callees
    // and child closures (so `.map(|c| c.runtime_flavor())` and timeout helpers close frames cleanly).
    let mut has_runtime_flavor = calls_runtime_flavor.clone();
    let mut has_timeout_set = direct_has_timeout.clone();
    let mut transitive_ptr_eq = direct_ptr_eq_spans.clone();

    let mut changed = true;
    while changed {
        changed = false;
        for &def_id in &body_owners {
            let mut linked: Vec<LocalDefId> = Vec::new();
            if let Some(cs) = child_closures.get(&def_id) {
                linked.extend(cs.iter().copied());
            }
            if let Some(callees) = callees_of.get(&def_id) {
                linked.extend(callees.iter().copied());
            }
            for dep in linked {
                if has_runtime_flavor.contains(&dep) && has_runtime_flavor.insert(def_id) {
                    changed = true;
                }
                if has_timeout_set.contains(&dep) && has_timeout_set.insert(def_id) {
                    changed = true;
                }
                if let Some(dep_spans) = transitive_ptr_eq.get(&dep).cloned() {
                    let entry = transitive_ptr_eq.entry(def_id).or_default();
                    let before_len = entry.len();
                    for sp in dep_spans {
                        if !entry.contains(&sp) {
                            entry.push(sp);
                        }
                    }
                    if entry.len() != before_len {
                        changed = true;
                    }
                }
            }
        }
    }

    let mut unbounded_waits = Vec::new();
    for (def_id, waits) in raw_unbounded_waits {
        if has_timeout_set.contains(&def_id) {
            continue;
        }
        let caller_name = tcx.def_path_str(def_id.to_def_id());
        for (callee_name, span) in waits {
            // A crate that makes its sockets non-blocking polls them: accepting answers at once.
            if makes_sockets_nonblocking && callee_name.ends_with("::accept") {
                continue;
            }
            unbounded_waits.push(UnboundedWaitSite {
                caller_def_id: def_id,
                caller_name: caller_name.clone(),
                callee_name,
                span,
            });
        }
    }

    let mut runtime_bridges = Vec::new();
    for (def_id, is_coroutine, bridges) in raw_bridges {
        // Closures passed directly to `tokio::task::block_in_place(move || handle.block_on(..))`
        // are already moved off the async worker thread by their enclosing `block_in_place` call.
        if block_in_place_closures.contains(&def_id) {
            continue;
        }
        let ptr_eq_spans = transitive_ptr_eq.get(&def_id).cloned().unwrap_or_default();
        let properly_guarded = !is_coroutine
            && calls_try_current.contains(&def_id)
            && has_runtime_flavor.contains(&def_id)
            && calls_block_in_place.contains(&def_id)
            && ptr_eq_spans.is_empty();
        if properly_guarded {
            continue;
        }
        let caller_name = tcx.def_path_str(def_id.to_def_id());
        for (callee_name, span) in bridges {
            runtime_bridges.push(RuntimeBridgeSite {
                caller_def_id: def_id,
                caller_name: caller_name.clone(),
                callee_name,
                span,
                ptr_eq_spans: ptr_eq_spans.clone(),
            });
        }
    }

    blocking.follow_callers(&callees_of, direct_blocking_local);

    let lockers = lock_helpers(tcx, &body_owners, adts);
    let mut findings = Vec::new();
    for &def_id in &body_owners {
        let body = tcx.optimized_mir(def_id.to_def_id());
        let body_findings = analyze_body_guards(tcx, def_id, body, blocking, &lockers, adts);
        for finding in &body_findings {
            if let Some(owner) = finding.owner_adt {
                if tcx.def_kind(def_id) == DefKind::AssocFn {
                    adt_methods.entry(owner).or_default().insert(def_id);
                }
            }
        }
        findings.extend(body_findings);
    }

    let lock_order_inversions = detect_lock_order_inversions(&findings);

    MirSummary {
        analyzed_bodies: u64::try_from(body_owners.len()).unwrap_or(u64::MAX),
        findings,
        thread_spawns,
        runtime_bridges,
        unbounded_waits,
        lock_order_inversions,
        callers_of,
        adt_methods,
    }
}

fn record_adt_membership(
    tcx: TyCtxt<'_>,
    def_id: LocalDefId,
    body: &Body<'_>,
    adts: &AdtInventory,
    adt_methods: &mut FxHashMap<LocalDefId, FxHashSet<LocalDefId>>,
) {
    if tcx.def_kind(def_id) != DefKind::AssocFn {
        return;
    }
    for arg_local in body.args_iter() {
        let ty = body.local_decls[arg_local].ty.peel_refs();
        if let ty::Adt(adt_def, _) = ty.kind() {
            if let Some(local_adt) = adt_def.did().as_local() {
                if adts.by_def_id.contains_key(&local_adt) {
                    adt_methods.entry(local_adt).or_default().insert(def_id);
                }
            }
        }
    }
}

/// The functions that take a lock and hand its guard to their caller (`fn state(&self) -> MutexGuard<'_, State>`), each
/// with the field whose lock it is.
type LockHelpers = FxHashMap<LocalDefId, Option<(LocalDefId, String)>>;

fn lock_helpers(tcx: TyCtxt<'_>, body_owners: &[LocalDefId], adts: &AdtInventory) -> LockHelpers {
    let mut helpers = LockHelpers::default();
    for &function in body_owners {
        let body = tcx.optimized_mir(function.to_def_id());
        if !is_thread_lock_guard(tcx, body.return_ty()) {
            continue;
        }
        let sources = collect_local_sources(body);
        let field = body.basic_blocks.iter().find_map(|data| {
            let TerminatorKind::Call { func, args, .. } = &data.terminator.as_ref()?.kind else {
                return None;
            };
            let callee = resolve_call_target(tcx, body, func)?;
            if classify_callee(tcx, callee, None) != CalleeClass::LockAcquire {
                return None;
            }
            trace_receiver_field(body, &args.first()?.node, &sources, adts)
        });
        helpers.insert(function, field);
    }
    helpers
}

/// Whether `ty` is the guard of a lock other threads wait for, or a wrapper that holds one.
fn is_thread_lock_guard<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match ty.ty_adt_def() {
        Some(adt_def) if matches!(tcx.item_name(adt_def.did()).as_str(), "Ref" | "RefMut") => false,
        _ => is_owned_lock_guard_ty(tcx, ty) || is_owned_guard_wrapper_ty(tcx, ty),
    }
}

/// Whether a call takes a lock: one of the standard library's, or a function of this crate that hands back the guard.
fn takes_lock(tcx: TyCtxt<'_>, callee: DefId, lockers: &LockHelpers) -> bool {
    classify_callee(tcx, callee, None) == CalleeClass::LockAcquire
        || callee.as_local().is_some_and(|callee| lockers.contains_key(&callee))
}

/// How a report names a call that blocks or starts a thread, and through which operation when it is not the call itself;
/// `None` for a call that is not known to.
fn blocking_call<'tcx>(
    tcx: TyCtxt<'tcx>,
    callee: DefId,
    receiver: Option<Ty<'tcx>>,
    blocking: &Blocking,
) -> Option<String> {
    let display = tcx.def_path_str(callee);
    match classify_callee(tcx, callee, receiver) {
        CalleeClass::BlockingOrIo | CalleeClass::ThreadOrPoolSpawn => Some(display),
        CalleeClass::ExternalCall | CalleeClass::LocalFunction => {
            blocking.reached_by(tcx, callee).map(|operation| format!("{display} (calls {operation})"))
        }
        CalleeClass::LockAcquire | CalleeClass::GuardInternal | CalleeClass::ShortInMemory => None,
    }
}

fn analyze_body_guards<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    body: &Body<'tcx>,
    blocking: &Blocking,
    lockers: &LockHelpers,
    adts: &AdtInventory,
) -> Vec<CriticalSectionFinding> {
    let typing_env = TypingEnv::post_analysis(tcx, def_id.to_def_id());
    let method_name = tcx.def_path_str(def_id.to_def_id());
    let assignments = collect_local_sources(body);
    let body_discriminants = collect_unique_discriminants(body);
    let back_edges = find_cfg_back_edges(body);

    let mut findings = Vec::new();
    for (bb, bb_data) in body.basic_blocks.iter_enumerated() {
        let Some(terminator) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, args, destination, target, fn_span, .. } = &terminator.kind else {
            continue;
        };
        let Some(callee_def_id) = resolve_call_target(tcx, body, func) else { continue };
        if !takes_lock(tcx, callee_def_id, lockers) {
            continue;
        }

        let Some(next_bb) = *target else { continue };
        let of_helper = callee_def_id.as_local().and_then(|callee| lockers.get(&callee)).cloned().flatten();
        let receiver_owner = of_helper.or_else(|| {
            args.first().and_then(|arg| trace_receiver_field(body, &arg.node, &assignments, adts))
        });
        let (owner_adt, field_name) = match receiver_owner {
            Some((adt, field)) => (Some(adt), Some(field)),
            None => (infer_single_adt_from_args(body, adts), None),
        };

        let mut nested_locks = Vec::new();
        let mut lock_order_edges = Vec::new();
        let mut blocking_or_external_calls = Vec::new();
        let mut loops_under_lock = Vec::new();
        let mut allocs_under_lock = Vec::new();
        let mut panics_under_lock = Vec::new();
        let mut non_trivial_drops = Vec::new();
        let mut short_in_memory_calls = Vec::new();
        let mut seen_events: BTreeSet<String> = BTreeSet::new();
        let mut waits_for_change = false;

        // Forward dataflow separating owned guard locals (`live_guards`) from un-unwrapped
        // guard wrappers (`live_wrappers`: `LockResult`, `ControlFlow`, `Option`).
        // Critical-section events are only recorded when at least one owned guard is live.
        let dest_ty = body.local_decls[destination.local].ty;
        let mut initial_guards = BTreeSet::new();
        let mut initial_wrappers = BTreeSet::new();
        if is_owned_lock_guard_ty(tcx, dest_ty) {
            initial_guards.insert(destination.local);
        } else if is_owned_guard_wrapper_ty(tcx, dest_ty) {
            initial_wrappers.insert(destination.local);
        }

        let mut queue: VecDeque<(BasicBlock, BTreeSet<Local>, BTreeSet<Local>)> = VecDeque::new();
        let mut visited: BTreeSet<(BasicBlock, Vec<Local>, Vec<Local>)> = BTreeSet::new();
        if !initial_guards.is_empty() || !initial_wrappers.is_empty() {
            queue.push_back((next_bb, initial_guards, initial_wrappers));
        }

        while let Some((cur_bb, mut live_guards, mut live_wrappers)) = queue.pop_front() {
            if cur_bb == bb || (live_guards.is_empty() && live_wrappers.is_empty()) {
                continue;
            }
            let data = &body.basic_blocks[cur_bb];
            if data.is_cleanup {
                continue;
            }
            let state_key = (
                cur_bb,
                live_guards.iter().copied().collect::<Vec<_>>(),
                live_wrappers.iter().copied().collect::<Vec<_>>(),
            );
            if visited.len() > 2048 || !visited.insert(state_key) {
                continue;
            }

            let mut local_discriminants: FxHashMap<Local, Local> = FxHashMap::default();
            for stmt in &data.statements {
                match &stmt.kind {
                    StatementKind::Assign(assign) => {
                        let (lhs, rvalue) = assign.as_ref();
                        if !lhs.projection.is_empty() {
                            continue;
                        }
                        if let Rvalue::Discriminant(place) = rvalue {
                            if place.projection.is_empty() {
                                local_discriminants.insert(lhs.local, place.local);
                            }
                            live_guards.remove(&lhs.local);
                            live_wrappers.remove(&lhs.local);
                            continue;
                        }

                        let lhs_ty = body.local_decls[lhs.local].ty;
                        let mut transferred = false;

                        if let Rvalue::Use(Operand::Move(src_place), _) = rvalue {
                            if src_place.projection.is_empty() {
                                if live_guards.remove(&src_place.local) || live_wrappers.remove(&src_place.local) {
                                    transferred = true;
                                }
                            } else if live_wrappers.contains(&src_place.local)
                                && (is_owned_lock_guard_ty(tcx, lhs_ty) || is_owned_guard_wrapper_ty(tcx, lhs_ty))
                            {
                                // Extracting `Ok(guard)` / `Continue(guard)` / `Some(guard)` from
                                // a wrapper transfers ownership out of the wrapper.
                                live_wrappers.remove(&src_place.local);
                                transferred = true;
                            } else if live_guards.contains(&src_place.local) && is_owned_lock_guard_ty(tcx, lhs_ty) {
                                live_guards.remove(&src_place.local);
                                transferred = true;
                            }
                        } else if let Rvalue::Aggregate(_, fields) = rvalue {
                            for op in fields.iter() {
                                if let Operand::Move(src_place) = op {
                                    if src_place.projection.is_empty()
                                        && (live_guards.remove(&src_place.local)
                                            || live_wrappers.remove(&src_place.local))
                                    {
                                        transferred = true;
                                    }
                                }
                            }
                        }

                        if transferred {
                            if is_owned_lock_guard_ty(tcx, lhs_ty) {
                                live_guards.insert(lhs.local);
                            } else if is_owned_guard_wrapper_ty(tcx, lhs_ty) {
                                live_wrappers.insert(lhs.local);
                            }
                        } else {
                            live_guards.remove(&lhs.local);
                            live_wrappers.remove(&lhs.local);
                        }
                    }
                    StatementKind::StorageDead(local) => {
                        live_guards.remove(local);
                        live_wrappers.remove(local);
                    }
                    _ => {}
                }
            }

            if live_guards.is_empty() && live_wrappers.is_empty() {
                continue;
            }

            let has_live_guard = !live_guards.is_empty();
            let Some(term) = &data.terminator else { continue };
            match &term.kind {
                TerminatorKind::Drop { place, target: drop_target, .. } => {
                    if place.projection.is_empty()
                        && (live_guards.remove(&place.local) || live_wrappers.remove(&place.local))
                    {
                        if !live_guards.is_empty() && back_edges.contains(&(cur_bb, *drop_target)) {
                            record_cfg_loop(tcx, term.source_info.span, &mut seen_events, &mut loops_under_lock);
                        }
                        if !live_guards.is_empty() || !live_wrappers.is_empty() {
                            queue.push_back((*drop_target, live_guards, live_wrappers));
                        }
                        continue;
                    }

                    if has_live_guard {
                        let dropped_ty = place.ty(&body.local_decls, tcx).ty;
                        if is_non_trivial_drop(tcx, typing_env, dropped_ty) {
                            let ty_str = format!("{dropped_ty}");
                            let drop_span = span_to_source_span(tcx, term.source_info.span);
                            if seen_events.insert(format!("drop:{ty_str}")) {
                                non_trivial_drops.push((ty_str, drop_span));
                            }
                        }
                        if back_edges.contains(&(cur_bb, *drop_target)) {
                            record_cfg_loop(tcx, term.source_info.span, &mut seen_events, &mut loops_under_lock);
                        }
                    }
                    queue.push_back((*drop_target, live_guards, live_wrappers));
                }
                TerminatorKind::Call {
                    func: inner_func,
                    args: inner_args,
                    destination: inner_dest,
                    target: call_target,
                    fn_span: inner_span,
                    ..
                } => {
                    let moved_tracked_in = inner_args.iter().any(|arg| {
                        match arg.node {
                            Operand::Move(place) if place.projection.is_empty() => {
                                live_guards.contains(&place.local) || live_wrappers.contains(&place.local)
                            }
                            Operand::Move(place) => {
                                live_wrappers.contains(&place.local)
                                    && is_owned_lock_guard_ty(tcx, place.ty(&body.local_decls, tcx).ty)
                            }
                            _ => false,
                        }
                    });

                    if moved_tracked_in {
                        if has_live_guard {
                            if let Some(inner_def_id) = resolve_call_target(tcx, body, inner_func) {
                                let inner_display = tcx.def_path_str(inner_def_id);
                                let call_span = span_to_source_span(tcx, *inner_span);
                                let receiver = call_receiver(tcx, inner_func.ty(body, tcx));
                                // A condition variable lets go of the lock whose guard it is given.
                                let lets_go = is_condvar_wait(tcx, inner_def_id);
                                waits_for_change |= lets_go;
                                if !lets_go
                                    && let Some(called) = blocking_call(tcx, inner_def_id, receiver, blocking)
                                    && seen_events.insert(format!("ext:{inner_display}"))
                                {
                                    blocking_or_external_calls.push((called, call_span));
                                }
                            }
                        }
                        for arg in inner_args.iter() {
                            if let Operand::Move(place) = arg.node {
                                if place.projection.is_empty() {
                                    live_guards.remove(&place.local);
                                    live_wrappers.remove(&place.local);
                                } else if live_wrappers.contains(&place.local)
                                    && is_owned_lock_guard_ty(tcx, place.ty(&body.local_decls, tcx).ty)
                                {
                                    live_wrappers.remove(&place.local);
                                }
                            }
                        }
                        let inner_dest_ty = body.local_decls[inner_dest.local].ty;
                        if is_owned_lock_guard_ty(tcx, inner_dest_ty) {
                            live_guards.insert(inner_dest.local);
                        } else if is_owned_guard_wrapper_ty(tcx, inner_dest_ty) {
                            live_wrappers.insert(inner_dest.local);
                        }
                        if let Some(next) = *call_target {
                            if !live_guards.is_empty() && back_edges.contains(&(cur_bb, next)) {
                                record_cfg_loop(tcx, *inner_span, &mut seen_events, &mut loops_under_lock);
                            }
                            if !live_guards.is_empty() || !live_wrappers.is_empty() {
                                queue.push_back((next, live_guards, live_wrappers));
                            }
                        }
                        continue;
                    }

                    if has_live_guard {
                        if let Some(inner_def_id) = resolve_call_target(tcx, body, inner_func) {
                            let canonical = canonical_def_path(tcx, inner_def_id);
                            let inner_display = tcx.def_path_str(inner_def_id);
                            let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());
                            let receiver = call_receiver(tcx, inner_func.ty(body, tcx));
                            let inner_class = classify_callee(tcx, inner_def_id, receiver);
                            let call_span = span_to_source_span(tcx, *inner_span);

                            if is_explicit_panic_callee(&canonical, &inner_display) {
                                if seen_events.insert(format!("panic:{inner_display}:{}", call_span.start_line)) {
                                    panics_under_lock.push((inner_display.clone(), call_span.clone()));
                                }
                            }

                            match inner_class {
                                _ if takes_lock(tcx, inner_def_id, lockers) => {
                                    if seen_events.insert(format!("nested:{inner_display}:{}", call_span.start_line)) {
                                        if let (Some(o_adt), Some(o_field)) = (owner_adt, field_name.as_deref())
                                            && let Some((i_adt, i_field)) = inner_def_id
                                                .as_local()
                                                .and_then(|callee| lockers.get(&callee))
                                                .cloned()
                                                .flatten()
                                                .or_else(|| {
                                                    let receiver = inner_args.first()?;
                                                    trace_receiver_field(body, &receiver.node, &assignments, adts)
                                                })
                                        {
                                            let outer_key = format!("{}::{o_field}", tcx.def_path_str(o_adt.to_def_id()));
                                            let inner_key = format!("{}::{i_field}", tcx.def_path_str(i_adt.to_def_id()));
                                            if outer_key != inner_key {
                                                lock_order_edges.push(LockOrderEdge {
                                                    outer_lock: outer_key,
                                                    inner_lock: inner_key,
                                                    method_def_id: def_id,
                                                    method_name: method_name.clone(),
                                                    span: call_span.clone(),
                                                });
                                            }
                                        }
                                        nested_locks.push((inner_display, call_span));
                                    }
                                }
                                CalleeClass::BlockingOrIo
                                | CalleeClass::ThreadOrPoolSpawn
                                | CalleeClass::ExternalCall
                                | CalleeClass::LocalFunction => {
                                    if let Some(called) = blocking_call(tcx, inner_def_id, receiver, blocking) {
                                        if seen_events.insert(format!("ext:{inner_display}")) {
                                            blocking_or_external_calls.push((called, call_span));
                                        }
                                    } else if seen_events.insert(format!("short:{inner_display}")) {
                                        short_in_memory_calls.push(inner_display);
                                    }
                                }
                                CalleeClass::ShortInMemory => {
                                    if is_iterator_loop_callee(&canonical, &inner_display, tail) {
                                        if seen_events.insert(format!("loop:{inner_display}:{}", call_span.start_line)) {
                                            loops_under_lock.push((inner_display, call_span));
                                        }
                                    } else if is_alloc_callee(&canonical, &inner_display, tail) {
                                        if seen_events.insert(format!("alloc:{inner_display}:{}", call_span.start_line)) {
                                            allocs_under_lock.push((inner_display, call_span));
                                        }
                                    } else if seen_events.insert(format!("short:{inner_display}")) {
                                        short_in_memory_calls.push(inner_display);
                                    }
                                }
                                CalleeClass::GuardInternal | CalleeClass::LockAcquire => {}
                            }
                        }
                    }

                    if let Some(next) = *call_target {
                        if has_live_guard && back_edges.contains(&(cur_bb, next)) {
                            record_cfg_loop(tcx, *inner_span, &mut seen_events, &mut loops_under_lock);
                        }
                        queue.push_back((next, live_guards, live_wrappers));
                    }
                }
                TerminatorKind::SwitchInt { discr, targets } => {
                    let wrapper_switch = operand_local(discr).and_then(|discr_local| {
                        let source_local = local_discriminants
                            .get(&discr_local)
                            .or_else(|| body_discriminants.get(&discr_local))
                            .copied()?;
                        if !live_wrappers.contains(&source_local) {
                            return None;
                        }
                        let guard_discrs =
                            guard_bearing_discriminants(tcx, body.local_decls[source_local].ty);
                        if guard_discrs.is_empty() {
                            return None;
                        }
                        Some((source_local, guard_discrs))
                    });

                    if let Some((wrapper_local, guard_discrs)) = wrapper_switch {
                        let mut matched_guard_discrs = FxHashSet::default();
                        for (val, target_bb) in targets.iter() {
                            let mut next_wrappers = live_wrappers.clone();
                            if guard_discrs.contains(&val) {
                                matched_guard_discrs.insert(val);
                            } else {
                                next_wrappers.remove(&wrapper_local);
                            }
                            if has_live_guard && back_edges.contains(&(cur_bb, target_bb)) {
                                record_cfg_loop(tcx, term.source_info.span, &mut seen_events, &mut loops_under_lock);
                            }
                            if !live_guards.is_empty() || !next_wrappers.is_empty() {
                                queue.push_back((target_bb, live_guards.clone(), next_wrappers));
                            }
                        }

                        let otherwise_bb = targets.otherwise();
                        let mut otherwise_wrappers = live_wrappers.clone();
                        if matched_guard_discrs.len() == guard_discrs.len() {
                            otherwise_wrappers.remove(&wrapper_local);
                        }
                        if has_live_guard && back_edges.contains(&(cur_bb, otherwise_bb)) {
                            record_cfg_loop(tcx, term.source_info.span, &mut seen_events, &mut loops_under_lock);
                        }
                        if !live_guards.is_empty() || !otherwise_wrappers.is_empty() {
                            queue.push_back((otherwise_bb, live_guards, otherwise_wrappers));
                        }
                    } else {
                        for succ in term.successors() {
                            if has_live_guard && back_edges.contains(&(cur_bb, succ)) {
                                record_cfg_loop(tcx, term.source_info.span, &mut seen_events, &mut loops_under_lock);
                            }
                            queue.push_back((succ, live_guards.clone(), live_wrappers.clone()));
                        }
                    }
                }
                _ => {
                    for succ in term.successors() {
                        if has_live_guard && back_edges.contains(&(cur_bb, succ)) {
                            record_cfg_loop(tcx, term.source_info.span, &mut seen_events, &mut loops_under_lock);
                        }
                        queue.push_back((succ, live_guards.clone(), live_wrappers.clone()));
                    }
                }
            }
        }

        // A loop around a wait turns once for each time it is woken, and holds the lock for none of the waiting.
        if waits_for_change {
            loops_under_lock.retain(|(what, _)| what != CFG_LOOP);
        }

        findings.push(CriticalSectionFinding {
            owner_adt,
            field_name,
            method_name: method_name.clone(),
            acquire_span: span_to_source_span(tcx, *fn_span),
            nested_locks,
            lock_order_edges,
            blocking_or_external_calls,
            loops_under_lock,
            allocs_under_lock,
            panics_under_lock,
            non_trivial_drops,
            short_in_memory_calls,
        });
    }

    if let Some(layout) = body.coroutine_layout_raw() {
        detect_coroutine_guards_across_await(
            tcx,
            def_id,
            body,
            layout,
            blocking,
            adts,
            &mut findings,
        );
    }

    findings
}

/// Inspects rustc's post-`StateTransform` `CoroutineLayout` to prove whether any owned lock guard
/// is saved across an `.await` / yield suspension point, and scans post-resume blocks referencing
/// saved guard fields for blocking/external calls.
fn detect_coroutine_guards_across_await<'tcx>(
    tcx: TyCtxt<'tcx>,
    _def_id: LocalDefId,
    body: &Body<'tcx>,
    layout: &rustc_middle::mir::CoroutineLayout<'tcx>,
    blocking: &Blocking,
    adts: &AdtInventory,
    findings: &mut Vec<CriticalSectionFinding>,
) {
    let mut await_spans: Vec<(String, SourceSpan)> = Vec::new();
    let mut seen_lines: BTreeSet<u32> = BTreeSet::new();
    let mut saved_guard_fields: BTreeSet<usize> = BTreeSet::new();

    for (variant_idx, fields) in layout.variant_fields.iter_enumerated() {
        for (field_idx, &saved_local) in fields.iter_enumerated() {
            let saved_ty = layout.field_tys[saved_local].ty;
            if is_owned_lock_guard_ty(tcx, saved_ty) {
                saved_guard_fields.insert(field_idx.as_usize());
                let span = span_to_source_span(tcx, layout.variant_source_info[variant_idx].span);
                if seen_lines.insert(span.start_line) {
                    await_spans.push((format!("async .await suspension point (holds `{saved_ty}`)"), span));
                }
            }
        }
    }

    if await_spans.is_empty() {
        return;
    }

    // Collect post-.await blocking/external calls executed in blocks reachable from any statement
    // referencing a saved guard field in the coroutine state (`*_1`).
    let mut post_await_blocking: Vec<(String, SourceSpan)> = Vec::new();
    let mut seen_post: BTreeSet<String> = BTreeSet::new();
    let mut guard_using_bbs: VecDeque<BasicBlock> = VecDeque::new();
    let mut visited_post: BTreeSet<BasicBlock> = BTreeSet::new();

    for (bb, data) in body.basic_blocks.iter_enumerated() {
        if data.is_cleanup {
            continue;
        }
        let mut uses_saved_guard = false;
        for stmt in &data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (_, rvalue) = assign.as_ref();
                if rvalue_refs_saved_guard(body, tcx, rvalue, &saved_guard_fields) {
                    uses_saved_guard = true;
                    break;
                }
            }
        }
        if uses_saved_guard {
            guard_using_bbs.push_back(bb);
        }
    }

    while let Some(bb) = guard_using_bbs.pop_front() {
        if !visited_post.insert(bb) {
            continue;
        }
        let data = &body.basic_blocks[bb];
        if data.is_cleanup {
            continue;
        }
        let Some(term) = &data.terminator else { continue };
        match &term.kind {
            TerminatorKind::Drop { place, .. } => {
                let dropped_ty = place.ty(&body.local_decls, tcx).ty;
                if is_owned_lock_guard_ty(tcx, dropped_ty) {
                    continue;
                }
            }
            TerminatorKind::Call { func, target, fn_span, .. } => {
                if let Some(callee_def_id) = resolve_call_target(tcx, body, func) {
                    let call_span = span_to_source_span(tcx, *fn_span);
                    let receiver = call_receiver(tcx, func.ty(body, tcx));
                    if let Some(called) = blocking_call(tcx, callee_def_id, receiver, blocking)
                        && seen_post.insert(called.clone())
                    {
                        post_await_blocking.push((called, call_span));
                    }
                }
                if let Some(next) = *target {
                    guard_using_bbs.push_back(next);
                }
                continue;
            }
            _ => {}
        }
        for succ in term.successors() {
            guard_using_bbs.push_back(succ);
        }
    }

    if let Some(first_finding) = findings.first_mut() {
        first_finding.blocking_or_external_calls.extend(await_spans);
        first_finding.blocking_or_external_calls.extend(post_await_blocking);
    } else {
        let owner_adt = infer_single_adt_from_args(body, adts);
        let method_name = tcx.def_path_str(body.source.def_id());
        let acquire_span = await_spans[0].1.clone();
        let mut blocking = await_spans;
        blocking.extend(post_await_blocking);
        findings.push(CriticalSectionFinding {
            owner_adt,
            field_name: None,
            method_name,
            acquire_span,
            nested_locks: Vec::new(),
            lock_order_edges: Vec::new(),
            blocking_or_external_calls: blocking,
            loops_under_lock: Vec::new(),
            allocs_under_lock: Vec::new(),
            panics_under_lock: Vec::new(),
            non_trivial_drops: Vec::new(),
            short_in_memory_calls: Vec::new(),
        });
    }
}

fn rvalue_refs_saved_guard<'tcx>(
    body: &Body<'tcx>,
    tcx: TyCtxt<'tcx>,
    rvalue: &Rvalue<'tcx>,
    saved_fields: &BTreeSet<usize>,
) -> bool {
    let place = match rvalue {
        Rvalue::Ref(_, _, p) | Rvalue::RawPtr(_, p) | Rvalue::CopyForDeref(p) => Some(*p),
        Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _) => Some(*p),
        _ => None,
    };
    let Some(place) = place else { return false };
    if place.local != Local::from_usize(1) {
        return false;
    }
    let ty = place.ty(&body.local_decls, tcx).ty;
    if is_owned_lock_guard_ty(tcx, ty) {
        return true;
    }
    place.projection.iter().any(|elem| {
        matches!(elem, ProjectionElem::Field(idx, field_ty) if saved_fields.contains(&idx.as_usize()) && is_owned_lock_guard_ty(tcx, field_ty))
    })
}

/// How a report names a loop that is written out, and is no iterator's.
const CFG_LOOP: &str = "MIR CFG loop";

fn is_condvar_wait(tcx: TyCtxt<'_>, callee: DefId) -> bool {
    let display = tcx.def_path_str(callee);
    display.contains("Condvar::wait")
}

fn record_cfg_loop(
    tcx: TyCtxt<'_>,
    span: rustc_span::Span,
    seen_events: &mut BTreeSet<String>,
    loops_under_lock: &mut Vec<(String, SourceSpan)>,
) {
    let loop_span = span_to_source_span(tcx, span);
    if seen_events.insert(format!("cfg_loop:{}", loop_span.start_line)) {
        loops_under_lock.push((CFG_LOOP.to_owned(), loop_span));
    }
}

/// Computes DFS back-edges `(latch, header)` in the normal (non-cleanup) MIR CFG.
fn find_cfg_back_edges(body: &Body<'_>) -> FxHashSet<(BasicBlock, BasicBlock)> {
    let block_count = body.basic_blocks.len();
    if block_count == 0 {
        return FxHashSet::default();
    }

    // 0 = unvisited, 1 = on active DFS stack (gray), 2 = finished (black).
    let mut color = vec![0u8; block_count];
    let mut back_edges = FxHashSet::default();
    let mut stack: Vec<(BasicBlock, Vec<BasicBlock>, usize)> = Vec::new();

    let start_succs = normal_successors(body, START_BLOCK);
    color[START_BLOCK.as_usize()] = 1;
    stack.push((START_BLOCK, start_succs, 0));

    while let Some((node, succs, idx)) = stack.last_mut() {
        let cur = *node;
        if *idx < succs.len() {
            let next = succs[*idx];
            *idx += 1;
            let next_idx = next.as_usize();
            if next_idx >= block_count || body.basic_blocks[next].is_cleanup {
                continue;
            }
            match color[next_idx] {
                0 => {
                    color[next_idx] = 1;
                    let next_succs = normal_successors(body, next);
                    stack.push((next, next_succs, 0));
                }
                1 => {
                    back_edges.insert((cur, next));
                }
                _ => {}
            }
        } else {
            color[cur.as_usize()] = 2;
            stack.pop();
        }
    }

    back_edges
}

fn normal_successors(body: &Body<'_>, bb: BasicBlock) -> Vec<BasicBlock> {
    let Some(term) = &body.basic_blocks[bb].terminator else {
        return Vec::new();
    };
    term.successors()
        .filter(|&succ| !body.basic_blocks[succ].is_cleanup)
        .collect()
}

/// Collects locals that are uniquely assigned `Rvalue::Discriminant(place)` across the body.
fn collect_unique_discriminants(body: &Body<'_>) -> FxHashMap<Local, Local> {
    let mut counts: FxHashMap<Local, usize> = FxHashMap::default();
    let mut source: FxHashMap<Local, Local> = FxHashMap::default();
    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (lhs, rvalue) = assign.as_ref();
                if lhs.projection.is_empty() {
                    *counts.entry(lhs.local).or_insert(0) += 1;
                    if let Rvalue::Discriminant(place) = rvalue {
                        if place.projection.is_empty() {
                            source.insert(lhs.local, place.local);
                        }
                    }
                }
            }
        }
    }
    source
        .into_iter()
        .filter(|(lhs, _)| counts.get(lhs).copied() == Some(1))
        .collect()
}

/// Returns the set of enum discriminant values whose variant directly carries an owned lock guard
/// or guard wrapper (excluding `PoisonError` / `TryLockError`).
fn guard_bearing_discriminants<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> FxHashSet<u128> {
    let mut result = FxHashSet::default();
    let ty::Adt(adt_def, args) = ty.kind() else {
        return result;
    };
    if !adt_def.is_enum() {
        return result;
    }
    for (variant_idx, variant) in adt_def.variants().iter_enumerated() {
        let holds_guard = variant.fields.iter().any(|field| {
            let field_ty = field.ty(tcx, args).skip_norm_wip();
            is_owned_lock_guard_ty(tcx, field_ty) || is_owned_guard_wrapper_ty(tcx, field_ty)
        });
        if holds_guard {
            result.insert(adt_def.discriminant_for_variant(tcx, variant_idx).val);
        }
    }
    result
}

fn collect_local_sources<'tcx>(body: &Body<'tcx>) -> BTreeMap<Local, Place<'tcx>> {
    let mut map = BTreeMap::new();
    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (lhs, rvalue) = assign.as_ref();
                if !lhs.projection.is_empty() {
                    continue;
                }
                let source_place = match rvalue {
                    Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _)
                    | Rvalue::Ref(_, _, place)
                    | Rvalue::RawPtr(_, place) => Some(*place),
                    _ => None,
                };
                if let Some(place) = source_place {
                    map.insert(lhs.local, place);
                }
            }
        }
    }
    map
}

fn trace_receiver_field<'tcx>(
    body: &Body<'tcx>,
    operand: &Operand<'tcx>,
    assignments: &BTreeMap<Local, Place<'tcx>>,
    adts: &AdtInventory,
) -> Option<(LocalDefId, String)> {
    let mut current_place = match operand {
        Operand::Copy(place) | Operand::Move(place) => *place,
        Operand::Constant(_) | Operand::RuntimeChecks(_) => return None,
    };

    for _ in 0..8 {
        if let Some(found) = extract_field_from_place(body, current_place, adts) {
            return Some(found);
        }
        if let Some(&prev) = assignments.get(&current_place.local) {
            current_place = prev;
        } else {
            break;
        }
    }
    None
}

fn extract_field_from_place<'tcx>(
    body: &Body<'tcx>,
    place: Place<'tcx>,
    adts: &AdtInventory,
) -> Option<(LocalDefId, String)> {
    let mut base_ty = body.local_decls[place.local].ty;
    for elem in place.projection.iter() {
        match elem {
            ProjectionElem::Deref => {
                base_ty = base_ty.builtin_deref(true)?;
            }
            ProjectionElem::Field(field_idx, field_ty) => {
                if let ty::Adt(adt_def, _) = base_ty.peel_refs().kind() {
                    if adt_def.is_struct() {
                        if let Some(local_adt) = adt_def.did().as_local() {
                            if adts.by_def_id.contains_key(&local_adt) {
                                let variant = adt_def.non_enum_variant();
                                let field_name = variant.fields[field_idx].name.as_str().to_owned();
                                return Some((local_adt, field_name));
                            }
                        }
                    }
                }
                base_ty = field_ty;
            }
            _ => {}
        }
    }
    None
}

fn infer_single_adt_from_args(body: &Body<'_>, adts: &AdtInventory) -> Option<LocalDefId> {
    for arg in body.args_iter() {
        let ty = body.local_decls[arg].ty.peel_refs();
        if let Some(found) = extract_local_adt_from_ty(ty, adts, 0) {
            return Some(found);
        }
    }
    None
}

fn extract_local_adt_from_ty(ty: ty::Ty<'_>, adts: &AdtInventory, depth: usize) -> Option<LocalDefId> {
    if depth > 4 {
        return None;
    }
    let peeled = ty.peel_refs();
    match peeled.kind() {
        ty::Adt(adt_def, args) => {
            if let Some(local_adt) = adt_def.did().as_local() {
                if adts.by_def_id.contains_key(&local_adt) {
                    return Some(local_adt);
                }
            }
            for arg_ty in args.types() {
                if let Some(found) = extract_local_adt_from_ty(arg_ty, adts, depth + 1) {
                    return Some(found);
                }
            }
            None
        }
        ty::Coroutine(_, args) => {
            for elem in args.as_coroutine().tupled_upvars_ty().tuple_fields() {
                if let Some(found) = extract_local_adt_from_ty(elem, adts, depth + 1) {
                    return Some(found);
                }
            }
            None
        }
        ty::Closure(_, args) => {
            for elem in args.as_closure().tupled_upvars_ty().tuple_fields() {
                if let Some(found) = extract_local_adt_from_ty(elem, adts, depth + 1) {
                    return Some(found);
                }
            }
            None
        }
        ty::Tuple(elems) => {
            for elem in elems.iter() {
                if let Some(found) = extract_local_adt_from_ty(elem, adts, depth + 1) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

/// Resolves a direct MIR call operand to its target `DefId`.
pub(crate) fn resolve_call_target<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, func: &Operand<'tcx>) -> Option<DefId> {
    let ty = func.ty(body, tcx);
    match ty.kind() {
        ty::FnDef(def_id, _) => Some(*def_id),
        _ => None,
    }
}

fn operand_local(operand: &Operand<'_>) -> Option<Local> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place.projection.is_empty().then_some(place.local),
        Operand::Constant(_) | Operand::RuntimeChecks(_) => None,
    }
}


fn detect_lock_order_inversions(findings: &[CriticalSectionFinding]) -> Vec<LockOrderInversionCycle> {
    let mut edge_map: BTreeMap<(String, String), &LockOrderEdge> = BTreeMap::new();
    for finding in findings {
        for edge in &finding.lock_order_edges {
            edge_map
                .entry((edge.outer_lock.clone(), edge.inner_lock.clone()))
                .or_insert(edge);
        }
    }

    let mut inversions = Vec::new();
    let mut seen_pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for ((a, b), ab) in &edge_map {
        if let Some(ba) = edge_map.get(&(b.clone(), a.clone())) {
            let pair = if a < b { (a.clone(), b.clone()) } else { (b.clone(), a.clone()) };
            if seen_pairs.insert(pair) {
                inversions.push(LockOrderInversionCycle {
                    lock_a: a.clone(),
                    lock_b: b.clone(),
                    ab_method_def_id: ab.method_def_id,
                    ab_method: ab.method_name.clone(),
                    ab_span: ab.span.clone(),
                    ba_method: ba.method_name.clone(),
                    ba_span: ba.span.clone(),
                });
            }
        }
    }
    inversions
}
