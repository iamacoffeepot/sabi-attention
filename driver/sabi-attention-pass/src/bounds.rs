//! Monotonic unbounded-collection growth analysis over MIR.
//!
//! Identifies associative or queue fields (`HashMap`, `BTreeMap`, `HashSet`, `BTreeSet`,
//! `VecDeque`) on local structs that receive insertion/push calls across the crate's methods
//! without any corresponding removal, eviction, clear, drain, retain, or length-bound check.
//!
//! A field counts as bounded when its crate shows a way for it to shrink: a method that removes, a new value assigned to
//! it or to the whole struct, or a mutable borrow handed to a function that may do either. So does a map whose key type
//! has few values.

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_middle::mir::{
    Body, BorrowKind, Local, Operand, Place, ProjectionElem, RETURN_PLACE, Rvalue, StatementKind, TerminatorKind,
};
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

use super::classify::{canonical_def_path, span_to_source_span};
use super::macro_graph::collect_local_adts_in_ty;

/// One collection field that grows monotonically with zero eviction or capacity checks.
#[derive(Clone, Debug)]
pub(crate) struct UnboundedFieldFinding {
    pub(crate) field_name: String,
    pub(crate) field_ty: String,
    pub(crate) field_span: SourceSpan,
    pub(crate) growth_sites: Vec<(String, SourceSpan)>,
}

/// Crate-wide summary of monotonically growing unbounded collections per local ADT.
#[derive(Clone, Debug, Default)]
pub(crate) struct BoundsSummary {
    pub(crate) by_adt: FxHashMap<LocalDefId, Vec<UnboundedFieldFinding>>,
}

struct FieldTrack {
    field_name: String,
    field_ty: String,
    field_span: SourceSpan,
    growth_sites: Vec<(String, SourceSpan)>,
    has_eviction_or_bound: bool,
}

/// Scans local structs and MIR bodies to find growable map/set/queue fields with zero eviction.
pub(crate) fn analyze_unbounded_collections(tcx: TyCtxt<'_>) -> BoundsSummary {
    let mut tracked: FxHashMap<(LocalDefId, usize), FieldTrack> = FxHashMap::default();

    for item_id in tcx.hir_crate_items(()).free_items() {
        let local_def_id = item_id.owner_id.def_id;
        if tcx.def_kind(local_def_id) != DefKind::Struct {
            continue;
        }
        let adt_def = tcx.adt_def(local_def_id.to_def_id());
        let Some(variant) = adt_def.variants().iter().next() else { continue };
        for (idx, field) in variant.fields.iter().enumerate() {
            let field_ty = tcx.type_of(field.did).skip_binder();
            if is_growable_associative_or_queue(tcx, field_ty) {
                tracked.insert(
                    (local_def_id, idx),
                    FieldTrack {
                        field_name: field.name.as_str().to_owned(),
                        field_ty: format!("{field_ty}"),
                        field_span: span_to_source_span(tcx, tcx.def_span(field.did)),
                        growth_sites: Vec::new(),
                        has_eviction_or_bound: false,
                    },
                );
            }
        }
    }

    if tracked.is_empty() {
        return BoundsSummary::default();
    }

    let body_owners: Vec<LocalDefId> = tcx
        .hir_body_owners()
        .filter(|&def_id| {
            matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
                && tcx.is_mir_available(def_id.to_def_id())
        })
        .collect();

    for def_id in body_owners {
        let body = tcx.optimized_mir(def_id.to_def_id());
        scan_body_collection_ops(tcx, body, &mut tracked);
    }

    let lasting = lasting_types(tcx);
    let mut by_adt: FxHashMap<LocalDefId, Vec<UnboundedFieldFinding>> = FxHashMap::default();
    for ((adt_def_id, _), mut track) in tracked {
        track.growth_sites.sort_by(|left, right| left.1.cmp(&right.1));
        if !track.growth_sites.is_empty() && !track.has_eviction_or_bound && lasting.contains(&adt_def_id) {
            by_adt.entry(adt_def_id).or_default().push(UnboundedFieldFinding {
                field_name: track.field_name,
                field_ty: track.field_ty,
                field_span: track.field_span,
                growth_sites: track.growth_sites,
            });
        }
    }
    for list in by_adt.values_mut() {
        list.sort_by(|left, right| left.field_name.cmp(&right.field_name));
    }

    BoundsSummary { by_adt }
}

/// The types of this crate whose values may live as long as the process, where growing without end matters. A value that
/// one function makes, fills and drops takes what its work takes.
///
/// A type lasts when a static or a shared pointer holds it, when it answers calls of a trait on itself (`&mut self`: a
/// service, an actor), when another crate may hold it, or when a type that lasts has it in a field.
fn lasting_types(tcx: TyCtxt<'_>) -> FxHashSet<LocalDefId> {
    let mut local_types: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut lasting: FxHashSet<LocalDefId> = FxHashSet::default();
    for item in tcx.hir_crate_items(()).free_items() {
        let item = item.owner_id.def_id;
        if matches!(tcx.def_kind(item), DefKind::Struct | DefKind::Enum) {
            local_types.insert(item);
        }
    }

    for item in tcx.hir_crate_items(()).free_items() {
        let item = item.owner_id.def_id;
        if matches!(tcx.def_kind(item), DefKind::Static { .. }) {
            collect_local_adts_in_ty(tcx.type_of(item).skip_binder(), &local_types, 0, &mut lasting);
        }
    }
    for (&of_trait, impls) in tcx.all_local_trait_impls(()) {
        let is_standard = matches!(tcx.crate_name(of_trait.krate).as_str(), "core" | "alloc" | "std");
        if is_standard || !has_method_on_mut_self(tcx, of_trait) {
            continue;
        }
        for &implemented in impls {
            let on = tcx.type_of(implemented).skip_binder().ty_adt_def();
            lasting.extend(on.and_then(|adt_def| adt_def.did().as_local()));
        }
    }

    let visible = tcx.effective_visibilities(());
    let mut holds: FxHashMap<LocalDefId, FxHashSet<LocalDefId>> = FxHashMap::default();
    for &holder in &local_types {
        if visible.is_reachable(holder) {
            lasting.insert(holder);
        }
        let held = holds.entry(holder).or_default();
        for field in tcx.adt_def(holder.to_def_id()).all_fields() {
            let field_ty = tcx.type_of(field.did).skip_binder();
            collect_local_adts_in_ty(field_ty, &local_types, 0, held);
            if is_shared_pointer(tcx, field_ty) {
                collect_local_adts_in_ty(field_ty, &local_types, 0, &mut lasting);
            }
        }
    }

    let mut waiting: Vec<LocalDefId> = lasting.iter().copied().collect();
    while let Some(holder) = waiting.pop() {
        for &held in holds.get(&holder).into_iter().flatten() {
            if lasting.insert(held) {
                waiting.push(held);
            }
        }
    }
    lasting
}

fn has_method_on_mut_self(tcx: TyCtxt<'_>, of_trait: DefId) -> bool {
    tcx.associated_items(of_trait).in_definition_order().any(|item| {
        item.is_method()
            && tcx
                .fn_sig(item.def_id)
                .skip_binder()
                .skip_binder()
                .inputs()
                .first()
                .is_some_and(|receiver| matches!(receiver.kind(), ty::Ref(_, _, ty::Mutability::Mut)))
    })
}

fn is_shared_pointer(tcx: TyCtxt<'_>, ty: Ty<'_>) -> bool {
    ty.ty_adt_def().is_some_and(|adt_def| matches!(tcx.item_name(adt_def.did()).as_str(), "Arc" | "Rc" | "Mutex" | "RwLock"))
}

fn is_growable_associative_or_queue<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, args) = ty.peel_refs().kind() else {
        return false;
    };
    let path = tcx.def_path_str(adt_def.did());
    let has_few_keys = args.types().next().is_some_and(|key| count_of_values(tcx, key, 0).is_some());
    match path.rsplit("::").next().unwrap_or(&path) {
        "HashMap" | "BTreeMap" | "HashSet" | "BTreeSet" => !has_few_keys,
        "VecDeque" => true,
        _ => false,
    }
}

/// A tracked field as a body reaches it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Reached {
    field: (LocalDefId, usize),
    /// Whether the value that has the field came from outside the body, so what it takes in stays. A value the body
    /// itself is making is filled once.
    is_kept: bool,
}

fn scan_body_collection_ops<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    tracked: &mut FxHashMap<(LocalDefId, usize), FieldTrack>,
) {
    let aliases = field_aliases(tcx, body, tracked);
    let mut emptied: FxHashSet<(LocalDefId, usize)> = FxHashSet::default();

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            let StatementKind::Assign(assign) = &stmt.kind else { continue };
            let (lhs, rvalue) = assign.as_ref();

            // `self.map = ..` and `*self = ..` start over, and `&mut self.map` handed out is the caller's to empty.
            emptied.extend(replaced_by_assignment(tcx, body, *lhs, tracked));
            if let Rvalue::Use(Operand::Move(place), _) = rvalue {
                emptied.extend(field_at_end_of(body, *place, tracked));
            }
            let is_returned = lhs.local == RETURN_PLACE && lhs.projection.is_empty();
            if let Rvalue::Ref(_, BorrowKind::Mut { .. }, place) = rvalue
                && is_returned
            {
                emptied.extend(reached(body, *place, &aliases, tracked).map(|found| found.field));
            }
        }

        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, args, fn_span, .. } = &term.kind else { continue };
        let Some(callee_def_id) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_def_id);
        let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

        for (position, arg) in args.iter().enumerate() {
            let (Operand::Copy(place) | Operand::Move(place)) = arg.node else { continue };
            let arg_ty = arg.node.ty(body, tcx);
            if let ty::Ref(_, held, ty::Mutability::Mut) = arg_ty.kind()
                && canonical.contains("::mem::")
            {
                emptied.extend(fields_of(*held, tracked));
            }

            let Some(found) = reached(body, place, &aliases, tracked) else { continue };
            let is_method_of_collection = position == 0 && !callee_def_id.is_local();
            if is_method_of_collection && is_growth_method(tail) {
                let Some(track) = tracked.get_mut(&found.field) else { continue };
                if found.is_kept && track.growth_sites.len() < 4 {
                    track.growth_sites.push((tcx.def_path_str(callee_def_id), span_to_source_span(tcx, *fn_span)));
                }
            } else if is_method_of_collection && is_eviction_or_bound_method(tail) {
                emptied.insert(found.field);
            } else if !is_method_of_collection && arg_ty.is_mutable_ptr() {
                // Lent to a function that may do anything with it.
                emptied.insert(found.field);
            }
        }
    }

    for field in emptied {
        if let Some(track) = tracked.get_mut(&field) {
            track.has_eviction_or_bound = true;
        }
    }
}

/// The locals of `body` that are, borrow or come out of a tracked field (`let map = &mut self.map`, an `Entry` of it).
fn field_aliases<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    tracked: &FxHashMap<(LocalDefId, usize), FieldTrack>,
) -> FxHashMap<Local, Reached> {
    let mut aliases: FxHashMap<Local, Reached> = FxHashMap::default();
    loop {
        let known = aliases.len();
        for bb_data in body.basic_blocks.iter() {
            for stmt in &bb_data.statements {
                let StatementKind::Assign(assign) = &stmt.kind else { continue };
                let (lhs, rvalue) = assign.as_ref();
                let source = match rvalue {
                    Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) => *place,
                    Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) => *place,
                    _ => continue,
                };
                if lhs.projection.is_empty()
                    && let Some(found) = reached(body, source, &aliases, tracked)
                {
                    aliases.entry(lhs.local).or_insert(found);
                }
            }

            let Some(term) = &bb_data.terminator else { continue };
            let TerminatorKind::Call { func, args, destination, .. } = &term.kind else { continue };
            let Some(callee) = resolve_call_target_did(body, func) else { continue };
            let Some(Operand::Copy(place) | Operand::Move(place)) = args.first().map(|arg| &arg.node) else { continue };
            if tcx.item_name(callee).as_str() == "entry"
                && let Some(found) = reached(body, *place, &aliases, tracked)
            {
                aliases.entry(destination.local).or_insert(found);
            }
        }
        if aliases.len() == known {
            return aliases;
        }
    }
}

/// The tracked field `place` is in or comes out of.
fn reached<'tcx>(
    body: &Body<'tcx>,
    place: Place<'tcx>,
    aliases: &FxHashMap<Local, Reached>,
    tracked: &FxHashMap<(LocalDefId, usize), FieldTrack>,
) -> Option<Reached> {
    let is_borrowed = matches!(body.local_decls[place.local].ty.kind(), ty::Ref(..) | ty::RawPtr(..));
    let mut is_kept = is_borrowed;
    let mut cur_ty = body.local_decls[place.local].ty;
    for elem in place.projection {
        match elem {
            ProjectionElem::Deref => {
                is_kept = true;
                cur_ty = cur_ty.builtin_deref(true).unwrap_or(cur_ty);
            }
            ProjectionElem::Field(field_idx, next_ty) => {
                let holder = cur_ty.ty_adt_def().and_then(|adt_def| adt_def.did().as_local());
                let field = holder.map(|holder| (holder, field_idx.index()));
                if let Some(field) = field.filter(|field| tracked.contains_key(field)) {
                    return Some(Reached { field, is_kept });
                }
                cur_ty = next_ty;
            }
            _ => {}
        }
    }
    aliases.get(&place.local).copied()
}

/// The tracked field `place` names, when it is the field itself and not something in it.
fn field_at_end_of<'tcx>(
    body: &Body<'tcx>,
    place: Place<'tcx>,
    tracked: &FxHashMap<(LocalDefId, usize), FieldTrack>,
) -> Option<(LocalDefId, usize)> {
    let mut holder = body.local_decls[place.local].ty;
    let mut last = None;
    for elem in place.projection {
        last = None;
        match elem {
            ProjectionElem::Deref => holder = holder.builtin_deref(true)?,
            ProjectionElem::Field(field_idx, next_ty) => {
                let of = holder.ty_adt_def().and_then(|adt_def| adt_def.did().as_local());
                last = of.map(|of| (of, field_idx.index()));
                holder = next_ty;
            }
            _ => {}
        }
    }
    last.filter(|field| tracked.contains_key(field))
}

/// The tracked fields an assignment to `place` gives a new value: the field itself, or all of a value from outside.
fn replaced_by_assignment<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    place: Place<'tcx>,
    tracked: &FxHashMap<(LocalDefId, usize), FieldTrack>,
) -> Vec<(LocalDefId, usize)> {
    // Without a borrow in the way the value is the body's own, still being made.
    if !place.projection.iter().any(|elem| matches!(elem, ProjectionElem::Deref)) {
        return Vec::new();
    }
    if let Some(field) = field_at_end_of(body, place, tracked) {
        return vec![field];
    }
    fields_of(place.ty(body, tcx).ty, tracked)
}

/// The tracked fields of a value of type `ty`.
fn fields_of(ty: Ty<'_>, tracked: &FxHashMap<(LocalDefId, usize), FieldTrack>) -> Vec<(LocalDefId, usize)> {
    let Some(holder) = ty.ty_adt_def().and_then(|adt_def| adt_def.did().as_local()) else {
        return Vec::new();
    };
    tracked.keys().filter(|(tracked_holder, _)| *tracked_holder == holder).copied().collect()
}

/// How many values `ty` has, when they are few enough to count: a map keyed by an enum of names is full soon.
fn count_of_values<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, depth: usize) -> Option<u64> {
    const FEW: u64 = 1 << 16;

    if depth > 4 {
        return None;
    }
    let product = |types: Vec<Ty<'tcx>>| {
        types.into_iter().try_fold(1_u64, |count, held| {
            count.checked_mul(count_of_values(tcx, held, depth + 1)?).filter(|count| *count <= FEW)
        })
    };
    match ty.kind() {
        ty::Bool => Some(2),
        ty::Uint(ty::UintTy::U8) | ty::Int(ty::IntTy::I8) => Some(1 << 8),
        ty::Ref(_, held, _) => count_of_values(tcx, *held, depth + 1),
        ty::Tuple(held) => product(held.iter().collect()),
        ty::Adt(adt_def, args) if !adt_def.is_union() => {
            adt_def.variants().iter().try_fold(0_u64, |count, variant| {
                let held = variant.fields.iter().map(|field| field.ty(tcx, args).skip_norm_wip()).collect();
                count.checked_add(product(held)?).filter(|count| *count <= FEW)
            })
        }
        _ => None,
    }
}

fn resolve_call_target_did<'tcx>(body: &Body<'tcx>, func: &Operand<'tcx>) -> Option<DefId> {
    let ty = match func {
        Operand::Constant(box_const) => box_const.ty(),
        Operand::Copy(place) | Operand::Move(place) => body.local_decls[place.local].ty,
        Operand::RuntimeChecks(_) => return None,
    };
    if let ty::FnDef(def_id, _) = ty.kind() {
        Some(*def_id)
    } else {
        None
    }
}

fn is_growth_method(tail: &str) -> bool {
    matches!(
        tail,
        "insert"
            | "try_insert"
            | "or_insert"
            | "or_insert_with"
            | "or_insert_with_key"
            | "or_default"
            | "push_back"
            | "push_front"
            | "extend"
            | "append"
    )
}

fn is_eviction_or_bound_method(tail: &str) -> bool {
    matches!(
        tail,
        "remove"
            | "remove_entry"
            | "pop_front"
            | "pop_back"
            | "pop_first"
            | "pop_last"
            | "clear"
            | "drain"
            | "retain"
            | "truncate"
            | "take"
            | "split_off"
            | "swap_remove"
            | "len"
            | "capacity"
    )
}
