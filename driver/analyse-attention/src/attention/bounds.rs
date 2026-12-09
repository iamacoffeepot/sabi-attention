//! Monotonic unbounded-collection growth analysis over MIR.
//!
//! Identifies associative or queue fields (`HashMap`, `BTreeMap`, `HashSet`, `BTreeSet`,
//! `VecDeque`) on local structs that receive insertion/push calls across the crate's methods
//! without any corresponding removal, eviction, clear, drain, retain, or length-bound check.

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_middle::mir::{Body, Local, Operand, Place, ProjectionElem, Rvalue, StatementKind, TerminatorKind};
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

use super::classify::{canonical_def_path, span_to_source_span};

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

    let mut by_adt: FxHashMap<LocalDefId, Vec<UnboundedFieldFinding>> = FxHashMap::default();
    for ((adt_def_id, _), track) in tracked {
        if !track.growth_sites.is_empty() && !track.has_eviction_or_bound {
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

fn is_growable_associative_or_queue<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, _) = ty.peel_refs().kind() else {
        return false;
    };
    let path = tcx.def_path_str(adt_def.did());
    let tail = path.rsplit("::").next().unwrap_or(&path);
    matches!(tail, "HashMap" | "BTreeMap" | "HashSet" | "BTreeSet" | "VecDeque")
}

fn scan_body_collection_ops<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    tracked: &mut FxHashMap<(LocalDefId, usize), FieldTrack>,
) {
    // Map MIR locals that hold a reference/alias directly to a tracked `(adt_def_id, field_idx)`.
    let mut local_to_field: FxHashMap<Local, (LocalDefId, usize)> = FxHashMap::default();

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            let StatementKind::Assign(assign) = &stmt.kind else { continue };
            let (lhs, rvalue) = assign.as_ref();
            if !lhs.projection.is_empty() {
                continue;
            }
            let src_place = match rvalue {
                Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) => Some(*place),
                Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) => Some(*place),
                _ => None,
            };
            if let Some(place) = src_place {
                if let Some(found) = resolve_tracked_field(body, place, &local_to_field, tracked) {
                    local_to_field.insert(lhs.local, found);
                }
            }
        }
    }

    // Second pass so forward-block aliases and calls are both seen cleanly.
    for bb_data in body.basic_blocks.iter() {
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, args, destination, fn_span, .. } = &term.kind else { continue };
        let Some(callee_def_id) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_def_id);
        let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

        let Some(first_arg) = args.first() else { continue };
        let arg_place = match first_arg.node {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Constant(_) | Operand::RuntimeChecks(_) => continue,
        };
        let Some(key) = resolve_tracked_field(body, arg_place, &local_to_field, tracked) else { continue };

        // Propagate `Entry` handles (e.g., `self.map.entry(k).or_insert(...)`) to destination local.
        if tail == "entry" {
            local_to_field.insert(destination.local, key);
        }

        if let Some(track) = tracked.get_mut(&key) {
            if is_growth_method(tail) {
                let display = tcx.def_path_str(callee_def_id);
                let span = span_to_source_span(tcx, *fn_span);
                if track.growth_sites.len() < 4 {
                    track.growth_sites.push((display, span));
                }
            } else if is_eviction_or_bound_method(tail) {
                track.has_eviction_or_bound = true;
            }
        }
    }

    // Also catch `mem::take(&mut self.map)` / `mem::replace(&mut self.map, ...)` which clear/bound it.
    let mut visited_clear: FxHashSet<(LocalDefId, usize)> = FxHashSet::default();
    for bb_data in body.basic_blocks.iter() {
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, args, .. } = &term.kind else { continue };
        let Some(callee_def_id) = resolve_call_target_did(body, func) else { continue };
        let canonical = canonical_def_path(tcx, callee_def_id);
        let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());
        if matches!(tail, "take" | "replace" | "swap") && canonical.contains("::mem::") {
            for arg in args.iter() {
                if let Operand::Copy(place) | Operand::Move(place) = arg.node {
                    if let Some(key) = resolve_tracked_field(body, place, &local_to_field, tracked) {
                        visited_clear.insert(key);
                    }
                }
            }
        }
    }
    for key in visited_clear {
        if let Some(track) = tracked.get_mut(&key) {
            track.has_eviction_or_bound = true;
        }
    }
}

fn resolve_tracked_field<'tcx>(
    body: &Body<'tcx>,
    place: Place<'tcx>,
    local_to_field: &FxHashMap<Local, (LocalDefId, usize)>,
    tracked: &FxHashMap<(LocalDefId, usize), FieldTrack>,
) -> Option<(LocalDefId, usize)> {
    if place.projection.is_empty() {
        return local_to_field.get(&place.local).copied();
    }
    let mut cur_ty = body.local_decls[place.local].ty;
    for elem in place.projection.iter() {
        match elem {
            ProjectionElem::Deref => {
                cur_ty = cur_ty.builtin_deref(true).unwrap_or(cur_ty);
            }
            ProjectionElem::Field(field_idx, next_ty) => {
                if let ty::Adt(adt_def, _) = cur_ty.kind() {
                    if let Some(local_adt) = adt_def.did().as_local() {
                        let key = (local_adt, field_idx.index());
                        if tracked.contains_key(&key) {
                            return Some(key);
                        }
                    }
                }
                cur_ty = next_ty;
            }
            _ => {}
        }
    }
    local_to_field.get(&place.local).copied()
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
