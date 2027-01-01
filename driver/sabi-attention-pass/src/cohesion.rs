//! Scale 1 (Meso) architectural cohesion analysis:
//! - Bipartite field-to-method connected components over MIR `ProjectionElem::Field` accesses.
//! - Leaky `pub` synchronization / interior-mutability field detection.

use std::collections::{BTreeMap, BTreeSet};

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_middle::mir::visit::{PlaceContext, Visitor};
use rustc_middle::mir::{Body, Location, Place, ProjectionElem, TerminatorKind};
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

use super::classify::{find_sync_primitive, span_to_source_span};
use super::mir_locks::resolve_call_target;

/// One cohesive cluster of fields and the methods that operate on them.
#[derive(Clone, Debug)]
pub(crate) struct FieldCluster {
    pub(crate) fields: Vec<String>,
    pub(crate) methods: Vec<String>,
}

/// One `pub` struct field that exposes a synchronization or interior-mutability primitive.
#[derive(Clone, Debug)]
pub(crate) struct LeakyPubField {
    pub(crate) field_name: String,
    pub(crate) field_ty: String,
    pub(crate) primitive_label: &'static str,
    pub(crate) is_blocking_lock: bool,
    pub(crate) span: SourceSpan,
}

/// Meso-scale cohesion summary for one local struct.
#[derive(Clone, Debug)]
pub(crate) struct AdtCohesionInfo {
    pub(crate) adt_name: String,
    pub(crate) span: SourceSpan,
    pub(crate) disjoint_clusters: Vec<FieldCluster>,
    pub(crate) leaky_pub_sync_fields: Vec<LeakyPubField>,
}

/// Meso-scale cohesion results across all local structs in the crate.
#[derive(Clone, Debug, Default)]
pub(crate) struct CohesionSummary {
    pub(crate) by_adt: FxHashMap<LocalDefId, AdtCohesionInfo>,
}

/// Analyzes every local struct for bipartite field/method disjointness and leaky `pub` sync fields.
pub(crate) fn analyze_cohesion(tcx: TyCtxt<'_>) -> CohesionSummary {
    let mut struct_fields: FxHashMap<LocalDefId, Vec<String>> = FxHashMap::default();
    let mut leaky_by_adt: FxHashMap<LocalDefId, Vec<LeakyPubField>> = FxHashMap::default();

    for item_id in tcx.hir_crate_items(()).free_items() {
        let local_def_id = item_id.owner_id.def_id;
        if tcx.def_kind(local_def_id) != DefKind::Struct {
            continue;
        }
        let adt_def = tcx.adt_def(local_def_id.to_def_id());
        if !adt_def.is_struct() {
            continue;
        }
        let variant = adt_def.non_enum_variant();
        let field_names: Vec<String> = variant.fields.iter().map(|f| f.name.as_str().to_owned()).collect();
        struct_fields.insert(local_def_id, field_names);

        let mut leaky = Vec::new();
        for field in &variant.fields {
            // `pub` inside a private module is no more than visible to the crate.
            if !field.did.as_local().is_some_and(|field| tcx.effective_visibilities(()).is_reachable(field)) {
                continue;
            }
            let field_ty = tcx.type_of(field.did).skip_binder();
            if let Some((primitive, _)) = find_sync_primitive(tcx, field_ty, 0) {
                leaky.push(LeakyPubField {
                    field_name: field.name.as_str().to_owned(),
                    field_ty: format!("{field_ty}"),
                    primitive_label: primitive.label(),
                    is_blocking_lock: primitive.is_blocking_lock(),
                    span: span_to_source_span(tcx, tcx.def_span(field.did)),
                });
            }
        }
        if !leaky.is_empty() {
            leaky_by_adt.insert(local_def_id, leaky);
        }
    }

    // Collect qualifying instance methods per local struct and map nested closures back to their
    // enclosing instance method.
    let mut methods_by_struct: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();
    let mut method_owner: FxHashMap<LocalDefId, LocalDefId> = FxHashMap::default();
    let mut closures_by_method: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();

    for def_id in tcx.hir_body_owners() {
        if !tcx.is_mir_available(def_id.to_def_id()) {
            continue;
        }
        match tcx.def_kind(def_id) {
            DefKind::AssocFn => {
                if let Some(struct_id) = qualifying_instance_method_owner(tcx, def_id, &struct_fields) {
                    methods_by_struct.entry(struct_id).or_default().push(def_id);
                    method_owner.insert(def_id, struct_id);
                }
            }
            DefKind::Closure => {
                if let Some(enclosing_fn) = enclosing_local_assoc_fn(tcx, def_id.to_def_id()) {
                    closures_by_method.entry(enclosing_fn).or_default().push(def_id);
                }
            }
            _ => {}
        }
    }

    let mut by_adt = FxHashMap::default();

    for (&struct_id, field_names) in &struct_fields {
        let leaky_pub_sync_fields = leaky_by_adt.remove(&struct_id).unwrap_or_default();
        let disjoint_clusters = if field_names.len() >= 3 {
            compute_disjoint_clusters(
                tcx,
                struct_id,
                field_names,
                methods_by_struct.get(&struct_id).map(Vec::as_slice).unwrap_or(&[]),
                &closures_by_method,
                &method_owner,
            )
        } else {
            Vec::new()
        };

        if !disjoint_clusters.is_empty() || !leaky_pub_sync_fields.is_empty() {
            by_adt.insert(
                struct_id,
                AdtCohesionInfo {
                    adt_name: tcx.def_path_str(struct_id.to_def_id()),
                    span: span_to_source_span(tcx, tcx.def_span(struct_id.to_def_id())),
                    disjoint_clusters,
                    leaky_pub_sync_fields,
                },
            );
        }
    }

    CohesionSummary { by_adt }
}

fn qualifying_instance_method_owner(
    tcx: TyCtxt<'_>,
    fn_def_id: LocalDefId,
    struct_fields: &FxHashMap<LocalDefId, Vec<String>>,
) -> Option<LocalDefId> {
    let parent = tcx.opt_parent(fn_def_id.to_def_id())?;
    let DefKind::Impl { of_trait } = tcx.def_kind(parent) else {
        return None;
    };
    if of_trait {
        let path = tcx.def_path_str(fn_def_id.to_def_id());
        if is_structural_or_lifecycle_trait_method(&path) {
            return None;
        }
    }

    let self_ty = tcx.type_of(parent).skip_binder().peel_refs();
    let ty::Adt(adt_def, _) = self_ty.kind() else {
        return None;
    };
    let local_struct = adt_def.did().as_local()?;
    if !struct_fields.contains_key(&local_struct) {
        return None;
    }

    let body = tcx.optimized_mir(fn_def_id.to_def_id());
    let first_arg = body.args_iter().next()?;
    let first_ty = body.local_decls[first_arg].ty;
    if is_receiver_for_struct(tcx, first_ty, local_struct, 0) {
        Some(local_struct)
    } else {
        None
    }
}

fn is_structural_or_lifecycle_trait_method(path: &str) -> bool {
    const EXCLUDED: &[&str] = &[
        "Debug>",
        "Display>",
        "Clone>",
        "Copy>",
        "PartialEq>",
        "Eq>",
        "PartialOrd>",
        "Ord>",
        "Hash>",
        "Default>",
        "Drop>",
        "Serialize>",
        "Deserialize>",
    ];
    EXCLUDED.iter().any(|marker| path.contains(marker))
}

fn is_receiver_for_struct<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    target: LocalDefId,
    depth: usize,
) -> bool {
    if depth > 3 {
        return false;
    }
    let peeled = ty.peel_refs();
    let ty::Adt(adt_def, args) = peeled.kind() else {
        return false;
    };
    if adt_def.did() == target.to_def_id() {
        return true;
    }
    let path = tcx.def_path_str(adt_def.did());
    let tail = path.rsplit("::").next().unwrap_or(path.as_str());
    if matches!(tail, "Box" | "Arc" | "Rc" | "Pin") {
        if let Some(inner) = args.types().next() {
            return is_receiver_for_struct(tcx, inner, target, depth + 1);
        }
    }
    false
}

fn enclosing_local_assoc_fn(tcx: TyCtxt<'_>, mut def_id: DefId) -> Option<LocalDefId> {
    for _ in 0..8 {
        def_id = tcx.opt_parent(def_id)?;
        if tcx.def_kind(def_id) == DefKind::AssocFn {
            return def_id.as_local();
        }
    }
    None
}

fn compute_disjoint_clusters(
    tcx: TyCtxt<'_>,
    struct_id: LocalDefId,
    field_names: &[String],
    methods: &[LocalDefId],
    closures_by_method: &FxHashMap<LocalDefId, Vec<LocalDefId>>,
    method_owner: &FxHashMap<LocalDefId, LocalDefId>,
) -> Vec<FieldCluster> {
    if methods.len() < 2 {
        return Vec::new();
    }

    let mut fields_per_method: FxHashMap<LocalDefId, BTreeSet<usize>> = FxHashMap::default();
    let mut same_struct_calls: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();

    for &method_id in methods {
        let mut accessed = BTreeSet::new();
        let mut callees = Vec::new();

        collect_body_field_accesses(tcx, struct_id, tcx.optimized_mir(method_id.to_def_id()), &mut accessed, &mut callees, method_owner);
        if let Some(closures) = closures_by_method.get(&method_id) {
            for &closure_id in closures {
                collect_body_field_accesses(
                    tcx,
                    struct_id,
                    tcx.optimized_mir(closure_id.to_def_id()),
                    &mut accessed,
                    &mut callees,
                    method_owner,
                );
            }
        }

        fields_per_method.insert(method_id, accessed);
        same_struct_calls.insert(method_id, callees);
    }

    // Propagate field accesses across helper calls within the same struct so delegating methods
    // (e.g. `Journal::read` calling `self.read_exact_at`) preserve true cohesion.
    loop {
        let mut changed = false;
        for &method_id in methods {
            let Some(callees) = same_struct_calls.get(&method_id) else { continue };
            let mut extra = Vec::new();
            for &callee in callees {
                if let Some(callee_fields) = fields_per_method.get(&callee) {
                    extra.extend(callee_fields.iter().copied());
                }
            }
            if let Some(target_set) = fields_per_method.get_mut(&method_id) {
                for idx in extra {
                    if target_set.insert(idx) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let active_methods: Vec<LocalDefId> = methods
        .iter()
        .copied()
        .filter(|m| fields_per_method.get(m).is_some_and(|s| !s.is_empty()))
        .collect();
    if active_methods.len() < 2 {
        return Vec::new();
    }

    let mut dsu = DisjointSet::new(field_names.len());
    let mut accessed_fields: BTreeSet<usize> = BTreeSet::new();

    for &method_id in &active_methods {
        let Some(field_set) = fields_per_method.get(&method_id) else { continue };
        let mut iter = field_set.iter().copied();
        if let Some(first) = iter.next() {
            accessed_fields.insert(first);
            for other in iter {
                accessed_fields.insert(other);
                dsu.union(first, other);
            }
        }
    }

    let mut component_fields: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for field_idx in accessed_fields {
        let root = dsu.find(field_idx);
        if let Some(name) = field_names.get(field_idx) {
            component_fields.entry(root).or_default().push(name.clone());
        }
    }

    if component_fields.len() < 2 {
        return Vec::new();
    }

    let mut component_methods: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for &method_id in &active_methods {
        let Some(field_set) = fields_per_method.get(&method_id) else { continue };
        // A method that reads one field is an accessor, and says nothing about what belongs together.
        if field_set.len() < 2 {
            continue;
        }
        let method_name = tcx.def_path_str(method_id.to_def_id());
        let mut roots = FxHashSet::default();
        for &field_idx in field_set {
            roots.insert(dsu.find(field_idx));
        }
        for root in roots {
            component_methods.entry(root).or_default().insert(method_name.clone());
        }
    }

    let mut clusters: Vec<FieldCluster> = component_fields
        .into_iter()
        .filter_map(|(root, mut fields)| {
            let methods: Vec<String> = component_methods
                .remove(&root)
                .map(|set| set.into_iter().collect())
                .unwrap_or_default();
            // A responsibility of its own is some state and the methods that work on it.
            if fields.len() < 2 || methods.len() < 2 {
                return None;
            }
            fields.sort();
            Some(FieldCluster { fields, methods })
        })
        .collect();

    clusters.sort_by(|a, b| a.fields.cmp(&b.fields).then_with(|| a.methods.cmp(&b.methods)));
    if clusters.len() >= 2 {
        clusters
    } else {
        Vec::new()
    }
}

fn collect_body_field_accesses<'tcx>(
    tcx: TyCtxt<'tcx>,
    struct_id: LocalDefId,
    body: &Body<'tcx>,
    accessed: &mut BTreeSet<usize>,
    same_struct_callees: &mut Vec<LocalDefId>,
    method_owner: &FxHashMap<LocalDefId, LocalDefId>,
) {
    let mut visitor = FieldAccessVisitor { body, target_struct: struct_id, accessed };
    visitor.visit_body(body);

    for bb_data in body.basic_blocks.iter() {
        let Some(term) = &bb_data.terminator else { continue };
        let TerminatorKind::Call { func, .. } = &term.kind else { continue };
        let Some(callee_def_id) = resolve_call_target(tcx, body, func) else { continue };
        if let Some(local_callee) = callee_def_id.as_local() {
            if method_owner.get(&local_callee) == Some(&struct_id) {
                same_struct_callees.push(local_callee);
            }
        }
    }
}

struct FieldAccessVisitor<'a, 'tcx> {
    body: &'a Body<'tcx>,
    target_struct: LocalDefId,
    accessed: &'a mut BTreeSet<usize>,
}

impl<'tcx> Visitor<'tcx> for FieldAccessVisitor<'_, 'tcx> {
    fn visit_place(&mut self, place: &Place<'tcx>, context: PlaceContext, location: Location) {
        let mut base_ty = self.body.local_decls[place.local].ty;
        for elem in place.projection.iter() {
            match elem {
                ProjectionElem::Deref => {
                    let Some(deref_ty) = base_ty.builtin_deref(true) else {
                        break;
                    };
                    base_ty = deref_ty;
                }
                ProjectionElem::Field(field_idx, field_ty) => {
                    if let ty::Adt(adt_def, _) = base_ty.peel_refs().kind() {
                        if adt_def.is_struct() && adt_def.did() == self.target_struct.to_def_id() {
                            self.accessed.insert(field_idx.as_usize());
                        }
                    }
                    base_ty = field_ty;
                }
                ProjectionElem::Index(_) | ProjectionElem::ConstantIndex { .. } | ProjectionElem::Subslice { .. } => {
                    let Some(elem_ty) = base_ty.builtin_index() else {
                        break;
                    };
                    base_ty = elem_ty;
                }
                _ => {}
            }
        }
        self.super_place(place, context, location);
    }
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self { parent: (0..len).collect() }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}
