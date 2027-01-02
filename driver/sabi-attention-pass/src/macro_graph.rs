//! Scale 2 (Macro) crate dependency graph, Tarjan SCC cycle detection, and fan-in/fan-out coupling.

use std::collections::BTreeSet;

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_middle::mir::TerminatorKind;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::def_id::{CRATE_DEF_ID, DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

use super::classify::span_to_source_span;
use super::mir_locks::resolve_call_target;

/// Minimum fan-in required for a bidirectional coupling hub.
pub(crate) const HIGH_FAN_HUB_IN_THRESHOLD: u32 = 6;

/// Minimum fan-out required alongside high fan-in for a bidirectional coupling hub.
pub(crate) const HIGH_FAN_HUB_OUT_THRESHOLD: u32 = 4;

/// Minimum cross-module fan-out (dependencies living in other modules) to flag a coupling tangle.
pub(crate) const HIGH_FAN_CROSS_MODULE_OUT_THRESHOLD: u32 = 12;

/// Minimum total local fan-out to flag an extreme monolithic coordinator regardless of fan-in.
pub(crate) const HIGH_FAN_MONOLITH_OUT_THRESHOLD: u32 = 24;

/// Dependency metrics for one local ADT in the crate-wide dependency graph.
#[derive(Clone, Debug)]
pub(crate) struct AdtGraphMetrics {
    pub(crate) adt_name: String,
    pub(crate) span: SourceSpan,
    pub(crate) fan_in: u32,
    pub(crate) fan_out: u32,
    pub(crate) cross_module_fan_out: u32,
    pub(crate) depends_on: Vec<String>,
    pub(crate) depended_by: Vec<String>,
}

impl AdtGraphMetrics {
    /// Flags genuine coupling bottlenecks without penalizing clean sub-component decomposition:
    /// - Bidirectional hubs (`fan_in >= 6 && fan_out >= 4`),
    /// - Cross-module dependency tangles (`cross_module_fan_out >= 12`), or
    /// - Extreme monolithic coordinators (`fan_out >= 24`).
    pub(crate) const fn is_high_fan_coupling(&self) -> bool {
        (self.fan_in >= HIGH_FAN_HUB_IN_THRESHOLD && self.fan_out >= HIGH_FAN_HUB_OUT_THRESHOLD)
            || self.cross_module_fan_out >= HIGH_FAN_CROSS_MODULE_OUT_THRESHOLD
            || self.fan_out >= HIGH_FAN_MONOLITH_OUT_THRESHOLD
    }
}

/// One strongly connected component of `>= 2` local modules forming a dependency cycle.
///
/// A module and one nested in it always know each other: the parent is made of its children, and they see its private
/// items. So only dependencies between modules of which neither holds the other count.
#[derive(Clone, Debug)]
pub(crate) struct ModuleCycle {
    pub(crate) modules: Vec<String>,
    /// One use for each dependency inside the cycle, in the order of the modules.
    pub(crate) uses: Vec<ModuleUse>,
}

/// One place where a module uses another.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ModuleUse {
    pub(crate) from: String,
    pub(crate) to: String,
    pub(crate) user: String,
    pub(crate) used: String,
    pub(crate) span: SourceSpan,
}

/// The dependencies between modules, each with the first use of it in the source.
type ModuleEdges = FxHashMap<LocalDefId, FxHashMap<LocalDefId, (SourceSpan, LocalDefId, LocalDefId)>>;

/// Notes that `user` uses `used`, when they are in modules of which neither holds the other.
fn note_module_use(tcx: TyCtxt<'_>, edges: &mut ModuleEdges, user: LocalDefId, used: LocalDefId) {
    let from = tcx.parent_module_from_def_id(user).to_local_def_id();
    let to = tcx.parent_module_from_def_id(used).to_local_def_id();
    if tcx.is_descendant_of(from.to_def_id(), to.to_def_id()) || tcx.is_descendant_of(to.to_def_id(), from.to_def_id()) {
        return;
    }
    let span = span_to_source_span(tcx, tcx.def_span(user.to_def_id()));
    let first = edges.entry(from).or_default().entry(to).or_insert_with(|| (span.clone(), user, used));
    if span < first.0 {
        *first = (span, user, used);
    }
}

/// Complete Scale 2 macro dependency summary for the crate.
#[derive(Clone, Debug, Default)]
pub(crate) struct MacroGraphSummary {
    pub(crate) by_adt: FxHashMap<LocalDefId, AdtGraphMetrics>,
    pub(crate) module_cycles: Vec<ModuleCycle>,
}

/// Builds the crate-wide local type/function dependency graph, finds the cycles between modules, and
/// calculates `(fan_in, fan_out)` coupling metrics per local ADT.
///
/// Types that know each other inside one module are not reported: that is what a module is for.
pub(crate) fn analyze_macro_graph(tcx: TyCtxt<'_>) -> MacroGraphSummary {
    let mut local_adts: Vec<(LocalDefId, String)> = Vec::new();
    let mut adt_set: FxHashSet<LocalDefId> = FxHashSet::default();

    for item_id in tcx.hir_crate_items(()).free_items() {
        let local_def_id = item_id.owner_id.def_id;
        if matches!(tcx.def_kind(local_def_id), DefKind::Struct | DefKind::Enum) {
            local_adts.push((local_def_id, tcx.def_path_str(local_def_id.to_def_id())));
            adt_set.insert(local_def_id);
        }
    }
    local_adts.sort_by(|a, b| a.1.cmp(&b.1));

    let mut adt_index: FxHashMap<LocalDefId, usize> = FxHashMap::default();
    for (idx, (def_id, _)) in local_adts.iter().enumerate() {
        adt_index.insert(*def_id, idx);
    }

    let adt_count = local_adts.len();
    let mut adt_out: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); adt_count];
    let mut adt_in_adts: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); adt_count];
    let mut free_fn_dependents: Vec<BTreeSet<String>> = vec![BTreeSet::new(); adt_count];
    let mut mod_edges = ModuleEdges::default();

    // 1. Field-type edges between local ADTs.
    for (src_idx, (adt_def_id, _)) in local_adts.iter().enumerate() {
        let adt_def = tcx.adt_def(adt_def_id.to_def_id());
        let mut referenced = FxHashSet::default();
        for field in adt_def.all_fields() {
            let field_ty = tcx.type_of(field.did).skip_binder();
            collect_local_adts_in_ty(field_ty, &adt_set, 0, &mut referenced);
        }
        for target_adt in referenced {
            if target_adt == *adt_def_id {
                continue;
            }
            if let Some(&dst_idx) = adt_index.get(&target_adt) {
                adt_out[src_idx].insert(dst_idx);
                adt_in_adts[dst_idx].insert(src_idx);
                note_module_use(tcx, &mut mod_edges, *adt_def_id, target_adt);
            }
        }
    }

    // 2. Method, closure, and free-function call + signature edges.
    for body_owner in tcx.hir_body_owners() {
        if !matches!(tcx.def_kind(body_owner), DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
            || !tcx.is_mir_available(body_owner.to_def_id())
        {
            continue;
        }
        let body = tcx.optimized_mir(body_owner.to_def_id());
        let owner_adt = owning_adt_of_body(tcx, body_owner.to_def_id()).filter(|id| adt_set.contains(id));

        let mut referenced_adts = FxHashSet::default();
        for local_decl in body.local_decls.iter() {
            collect_local_adts_in_ty(local_decl.ty, &adt_set, 0, &mut referenced_adts);
        }

        for bb_data in body.basic_blocks.iter() {
            let Some(term) = &bb_data.terminator else { continue };
            let TerminatorKind::Call { func, .. } = &term.kind else { continue };
            let Some(callee_def_id) = resolve_call_target(tcx, body, func) else { continue };
            let Some(local_callee) = callee_def_id.as_local() else { continue };

            note_module_use(tcx, &mut mod_edges, body_owner, local_callee);

            if let Some(callee_adt) = owning_adt_of_body(tcx, callee_def_id) {
                if adt_set.contains(&callee_adt) {
                    referenced_adts.insert(callee_adt);
                }
            }
        }

        for &target_adt in &referenced_adts {
            note_module_use(tcx, &mut mod_edges, body_owner, target_adt);
        }

        match owner_adt {
            Some(src_adt) => {
                if let Some(&src_idx) = adt_index.get(&src_adt) {
                    for target_adt in referenced_adts {
                        if target_adt == src_adt {
                            continue;
                        }
                        if let Some(&dst_idx) = adt_index.get(&target_adt) {
                            adt_out[src_idx].insert(dst_idx);
                            adt_in_adts[dst_idx].insert(src_idx);
                        }
                    }
                }
            }
            None => {
                if tcx.def_kind(body_owner) == DefKind::Fn {
                    let fn_name = tcx.def_path_str(body_owner.to_def_id());
                    for target_adt in referenced_adts {
                        if let Some(&dst_idx) = adt_index.get(&target_adt) {
                            free_fn_dependents[dst_idx].insert(fn_name.clone());
                        }
                    }
                }
            }
        }
    }

    // 3. Coupling of each local ADT.
    let mut by_adt = FxHashMap::default();
    for (idx, (def_id, name)) in local_adts.iter().enumerate() {
        let mut depends_on: Vec<String> = adt_out[idx].iter().map(|&dst| local_adts[dst].1.clone()).collect();
        depends_on.sort();

        let mut depended_by: Vec<String> = adt_in_adts[idx]
            .iter()
            .map(|&src| local_adts[src].1.clone())
            .chain(free_fn_dependents[idx].iter().cloned())
            .collect();
        depended_by.sort();

        let src_mod = tcx.parent_module_from_def_id(*def_id).to_local_def_id();
        let cross_module_fan_out = u32::try_from(
            adt_out[idx]
                .iter()
                .filter(|&&dst| {
                    let dst_mod = tcx.parent_module_from_def_id(local_adts[dst].0).to_local_def_id();
                    dst_mod != src_mod
                })
                .count(),
        )
        .unwrap_or(u32::MAX);
        let fan_out = u32::try_from(depends_on.len()).unwrap_or(u32::MAX);
        let fan_in = u32::try_from(depended_by.len()).unwrap_or(u32::MAX);

        by_adt.insert(
            *def_id,
            AdtGraphMetrics {
                adt_name: name.clone(),
                span: span_to_source_span(tcx, tcx.def_span(def_id.to_def_id())),
                fan_in,
                fan_out,
                cross_module_fan_out,
                depends_on,
                depended_by,
            },
        );
    }

    // 4. Tarjan SCC over local modules (only meaningful when cross-module edges exist).
    let module_cycles = compute_module_cycles(tcx, &mod_edges);

    MacroGraphSummary { by_adt, module_cycles }
}

fn compute_module_cycles(tcx: TyCtxt<'_>, mod_edges: &ModuleEdges) -> Vec<ModuleCycle> {
    let all_mods: FxHashSet<LocalDefId> =
        mod_edges.iter().flat_map(|(&from, uses)| uses.keys().copied().chain([from])).collect();
    let mut mods_with_names: Vec<(LocalDefId, String)> =
        all_mods.into_iter().map(|module| (module, module_name(tcx, module))).collect();
    mods_with_names.sort_by(|a, b| a.1.cmp(&b.1));

    let mod_index: FxHashMap<LocalDefId, usize> =
        mods_with_names.iter().enumerate().map(|(idx, (m, _))| (*m, idx)).collect();
    let adj: Vec<Vec<usize>> = mods_with_names
        .iter()
        .map(|(module, _)| {
            let mut targets: Vec<usize> =
                mod_edges.get(module).into_iter().flat_map(FxHashMap::keys).map(|to| mod_index[to]).collect();
            targets.sort_unstable();
            targets
        })
        .collect();

    let mut cycles: Vec<ModuleCycle> = tarjan_scc(&adj)
        .into_iter()
        .filter(|scc| scc.len() >= 2)
        .map(|mut scc| {
            scc.sort_unstable();
            let mut uses = Vec::new();
            for &from in &scc {
                for &to in adj[from].iter().filter(|to| scc.contains(to)) {
                    let (from, to) = (&mods_with_names[from], &mods_with_names[to]);
                    let (span, user, used) = &mod_edges[&from.0][&to.0];
                    uses.push(ModuleUse {
                        from: from.1.clone(),
                        to: to.1.clone(),
                        user: tcx.def_path_str(user.to_def_id()),
                        used: tcx.def_path_str(used.to_def_id()),
                        span: span.clone(),
                    });
                }
            }
            ModuleCycle { modules: scc.into_iter().map(|idx| mods_with_names[idx].1.clone()).collect(), uses }
        })
        .collect();
    cycles.sort_by(|a, b| a.modules.cmp(&b.modules));
    cycles
}

fn module_name(tcx: TyCtxt<'_>, module: LocalDefId) -> String {
    if module == CRATE_DEF_ID {
        tcx.crate_name(rustc_span::def_id::LOCAL_CRATE).as_str().to_owned()
    } else {
        tcx.def_path_str(module.to_def_id())
    }
}

fn owning_adt_of_body(tcx: TyCtxt<'_>, mut def_id: DefId) -> Option<LocalDefId> {
    for _ in 0..8 {
        match tcx.def_kind(def_id) {
            DefKind::Impl { .. } => {
                let self_ty = tcx.type_of(def_id).skip_binder().peel_refs();
                if let ty::Adt(adt_def, _) = self_ty.kind() {
                    return adt_def.did().as_local();
                }
                return None;
            }
            DefKind::AssocFn | DefKind::Closure | DefKind::SyntheticCoroutineBody => {
                def_id = tcx.opt_parent(def_id)?;
            }
            _ => return None,
        }
    }
    None
}

/// The types among `local_adts` that `ty` names, itself or in its arguments.
pub(crate) fn collect_local_adts_in_ty<'tcx>(
    ty: Ty<'tcx>,
    local_adts: &FxHashSet<LocalDefId>,
    depth: usize,
    out: &mut FxHashSet<LocalDefId>,
) {
    if depth > 6 {
        return;
    }
    match ty.kind() {
        ty::Adt(adt_def, args) => {
            if let Some(local_id) = adt_def.did().as_local() {
                if local_adts.contains(&local_id) {
                    out.insert(local_id);
                }
            }
            for arg_ty in args.types() {
                collect_local_adts_in_ty(arg_ty, local_adts, depth + 1, out);
            }
        }
        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) | ty::Slice(inner) | ty::Array(inner, _) => {
            collect_local_adts_in_ty(*inner, local_adts, depth + 1, out);
        }
        ty::Tuple(elems) => {
            for elem in elems.iter() {
                collect_local_adts_in_ty(elem, local_adts, depth + 1, out);
            }
        }
        _ => {}
    }
}

/// Computes strongly connected components of a directed graph using Tarjan's algorithm.
fn tarjan_scc(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct State<'a> {
        adj: &'a [Vec<usize>],
        next_index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        components: Vec<Vec<usize>>,
    }

    fn strongconnect(v: usize, state: &mut State<'_>) {
        state.indices[v] = Some(state.next_index);
        state.lowlink[v] = state.next_index;
        state.next_index += 1;
        state.stack.push(v);
        state.on_stack[v] = true;

        for &w in &state.adj[v] {
            if state.indices[w].is_none() {
                strongconnect(w, state);
                state.lowlink[v] = state.lowlink[v].min(state.lowlink[w]);
            } else if state.on_stack[w] {
                if let Some(w_idx) = state.indices[w] {
                    state.lowlink[v] = state.lowlink[v].min(w_idx);
                }
            }
        }

        if Some(state.lowlink[v]) == state.indices[v] {
            let mut component = Vec::new();
            while let Some(w) = state.stack.pop() {
                state.on_stack[w] = false;
                component.push(w);
                if w == v {
                    break;
                }
            }
            state.components.push(component);
        }
    }

    let n = adj.len();
    let mut state = State {
        adj,
        next_index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        components: Vec::new(),
    };

    for v in 0..n {
        if state.indices[v].is_none() {
            strongconnect(v, &mut state);
        }
    }

    state.components
}
