//! Clusters multi-scale HIR/MIR facts by owning ADT, scores salience, populates structured
//! feature vectors, and builds quantized attention frames.

use std::collections::{BTreeMap, BTreeSet};

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_middle::ty::TyCtxt;
use rustc_span::def_id::LocalDefId;
use sabi_attention::fingerprint::compute_frame_fingerprint;
use sabi_attention::model::{
    AttentionFrame, AttentionReport, CompilerFact, ConeSymbol, FactCategory, ImpactCone, Obligation, ObligationKind,
    ObligationMode, Region, SourceSpan,
};

use super::bounds::{BoundsSummary, UnboundedFieldFinding};
use super::hazards::{DropHazardKind, HazardsSummary};
use super::classify::{AdtInventory, AdtSyncSummary, InnerProfile, span_to_source_span};
use super::cohesion::{AdtCohesionInfo, CohesionSummary};
use super::macro_graph::{AdtGraphMetrics, MacroGraphSummary, ModuleCycle};
use super::mir_locks::{CriticalSectionFinding, MirSummary};

/// Builds a sorted, fingerprinted [`AttentionReport`] combining Scale 0 (Micro), Scale 0x1
/// (Compounding), Scale 1 (Meso), and Scale 2 (Macro) compiler analyses.
pub(crate) fn build_report(
    tcx: TyCtxt<'_>,
    adts: &AdtInventory,
    mir: &MirSummary,
    cohesion: &CohesionSummary,
    macro_graph: &MacroGraphSummary,
    bounds: &BoundsSummary,
    hazards: &HazardsSummary,
) -> AttentionReport {
    let crate_name = tcx.crate_name(rustc_span::def_id::LOCAL_CRATE).as_str().to_owned();
    let mut findings_by_adt: FxHashMap<LocalDefId, Vec<&CriticalSectionFinding>> = FxHashMap::default();
    for finding in &mir.findings {
        if let Some(owner) = finding.owner_adt {
            findings_by_adt.entry(owner).or_default().push(finding);
        }
    }

    let mut candidate_adts: FxHashSet<LocalDefId> = FxHashSet::default();
    candidate_adts.extend(adts.by_def_id.keys().copied());
    candidate_adts.extend(cohesion.by_adt.keys().copied());
    candidate_adts.extend(bounds.by_adt.keys().copied());
    for (&adt_id, metrics) in &macro_graph.by_adt {
        if metrics.in_cycle || metrics.is_high_fan_coupling() {
            candidate_adts.insert(adt_id);
        }
    }

    let mut frames = Vec::new();
    for adt_def_id in candidate_adts {
        let sync_summary = adts.by_def_id.get(&adt_def_id);
        let adt_findings = findings_by_adt.get(&adt_def_id).map(Vec::as_slice).unwrap_or(&[]);
        let adt_cohesion = cohesion.by_adt.get(&adt_def_id);
        let adt_graph = macro_graph.by_adt.get(&adt_def_id);

        let adt_unbounded = bounds.by_adt.get(&adt_def_id).map_or(&[][..], Vec::as_slice);
        if let Some(frame) = build_adt_frame(tcx, adt_def_id, sync_summary, adt_findings, adt_cohesion, adt_graph, adt_unbounded, mir) {
            frames.push(frame);
        }
    }

    if !mir.thread_spawns.is_empty() {
        frames.push(build_thread_spawn_frame(mir));
    }
    frames.extend(build_runtime_bridge_frames(tcx, mir));
    frames.extend(build_unbounded_wait_frames(tcx, mir));
    frames.extend(build_deep_hazard_frames(tcx, mir, hazards));

    for cycle in &macro_graph.module_cycles {
        frames.push(build_module_cycle_frame(cycle));
    }

    frames.sort_by(|left, right| {
        right
            .salience
            .cmp(&left.salience)
            .then_with(|| left.frame_id.cmp(&right.frame_id))
    });

    AttentionReport {
        crate_name,
        analyzed_adts: adts.total_adts,
        analyzed_bodies: mir.analyzed_bodies,
        frames,
    }
}

struct FrameSignals {
    sync_field_count: usize,
    blocking_lock_count: usize,
    lock_acquisition_count: usize,
    lock_across_blocking_count: usize,
    nested_lock_count: usize,
    loop_under_lock_count: usize,
    alloc_under_lock_count: usize,
    panic_under_lock_count: usize,
    unbounded_collection_count: usize,
    non_trivial_drop_count: usize,
    disjoint_cluster_count: usize,
    leaky_pub_sync_count: usize,
    has_leaky_pub_blocking_lock: bool,
    has_resource_inner: bool,
    has_pool_inner: bool,
    is_bespoke_scheduler: bool,
    fan_in: u32,
    fan_out: u32,
    in_cycle: bool,
    is_high_fan_coupling: bool,
}

fn build_adt_frame(
    tcx: TyCtxt<'_>,
    adt_def_id: LocalDefId,
    sync_summary: Option<&AdtSyncSummary>,
    findings: &[&CriticalSectionFinding],
    cohesion: Option<&AdtCohesionInfo>,
    graph: Option<&AdtGraphMetrics>,
    unbounded_fields: &[UnboundedFieldFinding],
    mir: &MirSummary,
) -> Option<AttentionFrame> {
    let has_sync = sync_summary.is_some_and(|s| !s.sync_fields.is_empty());
    let is_bespoke_scheduler =
        sync_summary.is_some_and(|s| s.has_queue_field && (s.has_map_field || s.has_state_field));
    let has_disjoint_clusters = cohesion.is_some_and(|c| c.disjoint_clusters.len() >= 2);
    let has_leaky_pub_sync = cohesion.is_some_and(|c| !c.leaky_pub_sync_fields.is_empty());
    let in_cycle = graph.is_some_and(|g| g.in_cycle);
    let is_high_fan_coupling = graph.is_some_and(AdtGraphMetrics::is_high_fan_coupling);
    let has_unbounded_collection = !unbounded_fields.is_empty();

    if !has_sync
        && !is_bespoke_scheduler
        && !has_disjoint_clusters
        && !has_leaky_pub_sync
        && !in_cycle
        && !is_high_fan_coupling
        && !has_unbounded_collection
    {
        return None;
    }

    let adt_name = sync_summary
        .map(|s| s.adt_name.clone())
        .or_else(|| cohesion.map(|c| c.adt_name.clone()))
        .or_else(|| graph.map(|g| g.adt_name.clone()))
        .unwrap_or_else(|| tcx.def_path_str(adt_def_id.to_def_id()));
    let adt_span = sync_summary
        .map(|s| s.span.clone())
        .or_else(|| cohesion.map(|c| c.span.clone()))
        .or_else(|| graph.map(|g| g.span.clone()))
        .unwrap_or_else(|| span_to_source_span(tcx, tcx.def_span(adt_def_id.to_def_id())));

    let mut regions = Vec::new();
    let mut facts = Vec::new();
    let mut signals = FrameSignals {
        sync_field_count: sync_summary.map_or(0, |s| s.sync_fields.len()),
        blocking_lock_count: 0,
        lock_acquisition_count: findings.len(),
        lock_across_blocking_count: 0,
        nested_lock_count: 0,
        loop_under_lock_count: 0,
        alloc_under_lock_count: 0,
        panic_under_lock_count: 0,
        unbounded_collection_count: unbounded_fields.len(),
        non_trivial_drop_count: 0,
        disjoint_cluster_count: cohesion.map_or(0, |c| c.disjoint_clusters.len()),
        leaky_pub_sync_count: cohesion.map_or(0, |c| c.leaky_pub_sync_fields.len()),
        has_leaky_pub_blocking_lock: cohesion
            .is_some_and(|c| c.leaky_pub_sync_fields.iter().any(|f| f.is_blocking_lock)),
        has_resource_inner: false,
        has_pool_inner: false,
        is_bespoke_scheduler,
        fan_in: graph.map_or(0, |g| g.fan_in),
        fan_out: graph.map_or(0, |g| g.fan_out),
        in_cycle,
        is_high_fan_coupling,
    };

    if let Some(summary) = sync_summary {
        for field in &summary.sync_fields {
            if field.primitive.is_blocking_lock() {
                signals.blocking_lock_count += 1;
            }
            regions.push(Region {
                symbol: format!("{adt_name}::{}", field.field_name),
                ty: field.field_ty.clone(),
                span: field.span.clone(),
            });

            match field.inner_profile {
                InnerProfile::ResourceOrNonSync => {
                    signals.has_resource_inner = true;
                    let inner_desc = field.inner_ty.as_deref().unwrap_or(&field.field_ty);
                    facts.push(CompilerFact {
                        category: FactCategory::InnerType,
                        detail: format!(
                            "`{adt_name}::{}` wraps resource/non-Sync-like type `{inner_desc}` inside `{}`.",
                            field.field_name,
                            field.primitive.label()
                        ),
                        span: Some(field.span.clone()),
                    });
                }
                InnerProfile::CollectionPool => {
                    signals.has_pool_inner = true;
                    let inner_desc = field.inner_ty.as_deref().unwrap_or(&field.field_ty);
                    facts.push(CompilerFact {
                        category: FactCategory::InnerType,
                        detail: format!(
                            "`{adt_name}::{}` wraps collection pool `{inner_desc}` inside `{}`.",
                            field.field_name,
                            field.primitive.label()
                        ),
                        span: Some(field.span.clone()),
                    });
                }
                InnerProfile::MapOrCache | InnerProfile::PlainData => {}
            }
        }

        if summary.sync_fields.len() > 1 {
            facts.push(CompilerFact {
                category: FactCategory::CoupledSyncFields,
                detail: format!(
                    "{} synchronization/interior-mutability fields coexist on `{adt_name}` ({} blocking locks).",
                    summary.sync_fields.len(),
                    signals.blocking_lock_count
                ),
                span: Some(adt_span.clone()),
            });
        }
    }

    if regions.is_empty() {
        regions.push(Region {
            symbol: adt_name.clone(),
            ty: "struct/enum".to_owned(),
            span: adt_span.clone(),
        });
    }

    if is_bespoke_scheduler {
        facts.push(CompilerFact {
            category: FactCategory::BespokeSchedulerPattern,
            detail: format!(
                "`{adt_name}` combines a `VecDeque` queue with a map or scheduling-state field (possible bespoke scheduler/mailbox)."
            ),
            span: Some(adt_span.clone()),
        });
    }

    // Scale 0 & Scale 0x1: MIR guard-liveness, loops under lock, allocations under lock, drops.
    for finding in findings {
        let field_label = finding.field_name.as_deref().unwrap_or("<lock>");
        for (callee, span) in &finding.nested_locks {
            signals.nested_lock_count += 1;
            facts.push(CompilerFact {
                category: FactCategory::NestedLock,
                detail: format!(
                    "`{}` acquires `{callee}` while holding guard on `self.{field_label}`.",
                    finding.method_name
                ),
                span: Some(span.clone()),
            });
        }
        for (callee, span) in &finding.blocking_or_external_calls {
            signals.lock_across_blocking_count += 1;
            facts.push(CompilerFact {
                category: FactCategory::LockAcrossBlockingOrExternal,
                detail: format!(
                    "`{}` holds lock guard on `self.{field_label}` across `{callee}`.",
                    finding.method_name
                ),
                span: Some(span.clone()),
            });
        }
        for (loop_desc, span) in &finding.loops_under_lock {
            signals.loop_under_lock_count += 1;
            facts.push(CompilerFact {
                category: FactCategory::LoopUnderLock,
                detail: format!(
                    "`{}` runs `{loop_desc}` while holding lock guard on `self.{field_label}`.",
                    finding.method_name
                ),
                span: Some(span.clone()),
            });
        }
        for (panic_desc, span) in &finding.panics_under_lock {
            signals.panic_under_lock_count += 1;
            facts.push(CompilerFact {
                category: FactCategory::PanicUnderLock,
                detail: format!(
                    "`{}` can panic via `{panic_desc}` while holding a lock guard on `self.{field_label}` (risking mutex poisoning or leaked invariants).",
                    finding.method_name
                ),
                span: Some(span.clone()),
            });
        }
        for (alloc_desc, span) in &finding.allocs_under_lock {
            signals.alloc_under_lock_count += 1;
            facts.push(CompilerFact {
                category: FactCategory::AllocUnderLock,
                detail: format!(
                    "`{}` performs heap/container allocation `{alloc_desc}` while holding lock guard on `self.{field_label}`.",
                    finding.method_name
                ),
                span: Some(span.clone()),
            });
        }
        for (ty_str, span) in &finding.non_trivial_drops {
            signals.non_trivial_drop_count += 1;
            facts.push(CompilerFact {
                category: FactCategory::NonTrivialDropUnderLock,
                detail: format!(
                    "`{}` drops `{ty_str}` while lock guard on `self.{field_label}` is still live.",
                    finding.method_name
                ),
                span: Some(span.clone()),
            });
        }
        if finding.nested_locks.is_empty()
            && finding.blocking_or_external_calls.is_empty()
            && finding.loops_under_lock.is_empty()
            && finding.allocs_under_lock.is_empty()
            && finding.panics_under_lock.is_empty()
            && finding.non_trivial_drops.is_empty()
        {
            let ops = if finding.short_in_memory_calls.is_empty() {
                "direct field access only".to_owned()
            } else {
                finding.short_in_memory_calls.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
            };
            facts.push(CompilerFact {
                category: FactCategory::ShortInMemoryUnderLock,
                detail: format!(
                    "`{}` drops guard on `self.{field_label}` after short in-memory ops ({ops}); no blocking/external calls under lock.",
                    finding.method_name
                ),
                span: Some(finding.acquire_span.clone()),
            });
        }
    }

    // Scale 1 (Meso): Disjoint field/method clusters and leaky `pub` sync fields.
    if let Some(info) = cohesion {
        if info.disjoint_clusters.len() >= 2 {
            let formatted: Vec<String> = info
                .disjoint_clusters
                .iter()
                .map(|cluster| {
                    format!(
                        "{{{}}} via [{}]",
                        cluster.fields.join(", "),
                        cluster.methods.join(", ")
                    )
                })
                .collect();
            facts.push(CompilerFact {
                category: FactCategory::DisjointFieldClusters,
                detail: format!(
                    "`{adt_name}` splits into {} disjoint field/method clusters: {}.",
                    info.disjoint_clusters.len(),
                    formatted.join(" vs ")
                ),
                span: Some(adt_span.clone()),
            });
        }
        for leaky in &info.leaky_pub_sync_fields {
            facts.push(CompilerFact {
                category: FactCategory::LeakyPubSyncField,
                detail: format!(
                    "`{adt_name}::{}` exposes `{}` primitive (`{}`) as a `pub` field.",
                    leaky.field_name, leaky.primitive_label, leaky.field_ty
                ),
                span: Some(leaky.span.clone()),
            });
        }
    }

    // Scale 2 (Macro): Tarjan SCC cycles and high fan-in/fan-out coupling.
    if let Some(metrics) = graph {
        if metrics.in_cycle {
            facts.push(CompilerFact {
                category: FactCategory::CyclicDependency,
                detail: format!(
                    "`{adt_name}` participates in a cyclic dependency SCC with [{}].",
                    metrics.cycle_peers.join(", ")
                ),
                span: Some(adt_span.clone()),
            });
        }
        if metrics.is_high_fan_coupling() {
            facts.push(CompilerFact {
                category: FactCategory::HighFanCoupling,
                detail: format!(
                    "`{adt_name}` has high architectural fan coupling (fan_in={}, fan_out={}; depends on [{}], used by [{}]).",
                    metrics.fan_in,
                    metrics.fan_out,
                    metrics.depends_on.join(", "),
                    metrics.depended_by.join(", ")
                ),
                span: Some(adt_span.clone()),
            });
        }
    }

    let impact_cone = build_impact_cone(tcx, adt_def_id, mir);
    let (salience, kind, mode) = score_adt_frame(&signals);
    let summary_text = build_summary_text(&adt_name, &signals);
    let questions = build_questions(&adt_name, &signals);
    for uf in unbounded_fields {
        if !regions.iter().any(|r| r.symbol == format!("{adt_name}::{}", uf.field_name)) {
            regions.push(Region {
                symbol: format!("{adt_name}::{}", uf.field_name),
                ty: uf.field_ty.clone(),
                span: uf.field_span.clone(),
            });
        }
        let sample_site = uf.growth_sites.first().map(|(c, s)| format!(" (e.g. `{c}` at {})", s.display_short())).unwrap_or_default();
        facts.push(CompilerFact {
            category: FactCategory::UnboundedCollection,
            detail: format!(
                "`{adt_name}::{}` (`{}`) grows monotonically via insertion/push{sample_site} with no removal, eviction, clear, drain, retain, or capacity check.",
                uf.field_name, uf.field_ty
            ),
            span: uf.growth_sites.first().map(|(_, s)| s.clone()).or_else(|| Some(uf.field_span.clone())),
        });
    }

    let features = build_adt_features(&signals);

    let (frame_id, axis) = if has_sync || is_bespoke_scheduler {
        (format!("sync:{adt_name}"), "concurrency.shared_mutability".to_owned())
    } else if has_disjoint_clusters || has_leaky_pub_sync {
        (format!("arch:{adt_name}"), "architecture.cohesion".to_owned())
    } else {
        (format!("macro:{adt_name}"), "architecture.coupling".to_owned())
    };

    let mut frame = AttentionFrame {
        frame_id,
        axis,
        kind,
        salience,
        summary: summary_text,
        regions,
        compiler_facts: facts,
        impact_cone,
        obligation: Obligation { mode, questions },
        features,
        fingerprint: String::new(),
    };
    frame.fingerprint = compute_frame_fingerprint(&frame);
    Some(frame)
}

fn build_adt_features(signals: &FrameSignals) -> BTreeMap<String, u32> {
    let mut features = BTreeMap::new();
    features.insert("sync_fields".to_owned(), sat_u32(signals.sync_field_count));
    features.insert("blocking_locks".to_owned(), sat_u32(signals.blocking_lock_count));
    features.insert("lock_acquisitions".to_owned(), sat_u32(signals.lock_acquisition_count));
    features.insert("lock_across_blocking".to_owned(), sat_u32(signals.lock_across_blocking_count));
    features.insert("nested_locks".to_owned(), sat_u32(signals.nested_lock_count));
    features.insert("loop_under_lock".to_owned(), sat_u32(signals.loop_under_lock_count));
    features.insert("alloc_under_lock".to_owned(), sat_u32(signals.alloc_under_lock_count));
    features.insert("panic_under_lock".to_owned(), sat_u32(signals.panic_under_lock_count));
    features.insert("unbounded_collection".to_owned(), sat_u32(signals.unbounded_collection_count));
    features.insert(
        "non_trivial_drops_under_lock".to_owned(),
        sat_u32(signals.non_trivial_drop_count),
    );
    features.insert(
        "disjoint_clusters".to_owned(),
        if signals.disjoint_cluster_count >= 2 {
            sat_u32(signals.disjoint_cluster_count)
        } else {
            0
        },
    );
    features.insert("leaky_pub_sync".to_owned(), sat_u32(signals.leaky_pub_sync_count));
    features.insert("thread_spawns".to_owned(), 0);
    features.insert("bespoke_scheduler".to_owned(), u32::from(signals.is_bespoke_scheduler));
    features.insert("fan_in".to_owned(), signals.fan_in);
    features.insert("fan_out".to_owned(), signals.fan_out);
    features.insert("in_cycle".to_owned(), u32::from(signals.in_cycle));
    features
}

fn empty_feature_vector() -> BTreeMap<String, u32> {
    let mut features = BTreeMap::new();
    for key in [
        "sync_fields",
        "blocking_locks",
        "lock_across_blocking",
        "nested_locks",
        "loop_under_lock",
        "alloc_under_lock",
        "non_trivial_drops_under_lock",
        "disjoint_clusters",
        "leaky_pub_sync",
        "thread_spawns",
        "fan_in",
        "fan_out",
        "in_cycle",
    ] {
        features.insert(key.to_owned(), 0);
    }
    features
}

fn sat_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn score_adt_frame(signals: &FrameSignals) -> (u8, ObligationKind, ObligationMode) {
    if signals.nested_lock_count > 0 {
        return (98, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.lock_across_blocking_count > 0 {
        let base = if signals.has_resource_inner
            || signals.sync_field_count > 1
            || signals.loop_under_lock_count > 0
        {
            94
        } else {
            88
        };
        return (base, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.loop_under_lock_count > 0 {
        let base = if signals.disjoint_cluster_count >= 2
            || signals.non_trivial_drop_count > 0
            || signals.sync_field_count > 1
        {
            88
        } else {
            84
        };
        return (base, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.in_cycle {
        return (82, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.non_trivial_drop_count > 0 {
        let base = if signals.sync_field_count > 1 || signals.disjoint_cluster_count >= 2 {
            78
        } else {
            72
        };
        return (base, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.disjoint_cluster_count >= 2 {
        let base = if signals.sync_field_count > 1 { 76 } else { 70 };
        return (base, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.has_resource_inner {
        return (76, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.is_bespoke_scheduler {
        return (74, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives);
    }
    if signals.has_leaky_pub_blocking_lock {
        return (72, ObligationKind::Concern, ObligationMode::JustifyOrRedesign);
    }
    if signals.is_high_fan_coupling {
        return (68, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives);
    }
    if signals.blocking_lock_count >= 2 || signals.sync_field_count >= 2 {
        return (65, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives);
    }
    if signals.leaky_pub_sync_count > 0 {
        return (58, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives);
    }
    if signals.alloc_under_lock_count > 0 {
        return (55, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives);
    }
    if signals.blocking_lock_count == 1 {
        return (50, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives);
    }
    (35, ObligationKind::Taste, ObligationMode::JustifyOrAlternatives)
}

fn build_summary_text(adt_name: &str, signals: &FrameSignals) -> String {
    if signals.nested_lock_count > 0 {
        format!("`{adt_name}` acquires nested locks inside a live critical section (deadlock / lock-order risk).")
    } else if signals.lock_across_blocking_count > 0 {
        format!(
            "`{adt_name}` has {} sync field(s) and holds a lock guard across blocking or external calls.",
            signals.sync_field_count
        )
    } else if signals.loop_under_lock_count > 0 {
        let cluster_note = if signals.disjoint_cluster_count >= 2 {
            format!(" and splits into {} disjoint field clusters", signals.disjoint_cluster_count)
        } else {
            String::new()
        };
        format!(
            "`{adt_name}` executes an O(N) loop/scan while holding a lock guard{cluster_note}."
        )
    } else if signals.in_cycle {
        format!("`{adt_name}` participates in a cyclic dependency SCC across crate types.")
    } else if signals.non_trivial_drop_count > 0 {
        format!(
            "`{adt_name}` has {} sync field(s) and runs a non-trivial `Drop` while holding a lock guard.",
            signals.sync_field_count
        )
    } else if signals.disjoint_cluster_count >= 2 {
        format!(
            "`{adt_name}` splits into {} disjoint field/method clusters (candidate to split into separate types).",
            signals.disjoint_cluster_count
        )
    } else if signals.leaky_pub_sync_count > 0 {
        format!(
            "`{adt_name}` exposes {} synchronization/interior-mutability field(s) as `pub`.",
            signals.leaky_pub_sync_count
        )
    } else if signals.is_high_fan_coupling {
        format!(
            "`{adt_name}` exhibits high dependency fan coupling (fan_in={}, fan_out={}).",
            signals.fan_in, signals.fan_out
        )
    } else if signals.is_bespoke_scheduler && signals.sync_field_count == 0 {
        format!("`{adt_name}` exhibits a bespoke queue/scheduler state shape.")
    } else if signals.alloc_under_lock_count > 0 {
        format!(
            "`{adt_name}` holds {} sync field(s) and allocates/grows a container inside a critical section; no blocking I/O under lock.",
            signals.sync_field_count
        )
    } else {
        format!(
            "`{adt_name}` holds {} synchronization/interior-mutability field(s); critical sections appear short in-memory.",
            signals.sync_field_count
        )
    }
}

fn build_questions(adt_name: &str, signals: &FrameSignals) -> Vec<String> {
    let mut questions = Vec::new();
    if signals.nested_lock_count > 0 {
        questions.push(format!(
            "Prove a strict global lock ordering prevents deadlock across nested acquisitions on `{adt_name}`, or split/eliminate the nested lock."
        ));
    }
    if signals.lock_across_blocking_count > 0 {
        questions.push(format!(
            "Why is `{adt_name}` holding a lock across blocking/external work instead of confining ownership to a single owner/thread or actor?"
        ));
        questions.push(
            "Prove this critical section cannot starve unrelated work sharing the calling thread pool/executor, or enumerate single-owner alternatives."
                .to_owned(),
        );
    }
    if signals.loop_under_lock_count > 0 {
        questions.push(format!(
            "Can the O(N) loop/scan inside `{adt_name}`'s critical section be replaced with an O(1)/O(log N) structure (e.g. LRU list/heap) or moved off-lock?"
        ));
    }
    if signals.non_trivial_drop_count > 0 {
        questions.push(format!(
            "Can the value dropped inside `{adt_name}`'s critical section be returned/moved out so teardown runs off-lock?"
        ));
    }
    if signals.disjoint_cluster_count >= 2 {
        questions.push(format!(
            "`{adt_name}` has {} disjoint field/method clusters — should these independent responsibilities be split into separate structs?",
            signals.disjoint_cluster_count
        ));
    }
    if signals.leaky_pub_sync_count > 0 {
        questions.push(format!(
            "Should the `pub` synchronization/interior-mutability field(s) on `{adt_name}` be encapsulated behind methods so callers cannot bypass invariants or memory orderings?"
        ));
    }
    if signals.in_cycle {
        questions.push(format!(
            "Can the cyclic dependency involving `{adt_name}` be broken by extracting a shared interface/event type or inverting ownership?"
        ));
    }
    if signals.is_high_fan_coupling {
        questions.push(format!(
            "`{adt_name}` has fan_in={} and fan_out={} — is it becoming a god-object hub that should delegate through narrower boundaries?",
            signals.fan_in, signals.fan_out
        ));
    }
    if (signals.has_resource_inner || signals.has_pool_inner) && signals.lock_across_blocking_count == 0 {
        questions.push(format!(
            "Does `{adt_name}` need a shared lock around a resource/pool, or does per-worker/actor ownership tell the concurrency story more honestly?"
        ));
    }
    if signals.blocking_lock_count >= 1
        && signals.lock_across_blocking_count == 0
        && signals.nested_lock_count == 0
    {
        questions.push(format!(
            "Is shared mutability on `{adt_name}` genuinely required by concurrent callers, or can ownership/handle passing eliminate the lock?"
        ));
    }
    if signals.panic_under_lock_count > 0 {
        questions.push(format!(
            "`{adt_name}` has {} explicit panic/unwrap site(s) while holding a lock guard — can unwinding poison the lock or leave invariants/permits leaked?",
            signals.panic_under_lock_count
        ));
    }
    if signals.unbounded_collection_count > 0 {
        questions.push(format!(
            "`{adt_name}` grows {} collection field(s) monotonically with zero eviction or cap — what bounds memory growth (or can a `costproof` space bound prove it)?",
            signals.unbounded_collection_count
        ));
    }
    if signals.is_bespoke_scheduler {
        questions.push(format!(
            "Is `{adt_name}` reinventing mailbox/fairness scheduling that belongs to the surrounding runtime, and how does it prevent starvation?"
        ));
    }
    questions
}

fn build_impact_cone(tcx: TyCtxt<'_>, adt_def_id: LocalDefId, mir: &MirSummary) -> ImpactCone {
    let method_ids = mir.adt_methods.get(&adt_def_id).cloned().unwrap_or_default();
    let mut methods = Vec::new();
    let mut caller_ids = FxHashSet::default();

    for &method_id in &method_ids {
        methods.push(ConeSymbol {
            name: tcx.def_path_str(method_id.to_def_id()),
            span: Some(span_to_source_span(tcx, tcx.source_span(method_id))),
        });
        if let Some(callers) = mir.callers_of.get(&method_id) {
            for &caller in callers {
                if !method_ids.contains(&caller) {
                    caller_ids.insert(caller);
                }
            }
        }
    }

    let mut callers: Vec<ConeSymbol> = caller_ids
        .into_iter()
        .map(|caller_id| ConeSymbol {
            name: tcx.def_path_str(caller_id.to_def_id()),
            span: Some(span_to_source_span(tcx, tcx.def_span(caller_id.to_def_id()))),
        })
        .collect();

    methods.sort_by(|a, b| a.name.cmp(&b.name));
    callers.sort_by(|a, b| a.name.cmp(&b.name));
    ImpactCone { methods, callers }
}

fn build_thread_spawn_frame(mir: &MirSummary) -> AttentionFrame {
    let mut regions = Vec::new();
    let mut facts = Vec::new();
    let mut methods = Vec::new();
    let mut seen_methods = BTreeSet::new();

    for site in &mir.thread_spawns {
        regions.push(Region {
            symbol: site.caller_name.clone(),
            ty: site.callee_name.clone(),
            span: site.span.clone(),
        });
        facts.push(CompilerFact {
            category: FactCategory::ThreadOrPoolSpawn,
            detail: format!("`{}` invokes `{}`.", site.caller_name, site.callee_name),
            span: Some(site.span.clone()),
        });
        if seen_methods.insert(site.caller_name.clone()) {
            methods.push(ConeSymbol { name: site.caller_name.clone(), span: Some(site.span.clone()) });
        }
    }

    let mut features = empty_feature_vector();
    features.insert("thread_spawns".to_owned(), sat_u32(mir.thread_spawns.len()));

    let mut frame = AttentionFrame {
        frame_id: "sync:thread_spawns".to_owned(),
        axis: "concurrency.execution_ownership".to_owned(),
        kind: ObligationKind::Concern,
        salience: 75,
        summary: format!(
            "Crate spawns {} OS thread(s) or global thread-pool job(s) directly.",
            mir.thread_spawns.len()
        ),
        regions,
        compiler_facts: facts,
        impact_cone: ImpactCone { methods, callers: Vec::new() },
        obligation: Obligation {
            mode: ObligationMode::JustifyOrAlternatives,
            questions: vec![
                "Who owns the concurrency budget and lifecycle/shutdown of these spawned threads or global pool calls?"
                    .to_owned(),
                "Should this work run through an explicit bounded executor instead of ad-hoc spawning?".to_owned(),
            ],
        },
        features,
        fingerprint: String::new(),
    };
    frame.fingerprint = compute_frame_fingerprint(&frame);
    frame
}

fn build_module_cycle_frame(cycle: &ModuleCycle) -> AttentionFrame {
    let label = cycle.modules.join(" <-> ");
    let first = cycle.modules.first().map(String::as_str).unwrap_or("root");
    let regions = cycle
        .modules
        .iter()
        .map(|module| Region {
            symbol: module.clone(),
            ty: "module".to_owned(),
            span: SourceSpan {
                file: String::new(),
                start_line: 1,
                start_column: 1,
                end_line: 1,
                end_column: 1,
            },
        })
        .collect();
    let facts = vec![CompilerFact {
        category: FactCategory::CyclicDependency,
        detail: format!("Modules form a strongly connected dependency cycle: {label}."),
        span: None,
    }];
    let mut features = empty_feature_vector();
    features.insert("in_cycle".to_owned(), 1);

    let mut frame = AttentionFrame {
        frame_id: format!("macro:module_cycle:{first}"),
        axis: "architecture.coupling".to_owned(),
        kind: ObligationKind::Concern,
        salience: 82,
        summary: format!("{} modules form a cyclic dependency SCC ({label}).", cycle.modules.len()),
        regions,
        compiler_facts: facts,
        impact_cone: ImpactCone::default(),
        obligation: Obligation {
            mode: ObligationMode::JustifyOrRedesign,
            questions: vec![format!(
                "Can the module dependency cycle ({label}) be broken by moving shared types into a lower-level module?"
            )],
        },
        features,
        fingerprint: String::new(),
    };
    frame.fingerprint = compute_frame_fingerprint(&frame);
    frame
}


fn build_runtime_bridge_frames(tcx: TyCtxt<'_>, mir: &MirSummary) -> Vec<AttentionFrame> {
    if mir.runtime_bridges.is_empty() {
        return Vec::new();
    }
    let mut by_caller: BTreeMap<String, Vec<&crate::attention::mir_locks::RuntimeBridgeSite>> = BTreeMap::new();
    for site in &mir.runtime_bridges {
        by_caller.entry(site.caller_name.clone()).or_default().push(site);
    }

    let mut frames = Vec::new();
    for (caller_name, sites) in by_caller {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        let mut seen_ptr_lines = BTreeSet::new();
        let mut ptr_eq_count = 0u32;

        for site in &sites {
            regions.push(Region {
                symbol: site.caller_name.clone(),
                ty: site.callee_name.clone(),
                span: site.span.clone(),
            });
            facts.push(CompilerFact {
                category: FactCategory::AsyncSyncBridge,
                detail: format!("`{}` bridges sync/async execution via `{}`.", site.caller_name, site.callee_name),
                span: Some(site.span.clone()),
            });
            for ptr_span in &site.ptr_eq_spans {
                if seen_ptr_lines.insert(ptr_span.start_line) {
                    ptr_eq_count = ptr_eq_count.saturating_add(1);
                    facts.push(CompilerFact {
                        category: FactCategory::PtrIdentityComparison,
                        detail: format!(
                            "`{}` calls `ptr::eq` alongside a sync/async runtime bridge (comparing by-value/stack handles is often always false).",
                            site.caller_name
                        ),
                        span: Some(ptr_span.clone()),
                    });
                }
            }
        }

        let caller_def_id = sites[0].caller_def_id;
        let callers: Vec<ConeSymbol> = mir
            .callers_of
            .get(&caller_def_id)
            .map(|ids| {
                let mut list: Vec<ConeSymbol> = ids
                    .iter()
                    .map(|&id| ConeSymbol {
                        name: tcx.def_path_str(id.to_def_id()),
                        span: Some(span_to_source_span(tcx, tcx.def_span(id.to_def_id()))),
                    })
                    .collect();
                list.sort_by(|a, b| a.name.cmp(&b.name));
                list
            })
            .unwrap_or_default();

        let bridge_count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let salience = if ptr_eq_count > 0 || bridge_count >= 2 { 92 } else { 84 };
        let summary = if ptr_eq_count > 0 {
            format!("`{caller_name}` combines sync/async runtime bridging (`block_on`/`block_in_place`) with raw `ptr::eq` identity checks.")
        } else {
            format!("`{caller_name}` invokes {bridge_count} sync/async runtime bridge call(s) (`block_on`/`block_in_place`).")
        };

        let mut questions = vec![
            format!("Prove `{caller_name}` cannot invoke `block_on` directly from an active async worker thread (causing deadlock), and cannot invoke `block_in_place` on a current-thread runtime (causing panic)."),
        ];
        if ptr_eq_count > 0 {
            questions.push(format!(
                "Does `ptr::eq` in `{caller_name}` compare stack/by-value handle addresses (which will be false even for the same runtime) instead of real runtime identity?"
            ));
        }

        let mut features = empty_feature_vector();
        features.insert("async_sync_bridge".to_owned(), bridge_count);
        if ptr_eq_count > 0 {
            features.insert("ptr_identity_comparison".to_owned(), ptr_eq_count);
        }
        features.insert("fan_in".to_owned(), u32::try_from(callers.len()).unwrap_or(u32::MAX));

        let mut frame = AttentionFrame {
            frame_id: format!("bridge:{caller_name}"),
            axis: "concurrency.runtime_bridge".to_owned(),
            kind: ObligationKind::Concern,
            salience,
            summary,
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol {
                    name: caller_name,
                    span: Some(span_to_source_span(tcx, tcx.source_span(caller_def_id))),
                }],
                callers,
            },
            obligation: Obligation { mode: ObligationMode::JustifyOrRedesign, questions },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }
    frames
}


fn build_unbounded_wait_frames(tcx: TyCtxt<'_>, mir: &MirSummary) -> Vec<AttentionFrame> {
    if mir.unbounded_waits.is_empty() {
        return Vec::new();
    }
    let mut by_caller: BTreeMap<String, Vec<&crate::attention::mir_locks::UnboundedWaitSite>> = BTreeMap::new();
    for site in &mir.unbounded_waits {
        by_caller.entry(site.caller_name.clone()).or_default().push(site);
    }

    let mut frames = Vec::new();
    for (caller_name, sites) in by_caller {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region {
                symbol: site.caller_name.clone(),
                ty: site.callee_name.clone(),
                span: site.span.clone(),
            });
            facts.push(CompilerFact {
                category: FactCategory::UnboundedIoWait,
                detail: format!(
                    "`{}` performs blocking/network/process wait `{}` with no timeout or deadline guard in scope.",
                    site.caller_name, site.callee_name
                ),
                span: Some(site.span.clone()),
            });
        }
        let caller_def_id = sites[0].caller_def_id;
        let callers: Vec<ConeSymbol> = mir
            .callers_of
            .get(&caller_def_id)
            .map(|ids| {
                let mut list: Vec<ConeSymbol> = ids
                    .iter()
                    .map(|&id| ConeSymbol {
                        name: tcx.def_path_str(id.to_def_id()),
                        span: Some(span_to_source_span(tcx, tcx.def_span(id.to_def_id()))),
                    })
                    .collect();
                list.sort_by(|a, b| a.name.cmp(&b.name));
                list
            })
            .unwrap_or_default();

        let wait_count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("unbounded_io_wait".to_owned(), wait_count);
        features.insert("fan_in".to_owned(), u32::try_from(callers.len()).unwrap_or(u32::MAX));

        let mut frame = AttentionFrame {
            frame_id: format!("wait:{caller_name}"),
            axis: "liveness.unbounded_wait".to_owned(),
            kind: ObligationKind::Concern,
            salience: 86,
            summary: format!(
                "`{caller_name}` invokes {wait_count} network/DNS/process wait call(s) with no visible timeout or deadline."
            ),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol {
                    name: caller_name.clone(),
                    span: Some(span_to_source_span(tcx, tcx.source_span(caller_def_id))),
                }],
                callers,
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "What deadline or cancellation mechanism bounds `{caller_name}` if the peer, DNS resolver, or child process stalls indefinitely?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }
    frames
}


fn build_deep_hazard_frames(tcx: TyCtxt<'_>, mir: &MirSummary, hazards: &HazardsSummary) -> Vec<AttentionFrame> {
    let mut frames = Vec::new();

    // 1. Drop impl hazards
    let mut drops_by_fn: BTreeMap<String, Vec<&crate::attention::hazards::DropHazardSite>> = BTreeMap::new();
    for site in &hazards.drop_hazards {
        drops_by_fn.entry(site.drop_fn_name.clone()).or_default().push(site);
    }
    for (fn_name, sites) in drops_by_fn {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region { symbol: site.drop_fn_name.clone(), ty: site.callee_name.clone(), span: site.span.clone() });
            let detail = match site.kind {
                DropHazardKind::PanicInDrop => format!(
                    "`{}` can panic via `{}` inside `Drop::drop` (triggers immediate process abort if already unwinding).",
                    site.drop_fn_name, site.callee_name
                ),
                DropHazardKind::BlockingInDrop => format!(
                    "`{}` performs blocking/lock call `{}` inside `Drop::drop` (risks deadlock or executor stall on drop).",
                    site.drop_fn_name, site.callee_name
                ),
            };
            facts.push(CompilerFact { category: FactCategory::DropHazard, detail, span: Some(site.span.clone()) });
        }
        let fn_def_id = sites[0].drop_fn_def_id;
        let count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("drop_hazard".to_owned(), count);
        let mut frame = AttentionFrame {
            frame_id: format!("drop:{fn_name}"),
            axis: "safety.drop_hazard".to_owned(),
            kind: ObligationKind::Concern,
            salience: 90,
            summary: format!("`{fn_name}` performs {count} panic or blocking/lock operation(s) inside `Drop::drop`."),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: fn_name.clone(), span: Some(span_to_source_span(tcx, tcx.source_span(fn_def_id))) }],
                callers: Vec::new(),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "Can `{fn_name}` move fallible/blocking cleanup into an explicit `close()`/`flush()` method so `Drop::drop` is infallible and non-blocking?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 2. Silently discarded I/O / channel Result
    let mut ignored_by_fn: BTreeMap<String, Vec<&crate::attention::hazards::IgnoredIoResultSite>> = BTreeMap::new();
    for site in &hazards.ignored_io_results {
        ignored_by_fn.entry(site.caller_name.clone()).or_default().push(site);
    }
    for (fn_name, sites) in ignored_by_fn {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region { symbol: site.caller_name.clone(), ty: site.callee_name.clone(), span: site.span.clone() });
            facts.push(CompilerFact {
                category: FactCategory::IgnoredIoResult,
                detail: format!("`{}` silently discards the `Result` of `{}` without inspecting `Err`.", site.caller_name, site.callee_name),
                span: Some(site.span.clone()),
            });
        }
        let fn_def_id = sites[0].caller_def_id;
        let count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("ignored_io_result".to_owned(), count);
        let mut frame = AttentionFrame {
            frame_id: format!("io_err:{fn_name}"),
            axis: "reliability.ignored_error".to_owned(),
            kind: ObligationKind::Concern,
            salience: 86,
            summary: format!("`{fn_name}` silently discards {count} critical I/O, durability, or channel `Result`(s)."),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: fn_name.clone(), span: Some(span_to_source_span(tcx, tcx.source_span(fn_def_id))) }],
                callers: callers_of_fn(tcx, mir, fn_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "Why does `{fn_name}` discard the `Result` instead of propagating or logging failure (can silent I/O or send failure corrupt state)?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 3. Quadratic loop ops (`Vec::remove`, `slice::contains`, whole-collection clone inside CFG loop)
    let mut quad_by_fn: BTreeMap<String, Vec<&crate::attention::hazards::QuadraticLoopSite>> = BTreeMap::new();
    for site in &hazards.quadratic_loop_ops {
        quad_by_fn.entry(site.caller_name.clone()).or_default().push(site);
    }
    for (fn_name, sites) in quad_by_fn {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region { symbol: site.caller_name.clone(), ty: site.callee_name.clone(), span: site.span.clone() });
            facts.push(CompilerFact {
                category: FactCategory::QuadraticLoopOp,
                detail: format!("`{}` calls O(N) operation `{}` inside a MIR loop (potential O(N^2) scaling or queue-evasion swap).", site.caller_name, site.callee_name),
                span: Some(site.span.clone()),
            });
        }
        let fn_def_id = sites[0].caller_def_id;
        let count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("quadratic_loop_op".to_owned(), count);
        let mut frame = AttentionFrame {
            frame_id: format!("perf:{fn_name}"),
            axis: "complexity.quadratic_loop".to_owned(),
            kind: ObligationKind::Concern,
            salience: 84,
            summary: format!("`{fn_name}` executes {count} O(N) operation(s) inside a loop (potential O(N^2) blowup)."),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: fn_name.clone(), span: Some(span_to_source_span(tcx, tcx.source_span(fn_def_id))) }],
                callers: callers_of_fn(tcx, mir, fn_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "Is the loop in `{fn_name}` provably bounded (e.g. via `costproof`), or should the O(N) op be replaced with a `VecDeque`/`HashSet`/`swap_remove`?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 4. Unsafe escape-hatch boundaries
    let mut unsafe_by_owner: BTreeMap<String, Vec<&crate::attention::hazards::UnsafeBoundarySite>> = BTreeMap::new();
    for site in &hazards.unsafe_boundaries {
        unsafe_by_owner.entry(site.owner_name.clone()).or_default().push(site);
    }
    for (owner_name, sites) in unsafe_by_owner {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region { symbol: site.owner_name.clone(), ty: "unsafe".to_owned(), span: site.span.clone() });
            facts.push(CompilerFact {
                category: FactCategory::UnsafeBoundary,
                detail: site.detail.clone(),
                span: Some(site.span.clone()),
            });
        }
        let owner_def_id = sites[0].owner_def_id;
        let count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("unsafe_boundary".to_owned(), count);
        let mut frame = AttentionFrame {
            frame_id: format!("unsafe:{owner_name}"),
            axis: "safety.unsafe_boundary".to_owned(),
            kind: ObligationKind::Concern,
            salience: 88,
            summary: format!("`{owner_name}` relies on {count} `unsafe` memory/concurrency invariant(s)."),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: owner_name.clone(), span: Some(span_to_source_span(tcx, tcx.source_span(owner_def_id))) }],
                callers: callers_of_fn(tcx, mir, owner_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "State the exact `SAFETY:` proof for `{owner_name}` — can safe Rust eliminate this `unsafe` escape hatch?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 5. Async cancellation-unsafe mutation across `.await`
    for site in &hazards.cancel_unsafe_awaits {
        let mut features = empty_feature_vector();
        features.insert("mutation_across_await".to_owned(), 1);
        let mut frame = AttentionFrame {
            frame_id: format!("async_cancel:{}", site.caller_name),
            axis: "async.cancellation_safety".to_owned(),
            kind: ObligationKind::Concern,
            salience: 88,
            summary: format!("`{}` mutates `&mut` state both before and after a `.await` suspension point (cancellation-safety hazard).", site.caller_name),
            regions: vec![
                Region { symbol: site.caller_name.clone(), ty: "await_yield".to_owned(), span: site.yield_span.clone() },
            ],
            compiler_facts: vec![
                CompilerFact {
                    category: FactCategory::MutationAcrossAwait,
                    detail: format!(
                        "`{}` writes `&mut` state at {}, suspends at `.await` ({}), and mutates again after resume ({}). Dropping the future at `.await` leaves half-mutated state.",
                        site.caller_name,
                        site.before_span.display_short(),
                        site.yield_span.display_short(),
                        site.after_span.display_short(),
                    ),
                    span: Some(site.yield_span.clone()),
                },
            ],
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol {
                    name: site.caller_name.clone(),
                    span: Some(span_to_source_span(tcx, tcx.source_span(site.caller_def_id))),
                }],
                callers: callers_of_fn(tcx, mir, site.caller_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "If `{}` is cancelled/dropped at `.await` (e.g. inside `select!` or a timeout), is the mutated `&mut` state still valid, or should mutation commit only after `.await`?",
                    site.caller_name
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 6. Static AB-BA lock-order inversion cycles
    for inv in &mir.lock_order_inversions {
        let mut features = empty_feature_vector();
        features.insert("lock_order_inversion".to_owned(), 1);
        let mut frame = AttentionFrame {
            frame_id: format!("deadlock:{}<->{}", inv.lock_a, inv.lock_b),
            axis: "concurrency.lock_order_inversion".to_owned(),
            kind: ObligationKind::Concern,
            salience: 98,
            summary: format!("Static AB-BA lock-order inversion between `{}` and `{}`.", inv.lock_a, inv.lock_b),
            regions: vec![
                Region { symbol: inv.ab_method.clone(), ty: format!("{} -> {}", inv.lock_a, inv.lock_b), span: inv.ab_span.clone() },
                Region { symbol: inv.ba_method.clone(), ty: format!("{} -> {}", inv.lock_b, inv.lock_a), span: inv.ba_span.clone() },
            ],
            compiler_facts: vec![CompilerFact {
                category: FactCategory::LockOrderInversion,
                detail: format!(
                    "`{}` acquires `{}` while holding `{}` ({}), while `{}` acquires `{}` while holding `{}` ({}) — static AB-BA deadlock cycle.",
                    inv.ab_method, inv.lock_b, inv.lock_a, inv.ab_span.display_short(),
                    inv.ba_method, inv.lock_a, inv.lock_b, inv.ba_span.display_short(),
                ),
                span: Some(inv.ab_span.clone()),
            }],
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol {
                    name: inv.ab_method.clone(),
                    span: Some(span_to_source_span(tcx, tcx.source_span(inv.ab_method_def_id))),
                }],
                callers: callers_of_fn(tcx, mir, inv.ab_method_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "Enforce a single global lock order between `{}` and `{}` (or merge/eliminate one lock) to prevent AB-BA deadlock.",
                    inv.lock_a, inv.lock_b
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 7. Unbounded channels
    let mut chans_by_fn: BTreeMap<String, Vec<&crate::attention::hazards::UnboundedChannelSite>> = BTreeMap::new();
    for site in &hazards.unbounded_channels {
        chans_by_fn.entry(site.caller_name.clone()).or_default().push(site);
    }
    for (fn_name, sites) in chans_by_fn {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region { symbol: site.caller_name.clone(), ty: site.callee_name.clone(), span: site.span.clone() });
            facts.push(CompilerFact {
                category: FactCategory::UnboundedChannel,
                detail: format!("`{}` creates unbounded channel `{}` with no backpressure cap.", site.caller_name, site.callee_name),
                span: Some(site.span.clone()),
            });
        }
        let fn_def_id = sites[0].caller_def_id;
        let count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("unbounded_channel".to_owned(), count);
        let mut frame = AttentionFrame {
            frame_id: format!("channel:{fn_name}"),
            axis: "bounds.unbounded_channel".to_owned(),
            kind: ObligationKind::Concern,
            salience: 80,
            summary: format!("`{fn_name}` allocates {count} unbounded channel(s) with no backpressure limit."),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: fn_name.clone(), span: Some(span_to_source_span(tcx, tcx.source_span(fn_def_id))) }],
                callers: callers_of_fn(tcx, mir, fn_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "What bounds producer backlog on the unbounded channel in `{fn_name}`, or can it use a bounded channel with backpressure?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 8. Unsynced disk rename mutations
    let mut disk_by_fn: BTreeMap<String, Vec<&crate::attention::hazards::UnsyncedDiskSite>> = BTreeMap::new();
    for site in &hazards.unsynced_disk_mutations {
        disk_by_fn.entry(site.caller_name.clone()).or_default().push(site);
    }
    for (fn_name, sites) in disk_by_fn {
        let mut regions = Vec::new();
        let mut facts = Vec::new();
        for site in &sites {
            regions.push(Region { symbol: site.caller_name.clone(), ty: site.callee_name.clone(), span: site.span.clone() });
            facts.push(CompilerFact {
                category: FactCategory::UnsyncedDiskMutation,
                detail: format!("`{}` calls `{}` with no `sync_all`/`sync_data` durability barrier in scope.", site.caller_name, site.callee_name),
                span: Some(site.span.clone()),
            });
        }
        let fn_def_id = sites[0].caller_def_id;
        let count = u32::try_from(sites.len()).unwrap_or(u32::MAX);
        let mut features = empty_feature_vector();
        features.insert("unsynced_disk_mutation".to_owned(), count);
        let mut frame = AttentionFrame {
            frame_id: format!("disk:{fn_name}"),
            axis: "durability.unsynced_disk".to_owned(),
            kind: ObligationKind::Concern,
            salience: 84,
            summary: format!("`{fn_name}` performs {count} disk rename(s) without an explicit `sync_all`/`sync_data` barrier."),
            regions,
            compiler_facts: facts,
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol { name: fn_name.clone(), span: Some(span_to_source_span(tcx, tcx.source_span(fn_def_id))) }],
                callers: callers_of_fn(tcx, mir, fn_def_id),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "Is crash-durability required for `{fn_name}` (should the written file/parent dir be synced via `sync_all` before/after `rename`)?"
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    // 9. Oversized enum variant skew / oversized async coroutine layout
    for site in &hazards.oversized_layouts {
        let mut features = empty_feature_vector();
        features.insert("oversized_layout".to_owned(), 1);
        let mut frame = AttentionFrame {
            frame_id: format!("layout:{}", site.item_name),
            axis: "memory.oversized_layout".to_owned(),
            kind: ObligationKind::Concern,
            salience: 78,
            summary: format!("`{}` has an oversized {}-byte layout.", site.item_name, site.size_bytes),
            regions: vec![Region { symbol: site.item_name.clone(), ty: format!("{} bytes", site.size_bytes), span: site.span.clone() }],
            compiler_facts: vec![CompilerFact {
                category: FactCategory::OversizedLayout,
                detail: site.detail.clone(),
                span: Some(site.span.clone()),
            }],
            impact_cone: ImpactCone {
                methods: vec![ConeSymbol {
                    name: site.item_name.clone(),
                    span: Some(span_to_source_span(tcx, tcx.source_span(site.item_def_id))),
                }],
                callers: Vec::new(),
            },
            obligation: Obligation {
                mode: ObligationMode::JustifyOrRedesign,
                questions: vec![format!(
                    "Can `{}` box its large variant / future state to cut stack and move overhead (or is the {}-byte inline layout intentional)?",
                    site.item_name, site.size_bytes
                )],
            },
            features,
            fingerprint: String::new(),
        };
        frame.fingerprint = compute_frame_fingerprint(&frame);
        frames.push(frame);
    }

    frames
}

fn callers_of_fn(tcx: TyCtxt<'_>, mir: &MirSummary, def_id: LocalDefId) -> Vec<ConeSymbol> {
    mir.callers_of
        .get(&def_id)
        .map(|ids| {
            let mut list: Vec<ConeSymbol> = ids
                .iter()
                .map(|&id| ConeSymbol {
                    name: tcx.def_path_str(id.to_def_id()),
                    span: Some(span_to_source_span(tcx, tcx.def_span(id.to_def_id()))),
                })
                .collect();
            list.sort_by(|a, b| a.name.cmp(&b.name));
            list
        })
        .unwrap_or_default()
}
