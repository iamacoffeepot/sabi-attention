//! Core data structures for quantized attention frames and compiler facts.

use std::collections::BTreeMap;

/// Full attention report emitted for one compiled crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionReport {
    pub crate_name: String,
    pub analyzed_adts: u64,
    pub analyzed_bodies: u64,
    pub frames: Vec<AttentionFrame>,
}

/// One quantized unit of attention, grouping coupled regions that form a single review obligation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionFrame {
    pub frame_id: String,
    pub axis: String,
    pub kind: ObligationKind,
    /// Salience score in `0..=100`, used to rank frames under an attention budget.
    pub salience: u8,
    pub summary: String,
    pub regions: Vec<Region>,
    pub compiler_facts: Vec<CompilerFact>,
    pub impact_cone: ImpactCone,
    pub obligation: Obligation,
    /// Structured MIR/HIR feature counts for downstream ranking and scoring.
    pub features: BTreeMap<String, u32>,
    /// Deterministic fingerprint over structure, MIR facts, features, and impact cone.
    pub fingerprint: String,
}

/// Classification of the engineering pressure behind an attention frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObligationKind {
    FormalFailure,
    Concern,
    Taste,
}

impl ObligationKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FormalFailure => "formal_failure",
            Self::Concern => "concern",
            Self::Taste => "taste",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "formal_failure" => Some(Self::FormalFailure),
            "concern" => Some(Self::Concern),
            "taste" => Some(Self::Taste),
            _ => None,
        }
    }
}

/// Operational role of an attention frame in the steering loop.
///
/// - [`FrameRole::Defect`]: an actionable bug or anti-pattern expected to close to `0` when fixed.
///   Eligible to gate `Stop` / `ClaudeCodeStop` hooks.
/// - [`FrameRole::Hotspot`]: a legitimate high-risk review surface (such as an `unsafe` boundary
///   or a clean lock-holding struct) that should pull reviewer eyes when edited and close via a
///   semantic-fingerprint ledger sign-off rather than forcing an agent rewrite loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRole {
    Defect,
    Hotspot,
}

impl FrameRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Defect => "defect",
            Self::Hotspot => "hotspot",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "defect" => Some(Self::Defect),
            "hotspot" => Some(Self::Hotspot),
            _ => None,
        }
    }
}

/// What kind of response closes this attention frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObligationMode {
    FixRequired,
    JustifyOrRedesign,
    JustifyOrAlternatives,
}

impl ObligationMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FixRequired => "fix_required",
            Self::JustifyOrRedesign => "justify_or_redesign",
            Self::JustifyOrAlternatives => "justify_or_alternatives",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "fix_required" => Some(Self::FixRequired),
            "justify_or_redesign" => Some(Self::JustifyOrRedesign),
            "justify_or_alternatives" => Some(Self::JustifyOrAlternatives),
            _ => None,
        }
    }
}

/// One source symbol contributing to an attention frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub symbol: String,
    pub ty: String,
    pub span: SourceSpan,
}

/// Source location with 1-based lines and columns.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SourceSpan {
    pub file: String,
    pub start_line: u32,
    pub start_column: u32,
    pub end_line: u32,
    pub end_column: u32,
}

impl SourceSpan {
    #[must_use]
    pub fn display_short(&self) -> String {
        if self.start_line == self.end_line {
            format!("{}:{}", self.file, self.start_line)
        } else {
            format!("{}:{}-{}", self.file, self.start_line, self.end_line)
        }
    }
}

/// Category of a compiler-verified fact extracted from HIR, `TyCtxt`, or MIR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactCategory {
    InnerType,
    LockAcrossBlockingOrExternal,
    NestedLock,
    NonTrivialDropUnderLock,
    ShortInMemoryUnderLock,
    CoupledSyncFields,
    ThreadOrPoolSpawn,
    BespokeSchedulerPattern,
    LoopUnderLock,
    AllocUnderLock,
    DisjointFieldClusters,
    LeakyPubSyncField,
    CyclicDependency,
    HighFanCoupling,
    AsyncSyncBridge,
    PtrIdentityComparison,
    PanicUnderLock,
    UnboundedCollection,
    UnboundedIoWait,
    DropHazard,
    IgnoredIoResult,
    QuadraticLoopOp,
    UnsafeBoundary,
    MutationAcrossAwait,
    LockOrderInversion,
    UnboundedChannel,
    UnsyncedDiskMutation,
    OversizedLayout,
    CostproofDischarged,
    CostproofConfirmed,
    CostproofConditional,
    CostproofTelemetry,
    CostproofUnproved,
}

impl FactCategory {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InnerType => "inner_type",
            Self::LockAcrossBlockingOrExternal => "lock_across_blocking_or_external",
            Self::NestedLock => "nested_lock",
            Self::NonTrivialDropUnderLock => "non_trivial_drop_under_lock",
            Self::ShortInMemoryUnderLock => "short_in_memory_under_lock",
            Self::CoupledSyncFields => "coupled_sync_fields",
            Self::ThreadOrPoolSpawn => "thread_or_pool_spawn",
            Self::BespokeSchedulerPattern => "bespoke_scheduler_pattern",
            Self::LoopUnderLock => "loop_under_lock",
            Self::AllocUnderLock => "alloc_under_lock",
            Self::DisjointFieldClusters => "disjoint_field_clusters",
            Self::LeakyPubSyncField => "leaky_pub_sync_field",
            Self::CyclicDependency => "cyclic_dependency",
            Self::HighFanCoupling => "high_fan_coupling",
            Self::AsyncSyncBridge => "async_sync_bridge",
            Self::PtrIdentityComparison => "ptr_identity_comparison",
            Self::PanicUnderLock => "panic_under_lock",
            Self::UnboundedCollection => "unbounded_collection",
            Self::UnboundedIoWait => "unbounded_io_wait",
            Self::DropHazard => "drop_hazard",
            Self::IgnoredIoResult => "ignored_io_result",
            Self::QuadraticLoopOp => "quadratic_loop_op",
            Self::UnsafeBoundary => "unsafe_boundary",
            Self::MutationAcrossAwait => "mutation_across_await",
            Self::LockOrderInversion => "lock_order_inversion",
            Self::UnboundedChannel => "unbounded_channel",
            Self::UnsyncedDiskMutation => "unsynced_disk_mutation",
            Self::OversizedLayout => "oversized_layout",
            Self::CostproofDischarged => "costproof_discharged",
            Self::CostproofConfirmed => "costproof_confirmed",
            Self::CostproofConditional => "costproof_conditional",
            Self::CostproofTelemetry => "costproof_telemetry",
            Self::CostproofUnproved => "costproof_unproved",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "inner_type" => Some(Self::InnerType),
            "lock_across_blocking_or_external" => Some(Self::LockAcrossBlockingOrExternal),
            "nested_lock" => Some(Self::NestedLock),
            "non_trivial_drop_under_lock" => Some(Self::NonTrivialDropUnderLock),
            "short_in_memory_under_lock" => Some(Self::ShortInMemoryUnderLock),
            "coupled_sync_fields" => Some(Self::CoupledSyncFields),
            "thread_or_pool_spawn" => Some(Self::ThreadOrPoolSpawn),
            "bespoke_scheduler_pattern" => Some(Self::BespokeSchedulerPattern),
            "loop_under_lock" => Some(Self::LoopUnderLock),
            "alloc_under_lock" => Some(Self::AllocUnderLock),
            "disjoint_field_clusters" => Some(Self::DisjointFieldClusters),
            "leaky_pub_sync_field" => Some(Self::LeakyPubSyncField),
            "cyclic_dependency" => Some(Self::CyclicDependency),
            "high_fan_coupling" => Some(Self::HighFanCoupling),
            "async_sync_bridge" => Some(Self::AsyncSyncBridge),
            "ptr_identity_comparison" => Some(Self::PtrIdentityComparison),
            "panic_under_lock" => Some(Self::PanicUnderLock),
            "unbounded_collection" => Some(Self::UnboundedCollection),
            "unbounded_io_wait" => Some(Self::UnboundedIoWait),
            "drop_hazard" => Some(Self::DropHazard),
            "ignored_io_result" => Some(Self::IgnoredIoResult),
            "quadratic_loop_op" => Some(Self::QuadraticLoopOp),
            "unsafe_boundary" => Some(Self::UnsafeBoundary),
            "mutation_across_await" => Some(Self::MutationAcrossAwait),
            "lock_order_inversion" => Some(Self::LockOrderInversion),
            "unbounded_channel" => Some(Self::UnboundedChannel),
            "unsynced_disk_mutation" => Some(Self::UnsyncedDiskMutation),
            "oversized_layout" => Some(Self::OversizedLayout),
            "costproof_discharged" => Some(Self::CostproofDischarged),
            "costproof_confirmed" => Some(Self::CostproofConfirmed),
            "costproof_conditional" => Some(Self::CostproofConditional),
            "costproof_telemetry" => Some(Self::CostproofTelemetry),
            "costproof_unproved" => Some(Self::CostproofUnproved),
            _ => None,
        }
    }
}

/// One ground-truth fact extracted by the compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilerFact {
    pub category: FactCategory,
    pub detail: String,
    pub span: Option<SourceSpan>,
}

/// Methods and callers forming the minimal neighborhood needed to reason about a frame.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ImpactCone {
    pub methods: Vec<ConeSymbol>,
    pub callers: Vec<ConeSymbol>,
}

/// One symbol in an impact cone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConeSymbol {
    pub name: String,
    pub span: Option<SourceSpan>,
}

/// The explicit proof or justification obligation attached to a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Obligation {
    pub mode: ObligationMode,
    pub questions: Vec<String>,
}

impl AttentionFrame {
    /// Classifies whether this frame is an actionable [`FrameRole::Defect`] (expected to close on
    /// fix) or a [`FrameRole::Hotspot`] (review surface closed by semantic-fingerprint sign-off).
    #[must_use]
    pub fn role(&self) -> FrameRole {
        if self.kind == ObligationKind::FormalFailure {
            return FrameRole::Defect;
        }
        let has_defect_fact = self.compiler_facts.iter().any(|fact| {
            matches!(
                fact.category,
                FactCategory::LockOrderInversion
                    | FactCategory::LockAcrossBlockingOrExternal
                    | FactCategory::NestedLock
                    | FactCategory::PanicUnderLock
                    | FactCategory::AsyncSyncBridge
                    | FactCategory::PtrIdentityComparison
                    | FactCategory::UnsyncedDiskMutation
                    | FactCategory::UnboundedChannel
                    | FactCategory::UnboundedIoWait
                    | FactCategory::IgnoredIoResult
                    | FactCategory::QuadraticLoopOp
                    | FactCategory::MutationAcrossAwait
                    | FactCategory::DropHazard
                    | FactCategory::OversizedLayout
                    | FactCategory::UnboundedCollection
                    | FactCategory::LoopUnderLock
                    | FactCategory::AllocUnderLock
            )
        });
        if has_defect_fact {
            return FrameRole::Defect;
        }
        let defect_feature_keys = [
            "lock_order_inversion",
            "lock_across_blocking",
            "nested_locks",
            "panic_under_lock",
            "async_sync_bridge",
            "ptr_identity_comparison",
            "unsynced_disk_mutation",
            "unbounded_channel",
            "unbounded_io_wait",
            "ignored_io_result",
            "quadratic_loop_op",
            "mutation_across_await",
            "drop_hazard",
            "oversized_layout",
            "unbounded_collection",
            "loop_under_lock",
            "alloc_under_lock",
        ];
        if defect_feature_keys
            .iter()
            .any(|key| self.features.get(*key).copied().unwrap_or(0) > 0)
        {
            FrameRole::Defect
        } else {
            FrameRole::Hotspot
        }
    }
}
