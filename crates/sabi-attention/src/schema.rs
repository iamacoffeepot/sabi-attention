//! Four-scale (`body`, `type`, `graph`, `cost`) canonical feature schema with explicit
//! `Present(u32) | Missing` representation for lossless retroactive axis additions.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::cost_bridge::{AsymptoticClass, CostEvidence, CostLedgerEntry};
use crate::json::{JsonValue, parse_json, write_json_string};
use crate::model::AttentionFrame;

/// Current canonical feature schema version (v2 adds Q-table axes and first-class `sabi-cost` features).
pub const SCHEMA_VERSION: u32 = 2;

/// Structural scale at which a compiler or proof feature is extracted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FeatureScale {
    /// Function-body / MIR CFG scale (locks across await, torn transitions, loops).
    Body,
    /// Struct / enum / layout scale (sync fields, disjoint clusters, dual indices).
    Type,
    /// Module / crate dependency-graph scale (`fan_in`, `in_cycle`, `cfg_coupled_module`).
    Graph,
    /// Formal `sabi-cost` complexity proof scale (`time`, `allocs`, `assumes`, `closed`).
    Cost,
}

impl FeatureScale {
    /// Returns the canonical wire label for this feature scale.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Type => "type",
            Self::Graph => "graph",
            Self::Cost => "cost",
        }
    }

    /// Parses a wire label into a [`FeatureScale`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "body" => Some(Self::Body),
            "type" => Some(Self::Type),
            "graph" => Some(Self::Graph),
            "cost" => Some(Self::Cost),
            _ => None,
        }
    }
}

/// Explicit presence state for a single feature axis.
///
/// Keeping `Missing` distinct from `Present(0)` ensures historical records extracted before a new
/// axis existed never falsely teach the model that the new axis was absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureValue {
    /// Feature was extracted and observed with the given non-negative integer count.
    Present(u32),
    /// Feature was not extracted for this snapshot and must be masked during training/scoring.
    Missing,
}

impl FeatureValue {
    /// Returns the observed count when [`Self::Present`], or `None` when [`Self::Missing`].
    #[must_use]
    pub const fn count(self) -> Option<u32> {
        match self {
            Self::Present(value) => Some(value),
            Self::Missing => None,
        }
    }

    /// Returns `true` when this feature was not extracted in the snapshot.
    #[must_use]
    pub const fn is_missing(self) -> bool {
        matches!(self, Self::Missing)
    }
}

/// Static metadata for a canonical feature axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureSpec {
    /// Canonical `snake_case` identifier.
    pub name: &'static str,
    /// Structural scale (`body`, `type`, `graph`, or `cost`).
    pub scale: FeatureScale,
    /// Whether unbounded counts use sublinear `ln(1 + x)` scaling.
    pub sublinear_log: bool,
    /// Concise human-readable engineering description.
    pub description: &'static str,
}

/// Complete ordered catalog of canonical v2 features (27 MIR/HIR + 6 Q-table axes + 5 `sabi-cost` axes).
pub const CANONICAL_SPECS: [FeatureSpec; 38] = [
    FeatureSpec {
        name: "sync_fields",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "synchronization primitive fields grouped inside one struct",
    },
    FeatureSpec {
        name: "blocking_locks",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "blocking mutex/rwlock acquisitions in analyzed control flow",
    },
    FeatureSpec {
        name: "lock_across_blocking",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "lock guard held across blocking I/O, await, or external calls",
    },
    FeatureSpec {
        name: "nested_locks",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "nested lock acquisition with potential lock-order deadlock risk",
    },
    FeatureSpec {
        name: "loop_under_lock",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "loop executing while a lock guard remains live",
    },
    FeatureSpec {
        name: "non_trivial_drops_under_lock",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "non-trivial Drop glue running while a lock guard is held",
    },
    FeatureSpec {
        name: "disjoint_clusters",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "disjoint state clusters under separate locks (actor-split candidate)",
    },
    FeatureSpec {
        name: "leaky_pub_sync",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "raw synchronization primitive exposed publicly across module boundaries",
    },
    FeatureSpec {
        name: "thread_spawns",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "ad-hoc thread or worker-pool spawning instead of structured concurrency",
    },
    FeatureSpec {
        name: "bespoke_scheduler",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "hand-rolled scheduler, wait loop, or custom work-dispatch pattern",
    },
    FeatureSpec {
        name: "fan_in",
        scale: FeatureScale::Graph,
        sublinear_log: true,
        description: "distinct caller/dependent fan-in amplifying blast radius of shared state",
    },
    FeatureSpec {
        name: "fan_out",
        scale: FeatureScale::Graph,
        sublinear_log: true,
        description: "distinct callee/dependency fan-out increasing coupling surface",
    },
    FeatureSpec {
        name: "in_cycle",
        scale: FeatureScale::Graph,
        sublinear_log: false,
        description: "participation in a strongly connected dependency cycle",
    },
    FeatureSpec {
        name: "async_sync_bridge",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "sync/async runtime bridging (`block_on` / `block_in_place`)",
    },
    FeatureSpec {
        name: "ptr_identity_comparison",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "raw `ptr::eq` identity check alongside concurrency control",
    },
    FeatureSpec {
        name: "panic_under_lock",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "explicit panic/unwrap/expect while holding a lock guard (poisoning risk)",
    },
    FeatureSpec {
        name: "unbounded_collection",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "monotonically growing collection field with no eviction or capacity bound",
    },
    FeatureSpec {
        name: "unbounded_io_wait",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "blocking network/DNS/process wait with no timeout or deadline guard",
    },
    FeatureSpec {
        name: "drop_hazard",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "panic or blocking lock acquisition inside `Drop::drop`",
    },
    FeatureSpec {
        name: "ignored_io_result",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "silently discarded `Result` from I/O, durability, or channel sends",
    },
    FeatureSpec {
        name: "quadratic_loop_op",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "linear scan, removal, or collection clone nested inside a MIR CFG loop",
    },
    FeatureSpec {
        name: "unsafe_boundary",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "user-authored `unsafe` block, `unsafe fn`, or `unsafe impl Send/Sync`",
    },
    FeatureSpec {
        name: "mutation_across_await",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "`async fn` mutating `&mut` state both before and after an `.await` point",
    },
    FeatureSpec {
        name: "lock_order_inversion",
        scale: FeatureScale::Graph,
        sublinear_log: false,
        description: "static AB-BA lock-order inversion cycle across call paths",
    },
    FeatureSpec {
        name: "unbounded_channel",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "unbounded channel allocation with no backpressure limit",
    },
    FeatureSpec {
        name: "unsynced_disk_mutation",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "durable disk rename/write lacking `sync_all`/`sync_data` barrier",
    },
    FeatureSpec {
        name: "oversized_layout",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "oversized ADT or enum stack layout risking copy/stack bloat",
    },
    FeatureSpec {
        name: "torn_take_replace_transition",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "field `.take()`/`mem::replace` inside closure, lock, or `Drop` with early-exit risk",
    },
    FeatureSpec {
        name: "hybrid_atomic_lock_boundary",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "mixing raw `Atomic*` stores/loads with mutex locks or `Waker::wake`",
    },
    FeatureSpec {
        name: "conditional_deadline_clock",
        scale: FeatureScale::Body,
        sublinear_log: false,
        description: "conditional `Instant`/deadline arithmetic or timer re-arming branch",
    },
    FeatureSpec {
        name: "shared_optional_state",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "shared `Arc`/`Mutex` wrapping runtime `Option<T>` lifecycle state",
    },
    FeatureSpec {
        name: "dual_index_struct",
        scale: FeatureScale::Type,
        sublinear_log: false,
        description: "struct maintaining parallel `Set`/`Map` and `Vec`/`VecDeque` indices manually",
    },
    FeatureSpec {
        name: "cfg_coupled_module",
        scale: FeatureScale::Graph,
        sublinear_log: false,
        description: "high-fan-out module fractured across multiple `#[cfg(...)]` compilation matrices",
    },
    FeatureSpec {
        name: "cost_time_class",
        scale: FeatureScale::Cost,
        sublinear_log: false,
        description: "formal `sabi-cost` time complexity ordinal (`0`=O(0)..`5`=unbounded)",
    },
    FeatureSpec {
        name: "cost_allocs_class",
        scale: FeatureScale::Cost,
        sublinear_log: false,
        description: "formal `sabi-cost` allocation complexity ordinal (`0`=O(0)..`5`=unbounded)",
    },
    FeatureSpec {
        name: "cost_assumes_count",
        scale: FeatureScale::Cost,
        sublinear_log: true,
        description: "number of unresolved callee assumptions (`assumes=`) in `sabi-cost` proof",
    },
    FeatureSpec {
        name: "cost_proof_closed",
        scale: FeatureScale::Cost,
        sublinear_log: false,
        description: "`1` when backed by a closed (`assumes=[]`) `static_mir` `sabi-cost` proof",
    },
    FeatureSpec {
        name: "cost_unproved",
        scale: FeatureScale::Cost,
        sublinear_log: false,
        description: "`1` when `sabi-cost` survey reported the function as `UNPROVED`",
    },
];

/// Looks up the static [`FeatureSpec`] for a canonical feature name.
#[must_use]
pub fn feature_spec(name: &str) -> Option<&'static FeatureSpec> {
    CANONICAL_SPECS.iter().find(|spec| spec.name == name)
}

/// Returns the [`FeatureScale`] for a feature name, defaulting to [`FeatureScale::Body`] for
/// custom experimental axes.
#[must_use]
pub fn feature_scale(name: &str) -> FeatureScale {
    feature_spec(name).map_or(FeatureScale::Body, |spec| spec.scale)
}

/// Maps an [`AsymptoticClass`] to a compact ordinal (`0..=5`) for `cost_time_class` / `cost_allocs_class`.
#[must_use]
pub const fn asymptotic_class_ordinal(class: AsymptoticClass) -> u32 {
    match class {
        AsymptoticClass::ConstantZero => 0,
        AsymptoticClass::Constant => 1,
        AsymptoticClass::Logarithmic => 2,
        AsymptoticClass::LinearOrNLogN => 3,
        AsymptoticClass::SuperLinear => 4,
        AsymptoticClass::Unbounded => 5,
    }
}

/// Applies the deterministic per-feature numeric transform (`ln(1 + x)` for unbounded counts).
#[must_use]
pub fn transform_feature_count(name: &str, count: u32) -> f64 {
    if count == 0 {
        return 0.0;
    }
    let raw = f64::from(count);
    let use_log = feature_spec(name).is_some_and(|spec| spec.sublinear_log);
    if use_log {
        raw.ln_1p()
    } else {
        raw
    }
}

/// Named sparse feature bag carrying explicit `Present(u32) | Missing` values across all 4 scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureBag {
    /// Schema version at extraction time (`1` = legacy 27 features, `2` = 4-scale + `sabi-cost`).
    pub schema_version: u32,
    /// Deterministic alphabetically ordered feature map.
    pub values: BTreeMap<String, FeatureValue>,
}

impl Default for FeatureBag {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl FeatureBag {
    /// Creates an empty feature bag at [`SCHEMA_VERSION`] where no features are yet recorded.
    #[must_use]
    pub fn new_empty() -> Self {
        Self { schema_version: SCHEMA_VERSION, values: BTreeMap::new() }
    }

    /// Creates a feature bag with all canonical v2 MIR/HIR/Q-table features initialized to
    /// `Present(0)` and `sabi-cost` features marked `Missing` until cost evidence is merged.
    #[must_use]
    pub fn new_zeroed_without_cost() -> Self {
        let mut values = BTreeMap::new();
        for spec in CANONICAL_SPECS {
            let initial = if spec.scale == FeatureScale::Cost {
                FeatureValue::Missing
            } else {
                FeatureValue::Present(0)
            };
            values.insert(spec.name.to_owned(), initial);
        }
        Self { schema_version: SCHEMA_VERSION, values }
    }

    /// Builds a [`FeatureBag`] from a flat map of observed counts.
    ///
    /// When `mark_unseen_canonical_missing` is `true`, canonical axes omitted from `counts` are
    /// recorded as [`FeatureValue::Missing`] (ideal for retroactive schema upgrades). Otherwise
    /// omitted non-cost axes default to `Present(0)`.
    #[must_use]
    pub fn from_counts(counts: &BTreeMap<String, u32>, mark_unseen_canonical_missing: bool) -> Self {
        let mut bag = if mark_unseen_canonical_missing {
            Self::new_empty()
        } else {
            Self::new_zeroed_without_cost()
        };
        for (key, &count) in counts {
            bag.values.insert(key.clone(), FeatureValue::Present(count));
        }
        if mark_unseen_canonical_missing {
            for spec in CANONICAL_SPECS {
                bag.values.entry(spec.name.to_owned()).or_insert(FeatureValue::Missing);
            }
        }
        bag
    }

    /// Builds a 4-scale [`FeatureBag`] directly from an [`AttentionFrame`] and optional `sabi-cost`
    /// [`CostEvidence`].
    #[must_use]
    pub fn from_frame_and_cost(
        frame: &AttentionFrame,
        cost_evidence: Option<&CostEvidence>,
        crate_name: &str,
        symbol: &str,
    ) -> Self {
        let mut bag = Self::from_counts(&frame.features, false);
        if let Some(evidence) = cost_evidence {
            bag.merge_cost_evidence(evidence, crate_name, symbol);
        }
        bag
    }

    /// Sets a feature to [`FeatureValue::Present`].
    pub fn set_present(&mut self, name: impl Into<String>, count: u32) {
        self.values.insert(name.into(), FeatureValue::Present(count));
    }

    /// Explicitly marks a feature as [`FeatureValue::Missing`].
    pub fn set_missing(&mut self, name: impl Into<String>) {
        self.values.insert(name.into(), FeatureValue::Missing);
    }

    /// Returns the stored [`FeatureValue`], treating unknown/unrecorded keys as [`FeatureValue::Missing`].
    #[must_use]
    pub fn get(&self, name: &str) -> FeatureValue {
        self.values.get(name).copied().unwrap_or(FeatureValue::Missing)
    }

    /// Returns the observed count or `0` when missing.
    #[must_use]
    pub fn count_or_zero(&self, name: &str) -> u32 {
        self.get(name).count().unwrap_or(0)
    }

    /// Returns the transformed feature magnitude, or `None` if the feature is [`FeatureValue::Missing`].
    #[must_use]
    pub fn effective_value(&self, name: &str) -> Option<f64> {
        self.get(name).count().map(|count| transform_feature_count(name, count))
    }

    /// Iterates over all non-zero present `(name, count)` pairs in deterministic key order.
    pub fn active_present(&self) -> impl Iterator<Item = (&str, u32)> {
        self.values.iter().filter_map(|(key, value)| match *value {
            FeatureValue::Present(count) if count > 0 => Some((key.as_str(), count)),
            _ => None,
        })
    }

    /// Folds a `sabi-cost` [`CostLedgerEntry`] into the 5 first-class `Cost` feature axes.
    pub fn merge_cost_entry(&mut self, entry: &CostLedgerEntry) {
        self.set_present("cost_time_class", asymptotic_class_ordinal(entry.time_class()));
        self.set_present("cost_allocs_class", asymptotic_class_ordinal(entry.allocs_class()));
        let assumes_u32 = u32::try_from(entry.assumes.len()).unwrap_or(u32::MAX);
        self.set_present("cost_assumes_count", assumes_u32);
        self.set_present("cost_proof_closed", u32::from(entry.is_closed_static_proof()));
        self.set_present("cost_unproved", 0);
    }

    /// Looks up `(crate_name, symbol)` in [`CostEvidence`] and populates the `Cost` axes.
    pub fn merge_cost_evidence(&mut self, evidence: &CostEvidence, crate_name: &str, symbol: &str) {
        if let Some(entry) = evidence.lookup_for_crate(crate_name, symbol) {
            self.merge_cost_entry(entry);
        } else if evidence.lookup_unproved_for_crate(crate_name, symbol).is_some() {
            self.set_missing("cost_time_class");
            self.set_missing("cost_allocs_class");
            self.set_missing("cost_assumes_count");
            self.set_present("cost_proof_closed", 0);
            self.set_present("cost_unproved", 1);
        }
    }

    /// Serializes this feature bag to deterministic JSON (`Missing` encodes as `null`).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    /// Appends compact deterministic JSON for this bag into `out`.
    pub fn write_json(&self, out: &mut String) {
        let _ = write!(out, "{{\"schema_version\":{},\"values\":{{", self.schema_version);
        let mut first = true;
        for (key, value) in &self.values {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_string(out, key);
            out.push(':');
            match value {
                FeatureValue::Present(count) => {
                    let _ = write!(out, "{count}");
                }
                FeatureValue::Missing => out.push_str("null"),
            }
        }
        out.push_str("}}");
    }

    /// Parses a [`FeatureBag`] from JSON (accepting both v2 `{schema_version, values}` and legacy flat objects).
    pub fn from_json(input: &str) -> Result<Self, String> {
        let root = parse_json(input)?;
        Self::from_json_value(&root)
    }

    /// Parses a [`FeatureBag`] from an already-parsed [`JsonValue`].
    pub fn from_json_value(root: &JsonValue) -> Result<Self, String> {
        let obj = root
            .as_object()
            .ok_or_else(|| "feature bag must be a JSON object".to_owned())?;
        if let Some(values_val) = obj.get("values") {
            let schema_version = obj
                .get("schema_version")
                .and_then(JsonValue::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(SCHEMA_VERSION);
            let values_obj = values_val
                .as_object()
                .ok_or_else(|| "`values` must be a JSON object".to_owned())?;
            let mut values = BTreeMap::new();
            for (key, raw) in values_obj {
                let parsed = match raw {
                    JsonValue::Null => FeatureValue::Missing,
                    JsonValue::Bool(flag) => FeatureValue::Present(u32::from(*flag)),
                    other => {
                        let count_u64 = other
                            .as_u64()
                            .ok_or_else(|| format!("feature `{key}` must be a non-negative integer or null"))?;
                        let count = u32::try_from(count_u64)
                            .map_err(|_| format!("feature `{key}` exceeds u32 range"))?;
                        FeatureValue::Present(count)
                    }
                };
                values.insert(key.clone(), parsed);
            }
            return Ok(Self { schema_version, values });
        }

        // Legacy v1 flat `{ "feat": count }` object: omitted canonical v2 features are marked Missing.
        let mut counts = BTreeMap::new();
        for (key, raw) in obj {
            let count = match raw {
                JsonValue::Null => continue,
                JsonValue::Bool(flag) => u32::from(*flag),
                other => {
                    let count_u64 = other
                        .as_u64()
                        .ok_or_else(|| format!("feature `{key}` must be a non-negative integer"))?;
                    u32::try_from(count_u64)
                        .map_err(|_| format!("feature `{key}` exceeds u32 range"))?
                }
            };
            counts.insert(key.clone(), count);
        }
        let mut bag = Self::from_counts(&counts, true);
        bag.schema_version = 1;
        Ok(bag)
    }
}
