//! Fixed, inspectable MIR/HIR feature vector schema for attention salience scoring.

use std::collections::BTreeMap;

use crate::error::ScorerError;
use crate::json::{self, JsonNumber, JsonValue};

/// Ordered canonical MIR/HIR feature names recognized by `sabi-scorer`.
pub const CANONICAL_FEATURES: [&str; 27] = [
    "sync_fields",
    "blocking_locks",
    "lock_across_blocking",
    "nested_locks",
    "loop_under_lock",
    "non_trivial_drops_under_lock",
    "disjoint_clusters",
    "leaky_pub_sync",
    "thread_spawns",
    "bespoke_scheduler",
    "fan_in",
    "fan_out",
    "in_cycle",
    "async_sync_bridge",
    "ptr_identity_comparison",
    "panic_under_lock",
    "unbounded_collection",
    "unbounded_io_wait",
    "drop_hazard",
    "ignored_io_result",
    "quadratic_loop_op",
    "unsafe_boundary",
    "mutation_across_await",
    "lock_order_inversion",
    "unbounded_channel",
    "unsynced_disk_mutation",
    "oversized_layout",
];

/// Fixed numeric feature vector extracted from MIR/HIR compiler analysis of a review region.
///
/// The 13 canonical fields cover lock hazards, synchronization topology, concurrency primitives,
/// and dependency-graph centrality. Any additional non-canonical numeric signals (such as
/// `short_in_memory`) loaded from a [`BTreeMap`] or JSON object are preserved in [`Self::extra`]
/// so custom or experimental MIR features participate in scoring and training without data loss.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeatureVector {
    /// Count of synchronization primitive fields (`Mutex`, `RwLock`, `Condvar`, atomics) on the ADT.
    pub sync_fields: u32,
    /// Count of blocking lock acquisitions (`Mutex::lock`, `RwLock::read/write`) in analyzed bodies.
    pub blocking_locks: u32,
    /// Count of lock guards held across blocking I/O, `.await`, channel ops, or external calls.
    pub lock_across_blocking: u32,
    /// Count of nested lock acquisitions where a second lock is taken while another guard is live.
    pub nested_locks: u32,
    /// Count of loops executed while a lock guard remains live.
    pub loop_under_lock: u32,
    /// Count of non-trivial `Drop` executions occurring while a lock guard is held.
    pub non_trivial_drops_under_lock: u32,
    /// Count of disjoint field-access clusters under separate synchronization primitives.
    pub disjoint_clusters: u32,
    /// Count of public fields or APIs exposing raw synchronization primitives across module boundaries.
    pub leaky_pub_sync: u32,
    /// Count of ad-hoc thread or worker-pool spawns associated with this region.
    pub thread_spawns: u32,
    /// Count of hand-rolled scheduler, wait-loop, or custom queue-dispatch patterns.
    pub bespoke_scheduler: u32,
    /// Number of distinct callers or dependents referencing this region.
    pub fan_in: u32,
    /// Number of distinct callees or dependencies invoked by this region.
    pub fan_out: u32,
    /// Indicator (`0` or `1`, or cycle participation count) for membership in a dependency cycle.
    pub in_cycle: u32,
    /// Count of sync/async runtime bridge calls (`block_on`, `block_in_place`).
    pub async_sync_bridge: u32,
    /// Count of raw `ptr::eq` identity checks co-occurring with concurrency primitives or bridges.
    pub ptr_identity_comparison: u32,
    /// Count of explicit panic/unwrap/expect calls while holding a lock guard.
    pub panic_under_lock: u32,
    /// Count of monotonically growing map/set/queue fields with zero eviction or cap.
    pub unbounded_collection: u32,
    /// Count of network/DNS/process waits with no timeout or deadline guard.
    pub unbounded_io_wait: u32,
    /// Count of panic or blocking/lock operations inside `Drop::drop`.
    pub drop_hazard: u32,
    /// Count of silently discarded `Result`s from I/O, durability, or channel sends.
    pub ignored_io_result: u32,
    /// Count of O(N) operations or collection clones inside a MIR CFG loop.
    pub quadratic_loop_op: u32,
    /// Count of `unsafe` escape hatches (raw pointer deref, `transmute`, `unsafe impl Send/Sync`).
    pub unsafe_boundary: u32,
    /// Count of `async fn` bodies mutating `&mut` state both before and after `.await`.
    pub mutation_across_await: u32,
    /// Count of static AB-BA lock-order inversion cycles.
    pub lock_order_inversion: u32,
    /// Count of unbounded channel allocations with no backpressure limit.
    pub unbounded_channel: u32,
    /// Count of disk rename mutations with no `sync_all`/`sync_data` durability barrier.
    pub unsynced_disk_mutation: u32,
    /// Count of oversized enum variant-skew or >=4096-byte async coroutine layouts.
    pub oversized_layout: u32,
    /// Additional numeric MIR/HIR signals outside the canonical 27-feature core.
    pub extra: BTreeMap<String, u32>,
}

impl FeatureVector {
    /// Builds a [`FeatureVector`] from an arbitrary feature count map.
    ///
    /// Canonical keys populate the dedicated struct fields; any other keys are stored in
    /// [`Self::extra`].
    #[must_use]
    pub fn from_map(map: &BTreeMap<String, u32>) -> Self {
        let mut vector = Self::default();
        for (name, &value) in map {
            vector.set(name, value);
        }
        vector
    }

    /// Exports all canonical features and any extra features into a deterministic [`BTreeMap`].
    #[must_use]
    pub fn to_map(&self) -> BTreeMap<String, u32> {
        let mut map = BTreeMap::new();
        for name in CANONICAL_FEATURES {
            map.insert(name.to_owned(), self.get(name));
        }
        for (name, &value) in &self.extra {
            map.insert(name.clone(), value);
        }
        map
    }

    /// Parses a [`FeatureVector`] from a JSON object string.
    ///
    /// Values must be non-negative integers or booleans (`true => 1`, `false => 0`).
    pub fn from_json(input: &str) -> Result<Self, ScorerError> {
        let parsed = json::parse(input)?;
        Self::from_json_value(&parsed)
    }

    /// Parses a [`FeatureVector`] from an already-parsed [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, ScorerError> {
        let object = value.as_object()?;
        let mut vector = Self::default();
        for (name, entry) in object {
            let count = match entry {
                JsonValue::Number(number) => number.as_u32().map_err(|err| {
                    ScorerError::InvalidFeature(format!("feature '{name}' must be a non-negative integer: {err}"))
                })?,
                JsonValue::Bool(flag) => u32::from(*flag),
                other => {
                    return Err(ScorerError::InvalidFeature(format!(
                        "feature '{name}' expected integer or boolean, found {}",
                        other.kind_name()
                    )));
                }
            };
            vector.set(name, count);
        }
        Ok(vector)
    }

    /// Converts this [`FeatureVector`] into a [`JsonValue::Object`].
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        let entries = self
            .to_map()
            .into_iter()
            .map(|(name, value)| (name, JsonValue::Number(JsonNumber::Uint(u64::from(value)))))
            .collect();
        JsonValue::Object(entries)
    }

    /// Serializes this [`FeatureVector`] as deterministic pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, ScorerError> {
        json::to_pretty_string(&self.to_json_value())
    }

    /// Returns the numeric value of a named feature, or `0` if absent.
    #[must_use]
    pub fn get(&self, name: &str) -> u32 {
        match name {
            "sync_fields" => self.sync_fields,
            "blocking_locks" => self.blocking_locks,
            "lock_across_blocking" => self.lock_across_blocking,
            "nested_locks" => self.nested_locks,
            "loop_under_lock" => self.loop_under_lock,
            "non_trivial_drops_under_lock" => self.non_trivial_drops_under_lock,
            "disjoint_clusters" => self.disjoint_clusters,
            "leaky_pub_sync" => self.leaky_pub_sync,
            "thread_spawns" => self.thread_spawns,
            "bespoke_scheduler" => self.bespoke_scheduler,
            "fan_in" => self.fan_in,
            "fan_out" => self.fan_out,
            "in_cycle" => self.in_cycle,
            "async_sync_bridge" => self.async_sync_bridge,
            "ptr_identity_comparison" => self.ptr_identity_comparison,
            "panic_under_lock" => self.panic_under_lock,
            "unbounded_collection" => self.unbounded_collection,
            "unbounded_io_wait" => self.unbounded_io_wait,
            "drop_hazard" => self.drop_hazard,
            "ignored_io_result" => self.ignored_io_result,
            "quadratic_loop_op" => self.quadratic_loop_op,
            "unsafe_boundary" => self.unsafe_boundary,
            "mutation_across_await" => self.mutation_across_await,
            "lock_order_inversion" => self.lock_order_inversion,
            "unbounded_channel" => self.unbounded_channel,
            "unsynced_disk_mutation" => self.unsynced_disk_mutation,
            "oversized_layout" => self.oversized_layout,
            other => self.extra.get(other).copied().unwrap_or(0),
        }
    }

    /// Sets the numeric value of a named feature.
    pub fn set(&mut self, name: &str, value: u32) {
        match name {
            "sync_fields" => self.sync_fields = value,
            "blocking_locks" => self.blocking_locks = value,
            "lock_across_blocking" => self.lock_across_blocking = value,
            "nested_locks" => self.nested_locks = value,
            "loop_under_lock" => self.loop_under_lock = value,
            "non_trivial_drops_under_lock" => self.non_trivial_drops_under_lock = value,
            "disjoint_clusters" => self.disjoint_clusters = value,
            "leaky_pub_sync" => self.leaky_pub_sync = value,
            "thread_spawns" => self.thread_spawns = value,
            "bespoke_scheduler" => self.bespoke_scheduler = value,
            "fan_in" => self.fan_in = value,
            "fan_out" => self.fan_out = value,
            "in_cycle" => self.in_cycle = value,
            "async_sync_bridge" => self.async_sync_bridge = value,
            "ptr_identity_comparison" => self.ptr_identity_comparison = value,
            "panic_under_lock" => self.panic_under_lock = value,
            "unbounded_collection" => self.unbounded_collection = value,
            "unbounded_io_wait" => self.unbounded_io_wait = value,
            "drop_hazard" => self.drop_hazard = value,
            "ignored_io_result" => self.ignored_io_result = value,
            "quadratic_loop_op" => self.quadratic_loop_op = value,
            "unsafe_boundary" => self.unsafe_boundary = value,
            "mutation_across_await" => self.mutation_across_await = value,
            "lock_order_inversion" => self.lock_order_inversion = value,
            "unbounded_channel" => self.unbounded_channel = value,
            "unsynced_disk_mutation" => self.unsynced_disk_mutation = value,
            "oversized_layout" => self.oversized_layout = value,
            other => {
                self.extra.insert(other.to_owned(), value);
            }
        }
    }

    /// Returns all `(name, value)` pairs in deterministic order: canonical features first, then
    /// any extra features in sorted key order.
    #[must_use]
    pub fn entries(&self) -> Vec<(String, u32)> {
        let mut items = Vec::with_capacity(CANONICAL_FEATURES.len() + self.extra.len());
        for name in CANONICAL_FEATURES {
            items.push((name.to_owned(), self.get(name)));
        }
        for (name, &value) in &self.extra {
            items.push((name.clone(), value));
        }
        items
    }
}

/// Returns a concise engineering description of a MIR/HIR feature for explanations and profile diffs.
#[must_use]
pub fn feature_description(name: &str) -> &'static str {
    match name {
        "sync_fields" => "multiple synchronization fields grouped inside one struct",
        "blocking_locks" => "blocking mutex/rwlock acquisitions in analyzed control flow",
        "lock_across_blocking" => "lock guard held across blocking I/O, await, or external calls",
        "nested_locks" => "nested lock acquisition with potential lock-order deadlock risk",
        "loop_under_lock" => "loop executing while a lock guard remains live",
        "non_trivial_drops_under_lock" => "non-trivial Drop glue running while a lock guard is held",
        "disjoint_clusters" => "disjoint state clusters under separate locks (actor-split candidate)",
        "leaky_pub_sync" => "raw synchronization primitive exposed publicly across module boundaries",
        "thread_spawns" => "ad-hoc thread or pool spawning instead of structured concurrency",
        "bespoke_scheduler" => "hand-rolled scheduler, wait loop, or custom work-dispatch pattern",
        "fan_in" => "high caller fan-in amplifying blast radius of shared state",
        "fan_out" => "high callee fan-out increasing lock and coupling surface",
        "in_cycle" => "participation in a cyclic call or dependency graph",
        "async_sync_bridge" => "sync/async runtime bridging (`block_on` / `block_in_place`) with deadlock/panic risk",
        "ptr_identity_comparison" => "raw `ptr::eq` identity check on handles alongside concurrency control",
        "panic_under_lock" => "explicit panic/unwrap inside a lock critical section (poison/unwind leak risk)",
        "unbounded_collection" => "monotonically growing map/set/queue field with zero eviction or capacity check",
        "unbounded_io_wait" => "network, DNS, or process wait without a timeout or deadline guard",
        "drop_hazard" => "panic or blocking/lock call inside `Drop::drop` (abort or deadlock risk)",
        "ignored_io_result" => "silently discarded I/O, durability, or channel-send `Result`",
        "quadratic_loop_op" => "O(N) container operation or collection clone inside a loop",
        "unsafe_boundary" => "`unsafe` raw-pointer, transmute, or `Send`/`Sync` escape hatch",
        "mutation_across_await" => "`&mut` state mutated both before and after `.await` (cancellation-unsafe)",
        "lock_order_inversion" => "static AB-BA lock-order inversion cycle across crate methods (deadlock)",
        "unbounded_channel" => "unbounded channel allocation with no backpressure limit",
        "unsynced_disk_mutation" => "disk rename mutation without a `sync_all`/`sync_data` durability barrier",
        "oversized_layout" => "oversized enum variant skew or >=4096-byte async future layout",
        "short_in_memory" => "short in-memory critical section without blocking or nested locks",
        _ => "custom MIR/HIR signal",
    }
}
