//! HIR, type, and callee classification helpers for multi-scale attention analysis.

use rustc_data_structures::fx::{FxHashMap, FxHashSet};

use rustc_hir::def::DefKind;
use rustc_middle::ty::{self, Ty, TyCtxt, TypingEnv};
use rustc_span::Span;
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_attention::model::SourceSpan;

/// Sync or interior-mutability primitive kind detected on a struct/enum field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SyncPrimitive {
    Mutex,
    RwLock,
    OnceLock,
    Atomic,
    CondvarOrBarrier,
    RefCellOrCell,
    UnsafeCell,
}

impl SyncPrimitive {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Mutex => "Mutex",
            Self::RwLock => "RwLock",
            Self::OnceLock => "OnceLock/LazyLock",
            Self::Atomic => "Atomic",
            Self::CondvarOrBarrier => "Condvar/Barrier",
            Self::RefCellOrCell => "RefCell/Cell",
            Self::UnsafeCell => "UnsafeCell",
        }
    }

    pub(crate) const fn is_blocking_lock(self) -> bool {
        matches!(self, Self::Mutex | Self::RwLock | Self::CondvarOrBarrier)
    }
}

/// High-level classification of the type wrapped inside a lock or interior-mutability cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InnerProfile {
    /// Wraps a `Vec<T>` or `VecDeque<T>` (often a manual connection/resource pool).
    CollectionPool,
    /// Wraps a `HashMap` or `BTreeMap` (shared lookup table / cache).
    MapOrCache,
    /// Wraps an OS/IO/FFI handle or `!Sync`-looking resource (raw pointer, `File`, external handle).
    ResourceOrNonSync,
    /// Plain in-memory state.
    PlainData,
}

/// One sync/interior-mutability field discovered on a local ADT.
#[derive(Clone, Debug)]
pub(crate) struct SyncFieldInfo {
    pub(crate) field_name: String,
    pub(crate) field_ty: String,
    pub(crate) primitive: SyncPrimitive,
    pub(crate) inner_ty: Option<String>,
    pub(crate) inner_profile: InnerProfile,
    pub(crate) span: SourceSpan,
}

/// Summary of one local struct or enum relevant to the concurrency attention axis.
#[derive(Clone, Debug)]
pub(crate) struct AdtSyncSummary {
    pub(crate) adt_name: String,
    pub(crate) span: SourceSpan,
    pub(crate) sync_fields: Vec<SyncFieldInfo>,
    pub(crate) has_queue_field: bool,
    pub(crate) has_map_field: bool,
    pub(crate) has_state_field: bool,
}

/// Inventory of all local ADTs scanned in the crate.
#[derive(Clone, Debug)]
pub(crate) struct AdtInventory {
    pub(crate) total_adts: u64,
    pub(crate) by_def_id: FxHashMap<LocalDefId, AdtSyncSummary>,
}

/// Classification of a MIR call target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CalleeClass {
    /// Acquires a lock or interior-mutability borrow (`Mutex::lock`, `RwLock::read/write`, `RefCell::borrow`).
    LockAcquire,
    /// Explicitly drops or unwraps/derefs a guard (noise inside critical-section call lists).
    GuardInternal,
    /// Blocking OS / I/O / sleep / condvar wait / thread join call.
    BlockingOrIo,
    /// Spawns OS threads or submits to an implicit global pool.
    ThreadOrPoolSpawn,
    /// Call into an external crate outside standard pure in-memory data structures.
    ExternalCall,
    /// Fast, pure in-memory standard library operation (`HashMap`, `BTreeMap`, `Vec`, atomics, `Option`, etc.).
    ShortInMemory,
    /// Call to a local function in this crate (classified further via interprocedural propagation).
    LocalFunction,
}

/// Scans every local struct and enum in the crate for sync fields and bespoke scheduler shapes.
pub(crate) fn scan_local_adts(tcx: TyCtxt<'_>) -> AdtInventory {
    let mut total_adts = 0u64;
    let mut by_def_id = FxHashMap::default();

    for item_id in tcx.hir_crate_items(()).free_items() {
        let local_def_id = item_id.owner_id.def_id;
        if !matches!(tcx.def_kind(local_def_id), DefKind::Struct | DefKind::Enum) {
            continue;
        }
        total_adts += 1;
        let adt_def = tcx.adt_def(local_def_id.to_def_id());
        let adt_name = tcx.def_path_str(local_def_id.to_def_id());
        let span = span_to_source_span(tcx, tcx.def_span(local_def_id.to_def_id()));

        let mut sync_fields = Vec::new();
        let mut has_queue_field = false;
        let mut has_map_field = false;
        let mut has_state_field = false;

        for field in adt_def.all_fields() {
            let field_ty = tcx.type_of(field.did).skip_binder();
            let field_name = field.name.as_str().to_owned();
            let field_ty_str = format!("{field_ty}");
            let field_span = span_to_source_span(tcx, tcx.def_span(field.did));

            if contains_type_name(tcx, field_ty, &["VecDeque"]) {
                has_queue_field = true;
            }
            if contains_type_name(tcx, field_ty, &["HashMap", "BTreeMap"]) {
                has_map_field = true;
            }
            let lower_name = field_name.to_ascii_lowercase();
            if matches!(
                lower_name.as_str(),
                "state" | "stage" | "running" | "in_flight" | "inflight" | "queue" | "waiting" | "pending"
            ) {
                has_state_field = true;
            }

            if let Some((primitive, inner)) = find_sync_primitive(tcx, field_ty, 0) {
                let inner_profile = inner
                    .map(|inner_ty| classify_inner_type(tcx, inner_ty, 0))
                    .unwrap_or(InnerProfile::PlainData);
                sync_fields.push(SyncFieldInfo {
                    field_name,
                    field_ty: field_ty_str,
                    primitive,
                    inner_ty: inner.map(|t| format!("{t}")),
                    inner_profile,
                    span: field_span,
                });
            }
        }

        if !sync_fields.is_empty() || (has_queue_field && (has_map_field || has_state_field)) {
            by_def_id.insert(
                local_def_id,
                AdtSyncSummary {
                    adt_name,
                    span,
                    sync_fields,
                    has_queue_field,
                    has_map_field,
                    has_state_field,
                },
            );
        }
    }

    AdtInventory { total_adts, by_def_id }
}

/// Converts a rustc `Span` into a normalized 1-based [`SourceSpan`].
pub(crate) fn span_to_source_span(tcx: TyCtxt<'_>, span: Span) -> SourceSpan {
    let source_map = tcx.sess.source_map();
    let effective = span.source_callsite();
    let lo = source_map.lookup_char_pos(effective.lo());
    let hi = source_map.lookup_char_pos(effective.hi());
    let file = lo.file.name.prefer_remapped_unconditionally().to_string();
    SourceSpan {
        file,
        start_line: u32::try_from(lo.line).unwrap_or(1),
        start_column: u32::try_from(lo.col_display + 1).unwrap_or(1),
        end_line: u32::try_from(hi.line).unwrap_or(1),
        end_column: u32::try_from(hi.col_display + 1).unwrap_or(1),
    }
}

/// Returns an untrimmed canonical path (`crate::mod::Item`) unaffected by `trimmed_def_paths`.
pub(crate) fn canonical_def_path(tcx: TyCtxt<'_>, def_id: DefId) -> String {
    let krate = tcx.crate_name(def_id.krate);
    let rel = tcx.def_path(def_id).to_string_no_crate_verbose();
    format!("{krate}{rel}")
}

/// Checks whether a type (after peeling references) is a synchronization or interior-mutability guard.
pub(crate) fn is_lock_guard_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    is_owned_lock_guard_ty(tcx, ty.peel_refs())
}

/// Checks whether `ty` is an owned lock/borrow guard (not a `&Guard` reference).
pub(crate) fn is_owned_lock_guard_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, _) = ty.kind() else {
        return false;
    };
    let path = tcx.def_path_str(adt_def.did());
    matches_guard_path(&path)
}

/// Checks whether `ty` is an owned wrapper around a lock guard (such as `LockResult<Guard>`,
/// `Result<Guard, E>`, `Option<Guard>`, or `ControlFlow<B, Guard>`), excluding `PoisonError`
/// and `TryLockError` error payloads.
pub(crate) fn is_owned_guard_wrapper_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    is_owned_guard_wrapper_ty_inner(tcx, ty, 0)
}

fn is_owned_guard_wrapper_ty_inner<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, depth: usize) -> bool {
    if depth > 2 || is_owned_lock_guard_ty(tcx, ty) {
        return false;
    }
    let ty::Adt(adt_def, args) = ty.kind() else {
        return false;
    };
    let path = tcx.def_path_str(adt_def.did());
    if path.contains("PoisonError") || path.contains("TryLockError") {
        return false;
    }
    for arg_ty in args.types() {
        if is_owned_lock_guard_ty(tcx, arg_ty) || is_owned_guard_wrapper_ty_inner(tcx, arg_ty, depth + 1) {
            return true;
        }
    }
    false
}

fn matches_guard_path(path: &str) -> bool {
    let tail = path.rsplit("::").next().unwrap_or(path);
    matches!(
        tail,
        "MutexGuard"
            | "MappedMutexGuard"
            | "RwLockReadGuard"
            | "RwLockWriteGuard"
            | "MappedRwLockReadGuard"
            | "MappedRwLockWriteGuard"
            | "Ref"
            | "RefMut"
    )
}

/// Classifies a resolved callee `DefId` into its critical-section behavior category.
pub(crate) fn classify_callee(tcx: TyCtxt<'_>, callee_def_id: DefId) -> CalleeClass {
    let canonical = canonical_def_path(tcx, callee_def_id);
    let display = tcx.def_path_str(callee_def_id);
    let krate = tcx.crate_name(callee_def_id.krate).as_str().to_owned();
    let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

    if is_lock_acquire_path(&display) {
        return CalleeClass::LockAcquire;
    }

    if is_thread_spawn_path(&canonical) || is_thread_spawn_path(&display) {
        return CalleeClass::ThreadOrPoolSpawn;
    }

    if is_guard_internal_path(&canonical, &display, &krate, tail) {
        return CalleeClass::GuardInternal;
    }

    if is_non_blocking_sync_or_error_path(&canonical, &display, tail) {
        return CalleeClass::ShortInMemory;
    }

    if is_blocking_or_io_path(&canonical) || is_blocking_or_io_path(&display) {
        return CalleeClass::BlockingOrIo;
    }

    if callee_def_id.is_local() {
        return CalleeClass::LocalFunction;
    }

    if matches!(krate.as_str(), "core" | "alloc") || is_short_in_memory_std_path(&canonical) {
        return CalleeClass::ShortInMemory;
    }

    CalleeClass::ExternalCall
}

/// Checks whether a callee represents an `Iterator` or collection linear/super-linear loop.
pub(crate) fn is_iterator_loop_callee(canonical: &str, display: &str, tail: &str) -> bool {
    if canonical.contains("::iter::") || display.contains("Iterator::") {
        return matches!(
            tail,
            "min_by_key"
                | "max_by_key"
                | "min_by"
                | "max_by"
                | "min"
                | "max"
                | "find"
                | "find_map"
                | "position"
                | "rposition"
                | "any"
                | "all"
                | "fold"
                | "try_fold"
                | "reduce"
                | "for_each"
                | "try_for_each"
                | "collect"
                | "count"
                | "sum"
                | "product"
                | "partition"
                | "last"
                | "nth"
        );
    }

    let is_collection_or_slice = canonical.contains("hash_map")
        || canonical.contains("hash::map")
        || canonical.contains("hash_set")
        || canonical.contains("hash::set")
        || canonical.contains("btree")
        || canonical.contains("::vec::")
        || canonical.contains("vec_deque")
        || canonical.contains("::slice::")
        || display.contains("HashMap")
        || display.contains("BTreeMap")
        || display.contains("HashSet")
        || display.contains("BTreeSet")
        || display.contains("Vec<")
        || display.contains("Vec::")
        || display.contains("VecDeque");

    if is_collection_or_slice {
        return matches!(
            tail,
            "min_by_key"
                | "max_by_key"
                | "find"
                | "iter"
                | "iter_mut"
                | "collect"
                | "sort"
                | "sort_by"
                | "sort_by_key"
                | "sort_unstable"
                | "sort_unstable_by"
                | "sort_unstable_by_key"
                | "retain"
                | "dedup"
                | "dedup_by"
                | "dedup_by_key"
                | "drain"
        );
    }

    false
}

/// Checks whether a callee performs a heap allocation or container growth under a lock.
pub(crate) fn is_alloc_callee(canonical: &str, display: &str, tail: &str) -> bool {
    if (canonical.contains("::vec::") || display.contains("Vec<") || display.contains("Vec::"))
        && matches!(
            tail,
            "push" | "with_capacity" | "reserve" | "reserve_exact" | "resize" | "extend_from_slice" | "from_elem"
        )
    {
        return true;
    }

    if (canonical.contains("vec_deque") || display.contains("VecDeque"))
        && matches!(tail, "push_back" | "push_front" | "with_capacity" | "reserve")
    {
        return true;
    }

    if (canonical.contains("hash_map")
        || canonical.contains("hash::map")
        || canonical.contains("hash_set")
        || canonical.contains("hash::set")
        || canonical.contains("btree")
        || display.contains("HashMap")
        || display.contains("BTreeMap")
        || display.contains("HashSet")
        || display.contains("BTreeSet"))
        && matches!(tail, "insert" | "with_capacity" | "reserve" | "try_insert")
    {
        return true;
    }

    if (canonical.contains("::string::") || display.contains("String"))
        && matches!(tail, "from" | "with_capacity" | "push_str" | "push" | "reserve")
    {
        return true;
    }

    if matches!(tail, "to_string" | "to_owned") || canonical.ends_with("::fmt::format") {
        return true;
    }

    if (canonical.contains("::boxed::")
        || canonical.contains("::sync::arc::")
        || canonical.contains("::rc::")
        || display.contains("Box<")
        || display.contains("Box::")
        || display.contains("Arc<")
        || display.contains("Arc::")
        || display.contains("Rc<")
        || display.contains("Rc::"))
        && tail == "new"
    {
        return true;
    }

    false
}

fn is_lock_acquire_path(path: &str) -> bool {
    (path.contains("Mutex") && matches_suffix(path, &["::lock", "::try_lock"]))
        || (path.contains("RwLock") && matches_suffix(path, &["::read", "::write", "::try_read", "::try_write"]))
        || (path.contains("RefCell")
            && matches_suffix(path, &["::borrow", "::borrow_mut", "::try_borrow", "::try_borrow_mut"]))
}

fn is_thread_spawn_path(path: &str) -> bool {
    (path.contains("thread::") && matches_suffix(path, &["::spawn", "::spawn_scoped"]))
        || path.contains("rayon::")
        || path.contains("ThreadPool")
}

fn is_non_blocking_sync_or_error_path(canonical: &str, display: &str, tail: &str) -> bool {
    if (canonical.contains("condvar") || display.contains("Condvar"))
        && matches!(tail, "notify_one" | "notify_all")
    {
        return true;
    }
    if canonical.contains("::io::error::") {
        return true;
    }
    false
}

fn is_guard_internal_path(path: &str, display: &str, krate: &str, tail: &str) -> bool {
    if path.contains("MutexGuard")
        || display.contains("MutexGuard")
        || display.contains("RwLock")
        || path.contains("RwLockReadGuard")
        || path.contains("RwLockWriteGuard")
        || path.contains("PoisonError")
        || path.contains("TryLockError")
    {
        return true;
    }
    if krate == "core" {
        if path.contains("::ops::deref::")
            || path.contains("::mem::drop")
            || path.contains("::ops::try_trait::")
            || path.contains("::panicking::")
            || path.contains("::hint::")
            || path.contains("::convert::")
        {
            return true;
        }
        if (path.contains("::result::")
            || path.contains("::option::")
            || display.starts_with("Result::")
            || display.starts_with("Option::"))
            && matches!(tail, "unwrap" | "expect" | "ok" | "is_ok" | "is_err" | "is_some" | "is_none")
        {
            return true;
        }
    }
    false
}

fn is_blocking_or_io_path(path: &str) -> bool {
    if path.contains("::io::error::") {
        return false;
    }
    path.contains("::fs::")
        || path.contains("::io::")
        || path.contains("::net::")
        || path.contains("::process::")
        || path.contains("thread::sleep")
        || path.contains("thread::park")
        || (path.contains("JoinHandle") && path.contains("join"))
        || (path.contains("Condvar") && path.contains("wait"))
        || (path.contains("Barrier") && path.contains("wait"))
        || (path.contains("Receiver") && path.contains("recv"))
}

fn is_short_in_memory_std_path(path: &str) -> bool {
    path.starts_with("std::collections::")
        || path.starts_with("std::hash::")
        || path.starts_with("std::sync::atomic::")
        || path.starts_with("std::sync::arc::")
        || path.starts_with("std::mem::")
        || path.starts_with("std::ptr::")
        || path.starts_with("std::cmp::")
        || path.starts_with("std::ops::")
        || path.starts_with("std::option::")
        || path.starts_with("std::result::")
        || path.starts_with("std::vec::")
        || path.starts_with("std::string::")
        || path.starts_with("std::boxed::")
        || path.starts_with("std::slice::")
        || path.starts_with("std::fmt::")
        || path.starts_with("std::time::")
}

fn matches_suffix(path: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|suffix| path.ends_with(suffix))
}

/// Checks whether dropping a value of type `ty` while holding a lock is non-trivial.
pub(crate) fn is_non_trivial_drop<'tcx>(tcx: TyCtxt<'tcx>, typing_env: TypingEnv<'tcx>, ty: Ty<'tcx>) -> bool {
    if is_lock_guard_ty(tcx, ty) || is_owned_guard_wrapper_ty(tcx, ty) {
        return false;
    }
    if !ty.needs_drop(tcx, typing_env) {
        return false;
    }
    let path = match ty.kind() {
        ty::Adt(adt_def, _) => tcx.def_path_str(adt_def.did()),
        _ => return false,
    };
    if path.contains("PoisonError") || path.contains("TryLockError") || path.contains("LockResult") {
        return false;
    }
    true
}

/// Recursively inspects a field type (including nested wrapper structs up to depth 2) to detect
/// any embedded synchronization or interior-mutability primitive.
pub(crate) fn find_sync_primitive<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    depth: usize,
) -> Option<(SyncPrimitive, Option<Ty<'tcx>>)> {
    let mut visited = FxHashSet::default();
    find_sync_primitive_inner(tcx, ty, depth, 0, &mut visited)
}

fn find_sync_primitive_inner<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    depth: usize,
    adt_field_depth: usize,
    visited: &mut FxHashSet<DefId>,
) -> Option<(SyncPrimitive, Option<Ty<'tcx>>)> {
    if depth > 6 {
        return None;
    }
    match ty.kind() {
        ty::Adt(adt_def, args) => {
            let path = tcx.def_path_str(adt_def.did());
            if let Some(prim) = match_sync_adt_path(&path) {
                let inner = args.types().next();
                return Some((prim, inner));
            }
            for arg_ty in args.types() {
                if let Some(found) = find_sync_primitive_inner(tcx, arg_ty, depth + 1, adt_field_depth, visited) {
                    return Some(found);
                }
            }
            // Pierce user/dependency newtype/wrapper structs up to 2 levels deep so cross-crate
            // wrapped locks are still surfaced on the owning struct.
            let krate = tcx.crate_name(adt_def.did().krate);
            let krate_str = krate.as_str();
            if adt_field_depth < 2
                && !matches!(krate_str, "core" | "alloc" | "std")
                && adt_def.is_struct()
                && visited.insert(adt_def.did())
            {
                for field in adt_def.all_fields() {
                    let inner_field_ty = tcx.type_of(field.did).skip_binder();
                    if let Some(found) =
                        find_sync_primitive_inner(tcx, inner_field_ty, depth + 1, adt_field_depth + 1, visited)
                        && found.0.is_blocking_lock()
                    {
                        return Some(found);
                    }
                }
            }
            None
        }
        ty::Ref(_, inner, _) | ty::Slice(inner) | ty::Array(inner, _) => {
            find_sync_primitive_inner(tcx, *inner, depth + 1, adt_field_depth, visited)
        }
        ty::Tuple(elems) => {
            for elem in elems.iter() {
                if let Some(found) = find_sync_primitive_inner(tcx, elem, depth + 1, adt_field_depth, visited) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

fn match_sync_adt_path(path: &str) -> Option<SyncPrimitive> {
    let tail = path.rsplit("::").next().unwrap_or(path);
    match tail {
        "Mutex" | "ReentrantMutex" => Some(SyncPrimitive::Mutex),
        "RwLock" => Some(SyncPrimitive::RwLock),
        "OnceLock" | "OnceCell" | "LazyLock" | "LazyCell" => Some(SyncPrimitive::OnceLock),
        "Condvar" | "Barrier" => Some(SyncPrimitive::CondvarOrBarrier),
        "RefCell" | "Cell" => Some(SyncPrimitive::RefCellOrCell),
        "UnsafeCell" => Some(SyncPrimitive::UnsafeCell),
        other if other.starts_with("Atomic") => Some(SyncPrimitive::Atomic),
        _ => None,
    }
}

fn classify_inner_type<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, depth: usize) -> InnerProfile {
    if depth > 4 {
        return InnerProfile::PlainData;
    }
    match ty.kind() {
        ty::RawPtr(_, _) => InnerProfile::ResourceOrNonSync,
        ty::Adt(adt_def, args) => {
            let path = tcx.def_path_str(adt_def.did());
            let tail = path.rsplit("::").next().unwrap_or(path.as_str());
            if matches!(tail, "Vec" | "VecDeque") {
                return InnerProfile::CollectionPool;
            }
            if matches!(tail, "HashMap" | "BTreeMap" | "HashSet" | "BTreeSet") {
                return InnerProfile::MapOrCache;
            }
            if matches!(tail, "Option" | "Box" | "Arc" | "Rc") {
                if let Some(inner) = args.types().next() {
                    return classify_inner_type(tcx, inner, depth + 1);
                }
            }
            if is_resource_like_path(&path) || adt_looks_non_sync_or_resource(tcx, adt_def.did(), depth) {
                return InnerProfile::ResourceOrNonSync;
            }
            InnerProfile::PlainData
        }
        _ => InnerProfile::PlainData,
    }
}

fn is_resource_like_path(path: &str) -> bool {
    path.starts_with("std::fs::")
        || path.starts_with("std::net::")
        || path.starts_with("std::io::")
        || path.starts_with("std::process::")
        || path.contains("Connection")
        || path.contains("Socket")
        || path.contains("Stream")
        || path.contains("File")
        || path.contains("Client")
        || path.contains("Handle")
}

fn adt_looks_non_sync_or_resource(tcx: TyCtxt<'_>, def_id: DefId, depth: usize) -> bool {
    if depth > 2 {
        return false;
    }
    let adt_def = tcx.adt_def(def_id);
    if adt_def.has_dtor(tcx) {
        let path = tcx.def_path_str(def_id);
        if !path.starts_with("core::") && !path.starts_with("alloc::") && !path.starts_with("std::collections::") {
            return true;
        }
    }
    for field in adt_def.all_fields() {
        let field_ty = tcx.type_of(field.did).skip_binder();
        if matches!(field_ty.kind(), ty::RawPtr(_, _)) {
            return true;
        }
        if let ty::Adt(inner_adt, _) = field_ty.kind() {
            let inner_path = tcx.def_path_str(inner_adt.did());
            if inner_path.contains("UnsafeCell")
                || inner_path.contains("Cell")
                || inner_path.contains("NonNull")
                || is_resource_like_path(&inner_path)
            {
                return true;
            }
        }
    }
    false
}

fn contains_type_name<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, needles: &[&str]) -> bool {
    let mut visited = FxHashSet::default();
    contains_type_name_inner(tcx, ty, needles, 0, &mut visited)
}

fn contains_type_name_inner<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    needles: &[&str],
    depth: usize,
    visited: &mut FxHashSet<DefId>,
) -> bool {
    if depth > 4 {
        return false;
    }
    if let ty::Adt(adt_def, args) = ty.kind() {
        if !visited.insert(adt_def.did()) {
            return false;
        }
        let path = tcx.def_path_str(adt_def.did());
        let tail = path.rsplit("::").next().unwrap_or(path.as_str());
        if needles.contains(&tail) {
            return true;
        }
        for arg in args.types() {
            if contains_type_name_inner(tcx, arg, needles, depth + 1, visited) {
                return true;
            }
        }
    }
    false
}


/// Detects calls bridging sync and async runtimes (`block_on`, `block_in_place`), which carry
/// deadlock and current-thread panic hazards when invoked from inside an async worker thread.
pub(crate) fn is_async_sync_bridge_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    let is_runtime_crate = canonical.starts_with("tokio::")
        || canonical.starts_with("futures_executor::")
        || canonical.starts_with("futures::")
        || canonical.starts_with("async_std::")
        || canonical.starts_with("smol::")
        || canonical.starts_with("pollster::")
        || display.starts_with("tokio::")
        || display.starts_with("futures_executor::")
        || display.starts_with("futures::")
        || display.starts_with("async_std::")
        || display.starts_with("smol::")
        || display.starts_with("pollster::");
    is_runtime_crate && matches!(tail, "block_on" | "block_in_place")
}

/// Detects raw pointer identity comparison (`core::ptr::eq` / `std::ptr::eq`), which is error-prone
/// when applied to temporary or by-value handle structs.
pub(crate) fn is_ptr_eq_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    tail == "eq" && (canonical.contains("::ptr::") || display.contains("ptr::eq"))
}


/// Detects explicit panic / unwrap / expect calls that can unwind while holding a lock guard,
/// risking mutex poisoning or leaked permits/invariants.
pub(crate) fn is_explicit_panic_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    if canonical.contains("::panicking::")
        || canonical.contains("::rt::begin_panic")
        || display.contains("panicking::panic")
        || display.contains("begin_panic")
        || matches!(tail, "expect_failed" | "unwrap_failed" | "panic_fmt" | "panic")
    {
        return true;
    }
    matches!(tail, "unwrap" | "expect")
        && (display.contains("Option::")
            || display.contains("Result::")
            || canonical.contains("::option::")
            || canonical.contains("::result::"))
}

/// Detects blocking network, DNS, or child-process waits that can hang indefinitely when not
/// bounded by a timeout or deadline.
pub(crate) fn is_unbounded_io_wait_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    let is_net_or_proc = canonical.starts_with("std::net::")
        || canonical.starts_with("tokio::net::")
        || canonical.starts_with("std::process::")
        || canonical.starts_with("tokio::process::")
        || display.contains("TcpStream::connect")
        || display.contains("TcpListener::accept")
        || display.contains("ToSocketAddrs::to_socket_addrs")
        || display.contains("lookup_host")
        || display.contains("Child::wait");
    is_net_or_proc
        && matches!(
            tail,
            "connect" | "accept" | "to_socket_addrs" | "lookup_host" | "recv" | "recv_from" | "wait" | "wait_with_output"
        )
}

/// Detects timeout or deadline guards inside a body that bound an otherwise unbounded wait.
pub(crate) fn is_timeout_or_deadline_callee(canonical: &str, display: &str) -> bool {
    let tail = canonical.rsplit("::").next().unwrap_or(canonical);
    matches!(
        tail,
        "timeout"
            | "timeout_at"
            | "connect_timeout"
            | "set_read_timeout"
            | "set_write_timeout"
            | "sleep"
            | "sleep_until"
            | "deadline"
    ) || display.contains("timeout")
        || display.contains("deadline")
}
