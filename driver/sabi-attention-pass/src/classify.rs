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
    /// Acquires a lock (`Mutex::lock`, `RwLock::read/write`). A `RefCell` borrow is none: it belongs to one thread,
    /// so nothing waits for it.
    LockAcquire,
    /// Explicitly drops or unwraps/derefs a guard (noise inside critical-section call lists).
    GuardInternal,
    /// Blocking OS / I/O / sleep / condvar wait / thread join call.
    BlockingOrIo,
    /// Spawns OS threads or submits to an implicit global pool.
    ThreadOrPoolSpawn,
    /// Call into another crate that is not known to block. It is no finding by itself: `blocking::Blocking` says
    /// whether it reaches a blocking operation.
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

        let mut sync_by_variant: Vec<Vec<SyncFieldInfo>> = Vec::new();
        let mut has_queue_field = false;
        let mut has_map_field = false;
        let mut has_state_field = false;
        let mut has_work_field = false;

        for (variant, field) in
            adt_def.variants().iter().enumerate().flat_map(|(at, held)| held.fields.iter().map(move |field| (at, field)))
        {
            sync_by_variant.resize_with(variant + 1, Vec::new);
            let field_ty = tcx.type_of(field.did).skip_binder();
            let field_name = field.name.as_str().to_owned();
            let field_ty_str = format!("{field_ty}");
            let field_span = span_to_source_span(tcx, tcx.def_span(field.did));

            if contains_type_name(tcx, field_ty, &["VecDeque"]) {
                has_queue_field = true;
            }
            if wakes_or_runs_work(tcx, field_ty, &field_ty_str) {
                has_work_field = true;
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
                sync_by_variant[variant].push(SyncFieldInfo {
                    field_name,
                    field_ty: field_ty_str,
                    primitive,
                    inner_ty: inner.map(|t| format!("{t}")),
                    inner_profile,
                    span: field_span,
                });
            }
        }

        // A value is one variant at a time, so an enum holds as many locks as the variant with the most.
        let sync_fields = sync_by_variant.into_iter().rev().max_by_key(Vec::len).unwrap_or_default();
        // A queue beside a map is how any state machine keeps its work. It is a scheduler once it also runs the work or
        // wakes who waits for it.
        let has_queue_field = has_queue_field && has_work_field;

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

/// Classifies a resolved callee `DefId` into its critical-section behavior category. `receiver` is the type a trait
/// method is called on, where the call names one: writing to a `Vec<u8>` is not I/O.
pub(crate) fn classify_callee<'tcx>(
    tcx: TyCtxt<'tcx>,
    callee_def_id: DefId,
    receiver: Option<Ty<'tcx>>,
) -> CalleeClass {
    let canonical = canonical_def_path(tcx, callee_def_id);
    let display = tcx.def_path_str(callee_def_id);
    let krate = tcx.crate_name(callee_def_id.krate).as_str().to_owned();
    let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());

    if is_lock_acquire_path(&display) {
        return CalleeClass::LockAcquire;
    }

    // A function of this crate is what its own body does, whatever its module is called.
    if callee_def_id.is_local() {
        return CalleeClass::LocalFunction;
    }

    if is_thread_spawn_path(&canonical) || is_thread_spawn_path(&display) {
        return CalleeClass::ThreadOrPoolSpawn;
    }

    if is_guard_internal_path(&canonical, &display, &krate, tail) {
        return CalleeClass::GuardInternal;
    }

    if is_blocking_call(&krate, &display) && !receiver.is_some_and(|ty| is_in_memory_io(tcx, ty)) {
        return CalleeClass::BlockingOrIo;
    }

    if matches!(krate.as_str(), "core" | "alloc" | "std") {
        return CalleeClass::ShortInMemory;
    }

    CalleeClass::ExternalCall
}

/// The type a call's trait method is called on, when the callee is a trait's method.
pub(crate) fn call_receiver<'tcx>(tcx: TyCtxt<'tcx>, callee: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::FnDef(def_id, args) = callee.kind() else {
        return None;
    };
    tcx.trait_of_assoc(*def_id)?;
    args.skip_binder().types().next()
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
}

fn is_thread_spawn_path(path: &str) -> bool {
    (path.contains("thread::") && matches_suffix(path, &["::spawn", "::spawn_scoped"]))
        || path.contains("rayon::")
        || path.contains("ThreadPool")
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

/// Whether a function of another crate blocks the thread it is called on: it waits for the disk, the network, another
/// thread or another process. `display` is its path as rustc prints it (`std::fs::File::open`).
///
/// It names operations and not modules, because most of `std::process`, `std::io` and `std::net` blocks nothing:
/// `Command::arg` fills a struct and `Cursor::new` wraps a value.
fn is_blocking_call(krate: &str, display: &str) -> bool {
    let mut parts = display.rsplit("::");
    let tail = parts.next().unwrap_or(display);
    let owner = parts.find(|part| !part.starts_with('<')).unwrap_or("");

    if krate == "rusqlite" {
        return matches!(tail, "open" | "open_with_flags" | "execute" | "execute_batch" | "execute_named")
            || matches!(tail, "query" | "query_row" | "query_map" | "query_and_then" | "commit" | "pragma_update");
    }
    if !matches!(krate, "std" | "alloc" | "core") {
        // An async runtime's `recv` only makes a future.
        let waits_on_channel = owner == "Receiver" && matches!(tail, "recv" | "recv_timeout" | "recv_deadline");
        let is_async = matches!(krate, "tokio" | "async_channel") || krate.starts_with("futures");
        return display.contains("::blocking::")
            || matches!(tail, "block_on" | "blocking_recv" | "blocking_send" | "blocking_lock" | "blocking_read")
            || (waits_on_channel && !is_async);
    }

    match owner {
        "fs" => !matches!(tail, "options"),
        "File" => !matches!(tail, "options" | "into_std" | "from_std"),
        "OpenOptions" => tail == "open",
        "DirBuilder" => tail == "create",
        "DirEntry" => matches!(tail, "metadata" | "file_type"),
        "Path" => {
            matches!(tail, "exists" | "try_exists" | "is_file" | "is_dir" | "is_symlink" | "canonicalize")
                || matches!(tail, "metadata" | "symlink_metadata" | "read_dir" | "read_link")
        }
        "io" => matches!(tail, "copy" | "read_to_string" | "_print" | "_eprint"),
        "Read" | "BufRead" | "Stdin" => {
            tail.starts_with("read") || matches!(tail, "fill_buf" | "skip_until" | "has_data_left")
        }
        "Write" => display.contains("io::") && (tail.starts_with("write") || tail == "flush"),
        "Seek" => matches!(tail, "seek" | "rewind" | "stream_position" | "stream_len"),
        "TcpStream" | "TcpListener" | "UdpSocket" | "UnixStream" | "UnixListener" | "UnixDatagram" => {
            tail.starts_with("connect")
                || tail.starts_with("recv")
                || tail.starts_with("send")
                || matches!(tail, "accept" | "bind" | "peek" | "peek_from")
        }
        "ToSocketAddrs" => tail == "to_socket_addrs",
        "Command" => matches!(tail, "spawn" | "output" | "status" | "exec"),
        "Child" => matches!(tail, "wait" | "wait_with_output"),
        "thread" => matches!(tail, "sleep" | "sleep_until" | "park" | "park_timeout" | "scope"),
        "JoinHandle" | "ScopedJoinHandle" => tail == "join",
        "Condvar" | "Barrier" => tail.starts_with("wait"),
        "Receiver" => matches!(tail, "recv" | "recv_timeout" | "recv_deadline"),
        "SyncSender" => tail == "send",
        _ => false,
    }
}

/// Whether reading from or writing to `ty` stays in memory.
fn is_in_memory_io<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match ty.peel_refs().kind() {
        ty::Slice(_) | ty::Array(..) => true,
        ty::Adt(adt_def, args) => {
            let path = tcx.def_path_str(adt_def.did());
            let tail = path.rsplit("::").next().unwrap_or(path.as_str());
            match tail {
                "Vec" | "VecDeque" | "String" | "Cursor" | "Sink" | "Empty" | "Repeat" => true,
                // These do what the reader or writer inside them does.
                "BufReader" | "BufWriter" | "LineWriter" | "Take" | "Chain" | "Box" => {
                    args.types().next().is_some_and(|inner| is_in_memory_io(tcx, inner))
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Whether a field runs work or wakes who waits for it: a waker, a condition variable, a thread, or a boxed closure or
/// future.
fn wakes_or_runs_work<'tcx>(tcx: TyCtxt<'tcx>, field_ty: Ty<'tcx>, written: &str) -> bool {
    contains_type_name(tcx, field_ty, &["Condvar", "Waker", "JoinHandle", "Barrier", "Thread", "Notify", "Semaphore"])
        || (written.contains("dyn ") && (written.contains("Fn") || written.contains("Future")))
}

fn matches_suffix(path: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|suffix| path.ends_with(suffix))
}

/// Checks whether dropping a value of type `ty` while holding a lock runs code that someone wrote: a `Drop` of this
/// crate or of a dependency, or whatever a boxed trait object does. Freeing the memory of plain data is no finding.
pub(crate) fn is_non_trivial_drop<'tcx>(tcx: TyCtxt<'tcx>, typing_env: TypingEnv<'tcx>, ty: Ty<'tcx>) -> bool {
    if is_lock_guard_ty(tcx, ty) || is_owned_guard_wrapper_ty(tcx, ty) {
        return false;
    }
    ty.needs_drop(tcx, typing_env) && runs_written_drop(tcx, ty, 0, &mut FxHashSet::default())
}

fn runs_written_drop<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, depth: usize, visited: &mut FxHashSet<Ty<'tcx>>) -> bool {
    if depth > 6 || !visited.insert(ty) {
        return false;
    }
    match ty.kind() {
        ty::Dynamic(..) => true,
        ty::Tuple(elems) => elems.iter().any(|elem| runs_written_drop(tcx, elem, depth + 1, visited)),
        ty::Array(elem, _) | ty::Slice(elem) => runs_written_drop(tcx, *elem, depth + 1, visited),
        ty::Adt(adt_def, _) if adt_def.is_manually_drop() || adt_def.is_phantom_data() => false,
        ty::Adt(adt_def, args) if is_standard_library(tcx, adt_def.did()) => {
            args.types().any(|arg| runs_written_drop(tcx, arg, depth + 1, visited))
        }
        ty::Adt(adt_def, args) => {
            adt_def.has_dtor(tcx)
                || adt_def
                    .all_fields()
                    .any(|field| runs_written_drop(tcx, field.ty(tcx, args).skip_norm_wip(), depth + 1, visited))
        }
        _ => false,
    }
}

fn is_standard_library(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    matches!(tcx.crate_name(def_id.krate).as_str(), "core" | "alloc" | "std")
}

/// Finds the synchronization or interior-mutability primitive a field holds.
///
/// It looks inside the standard library's containers (`Arc<Mutex<T>>`) and through newtypes, which are the lock under
/// another name. It does not look inside any other type: a lock there is that type's own matter, reported on that type
/// when it is this crate's, and no concern of who merely holds a `wgpu::Buffer`.
pub(crate) fn find_sync_primitive<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    depth: usize,
) -> Option<(SyncPrimitive, Option<Ty<'tcx>>)> {
    if depth > 6 {
        return None;
    }
    match ty.kind() {
        ty::Adt(adt_def, _) if adt_def.is_phantom_data() => None,
        ty::Adt(adt_def, args) => {
            let path = tcx.def_path_str(adt_def.did());
            if let Some(primitive) = match_sync_adt_path(&path) {
                return Some((primitive, args.types().next()));
            }
            if is_standard_library(tcx, adt_def.did()) {
                return args.types().find_map(|arg| find_sync_primitive(tcx, arg, depth + 1));
            }
            let held = newtype_field(tcx, ty)?;
            find_sync_primitive(tcx, held, depth + 1).filter(|(primitive, _)| primitive.is_blocking_lock())
        }
        ty::Ref(_, inner, _) | ty::Slice(inner) | ty::Array(inner, _) => find_sync_primitive(tcx, *inner, depth + 1),
        ty::Tuple(elems) => elems.iter().find_map(|elem| find_sync_primitive(tcx, elem, depth + 1)),
        _ => None,
    }
}

/// The type of the one field of a newtype, markers aside.
fn newtype_field<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(adt_def, args) = ty.kind() else {
        return None;
    };
    if !adt_def.is_struct() {
        return None;
    }
    let mut fields = adt_def
        .all_fields()
        .map(|field| field.ty(tcx, args).skip_norm_wip())
        .filter(|held| !held.ty_adt_def().is_some_and(|marker| marker.is_phantom_data()));
    let held = fields.next()?;
    fields.next().is_none().then_some(held)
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
