//! What tasks worked out about bodies, handed to the compilation that goes on: it answers its own queries from it.
//!
//! A paused compilation can have its bodies checked by tasks, a group of them to a task, each task in an instance
//! of its own ([`crate::checked::write`]). When the compilation goes on it is handed what they wrote ([`hand`]),
//! and the queries a body's check answers are answered here from that, for the bodies it covers: the body's
//! types, its borrow check, its unsafety and transmutes, its calls that unwind across a foreign boundary, its
//! liveness, and its MIR. Every other query, and these for a body nothing was handed for, is upstream's own: the
//! plain compiler is what happens to anything a task did not carry.
//!
//! The MIR comes in two waves. Tasks given the compilation before it has looked at any body write MIR as far as
//! its drops elaborated, which no other body's MIR goes into, and its promoted constants. Tasks given it after
//! its analysis write the optimised MIR, which has the MIR of what a body calls inlined: by then the compilation
//! holds every body's MIR, so such a task builds none a task of the first wave built. With the MIR of the first
//! wave come the four things upstream works out from MIR before its drops are elaborated and reads later
//! ([`crate::checked::Early`]); a compilation handed the later MIR without them would build the earlier again.
//!
//! The queries are replaced through upstream's hook for exactly that (`Config::override_queries`). A whole
//! compilation, which is handed nothing, asks upstream's providers through one look that finds nothing.
//!
//! Four rules keep a compilation that takes these values the same as one that does the work:
//!
//! - **What a task said is lost with its instance**, so what was written by a task that said anything (a
//!   diagnostic, or a lint the source expects) is not used, and the compilation checks those bodies itself.
//! - **A value names definitions and expansions**, and checking a body can make some. What was written is used
//!   only if the compilation has every one it names at the time it first looks.
//! - **Using a feature is remembered by the compiler**, to report the ones declared and never used. The features
//!   a task had used are used here when its values are taken.
//! - **A constant written among types is given its type by the type-check of the body it stands in**, by side
//!   effect and by no query. Those types are written with the bodies, and given here.
//!
//! What is handed is opened the next time a body's query is asked, which in a compilation is after the crate is
//! lowered to HIR: upstream's analysis lowers the crate before it checks anything, and a task lowered it before
//! it wrote. A compilation is given more each time it pauses for tasks, and asks before it is given anything.

use std::cell::RefCell;
use std::mem;
use std::sync::{Mutex, OnceLock};

use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexMap};
use rustc_data_structures::steal::Steal;
use rustc_errors::ErrorGuaranteed;
use rustc_index::IndexVec;
use rustc_middle::mir::{Body, ConstQualifs, ConstValue, CoroutineLayout, Promoted};
use rustc_middle::ty::{self, DefinitionSiteHiddenType, GenericArgsRef, Ty, TyCtxt, TypeckResults};
use rustc_middle::util::Providers;
use rustc_session::Session;
use rustc_span::def_id::{DefId, LocalDefId};

use crate::checked::{Liveness, Places, Root, Stage};
use crate::copies;
use crate::made::{self, Form};
use crate::relocate::{Opened, Relocated};

/// What the runner gave this program for the compilation it goes on with, until the compilation first looks.
static GIVEN: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Upstream's providers, as they were when this module replaced some.
static UPSTREAM: OnceLock<Providers> = OnceLock::new();

thread_local! {
    /// What the compilation on this thread was handed so far, opened. A program compiles one crate, so this is
    /// that compilation's; a process that compiles more than one is handed nothing, and holds nothing here.
    static HANDED: RefCell<Handed> =
        RefCell::new(Handed { written: Vec::new(), bodies: FxHashMap::default(), optimised: FxHashMap::default() });
}

/// Hands the compilation this program goes on with what tasks wrote: each element what one
/// [`crate::checked::write`] returned.
pub(crate) fn hand(written: Vec<Vec<u8>>) {
    if let Ok(mut given) = GIVEN.lock() {
        given.extend(written);
    }
}

/// Upstream's hook to replace query providers: the queries a body's check answers are answered from what was
/// handed, and upstream's providers are kept for everything else.
pub(crate) fn answer_from_what_is_handed(_: &Session, providers: &mut Providers) {
    UPSTREAM.get_or_init(|| *providers);
    made::note_what_is_made(providers);
    copies::copy_small(providers);
    providers.queries.typeck_root = typeck_root;
    providers.queries.check_unsafety = check_unsafety;
    providers.queries.mir_borrowck = mir_borrowck;
    providers.queries.check_transmutes = check_transmutes;
    providers.queries.has_ffi_unwind_calls = has_ffi_unwind_calls;
    providers.queries.check_liveness = check_liveness;
    providers.queries.mir_drops_elaborated_and_const_checked = mir_drops_elaborated_and_const_checked;
    providers.queries.promoted_mir = promoted_mir;
    providers.queries.mir_for_ctfe = mir_for_ctfe;
    providers.queries.optimized_mir = optimized_mir;
    providers.queries.trivial_const = trivial_const;
    providers.queries.mir_const_qualif = mir_const_qualif;
    providers.queries.mir_coroutine_witnesses = mir_coroutine_witnesses;
    providers.queries.mir_inliner_callees = mir_inliner_callees;
}

/// What upstream works out from a body's MIR before its drops are elaborated, and a task writes where it has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Derived {
    /// `mir_const_qualif`.
    Qualifs,
    /// `mir_coroutine_witnesses`.
    Witnesses,
    /// `mir_inliner_callees`, of the body as an item.
    Callees,
}

thread_local! {
    /// What this instance has worked out itself of [`Derived`], and for which bodies.
    static WORKED_OUT: RefCell<FxHashSet<(Derived, LocalDefId)>> = RefCell::default();
}

/// Whether this instance has worked `which` out for `body` itself.
pub(crate) fn worked_out(which: Derived, body: LocalDefId) -> bool {
    WORKED_OUT.with(|worked_out| worked_out.borrow().contains(&(which, body)))
}

/// Notes that this instance works `which` out for `body` itself.
fn works_out(which: Derived, body: LocalDefId) {
    WORKED_OUT.with(|worked_out| worked_out.borrow_mut().insert((which, body)));
}

/// Upstream's providers.
pub(crate) fn upstream() -> &'static Providers {
    let Some(upstream) = UPSTREAM.get() else {
        unreachable!("a provider of this module is asked only once the module has replaced upstream's");
    };
    upstream
}

/// What a compilation was handed and can use: what each task wrote, and where each body's values are.
struct Handed {
    written: Vec<Opened>,
    /// For each body, which element of `written` holds its values, and where.
    bodies: FxHashMap<LocalDefId, (usize, Places)>,
    /// For each body whose optimised MIR was handed alone, after the rest: which element holds it, and where.
    optimised: FxHashMap<LocalDefId, (usize, Places)>,
}

impl Handed {
    /// Opens `given`, and keeps what the compilation of `tcx` can use beside what it holds already.
    fn take_in(&mut self, tcx: TyCtxt<'_>, given: Vec<Vec<u8>>) {
        for written in given {
            let Ok(opened) = Opened::open(written.into_boxed_slice()) else {
                continue;
            };
            let Some(bodies) = usable(tcx, &opened) else {
                continue;
            };
            let element = self.written.len();
            for (body, places) in bodies {
                let into = if places.has_optimised() {
                    &mut self.optimised
                } else {
                    &mut self.bodies
                };
                into.insert(body, (element, places));
            }
            self.written.push(opened);
        }
    }
}

/// The bodies `opened` holds values for, when the compilation of `tcx` can use it: nothing was said when it was
/// written, and the compilation has everything it names. The features its writer used are then used here, and
/// the constants among types that its bodies' items hold are given their types.
fn usable(tcx: TyCtxt<'_>, opened: &Opened) -> Option<Vec<(LocalDefId, Places)>> {
    opened.names_only_what_is_held_by(tcx).ok()?;
    let from = opened.read_by(tcx);
    let root = Root::read(&from);
    if root.said_something {
        return None;
    }

    for feature in root.features_used {
        // Asking is using: this is how the compiler comes to remember a feature as used.
        let _ = tcx.features().enabled(feature);
    }
    for (name, given) in root.constant_types {
        if let Some(constant) = tcx.def_path_hash_to_def_id(name).and_then(|constant| constant.as_local()) {
            tcx.feed_anon_const_type(constant, ty::EarlyBinder::bind(tcx, given));
        }
    }
    let local = |(name, at): &(_, u64)| {
        let body = tcx.def_path_hash_to_def_id(*name)?.as_local()?;
        Some((body, Places::read(&from, *at)))
    };
    Some(root.bodies.iter().filter_map(local).collect())
}

/// What `take` reads of the values handed for `body`: none when nothing was handed for it, or not that value.
fn handed<'tcx, T>(
    tcx: TyCtxt<'tcx>,
    body: LocalDefId,
    take: impl FnOnce(&Places, &Relocated<'_, 'tcx>) -> Option<T>,
) -> Option<T> {
    with_what_is_handed(tcx, |handed| {
        let (element, places) = handed.bodies.get(&body)?;
        take(places, &handed.written[*element].read_by(tcx))
    })
}

/// The optimised MIR handed for `body` alone, by a task of the second wave.
fn handed_optimised<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> Option<Body<'tcx>> {
    with_what_is_handed(tcx, |handed| {
        let (element, places) = handed.optimised.get(&body)?;
        places.optimised(&handed.written[*element].read_by(tcx))
    })
}

/// Looks at what the compilation of `tcx` was handed so far.
fn with_what_is_handed<T>(tcx: TyCtxt<'_>, look: impl FnOnce(&Handed) -> T) -> T {
    HANDED.with(|handed| {
        // What the runner gave since the compilation last looked is opened first: a compilation looks before it
        // is given anything (its items are checked before it pauses), and is given more each time it pauses.
        let given = GIVEN.lock().map(|mut given| mem::take(&mut *given)).unwrap_or_default();
        if !given.is_empty() {
            handed.borrow_mut().take_in(tcx, given);
        }
        // Reading a value can ask for another body's: this is only ever looked at from here on.
        look(&handed.borrow())
    })
}

fn typeck_root<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> &'tcx TypeckResults<'tcx> {
    match handed(tcx, body, |places, from| places.types(from)) {
        Some(types) => tcx.arena.alloc(types),
        None => (upstream().queries.typeck_root)(tcx, body),
    }
}

/// A body whose types were handed was checked alone, and its unsafety with them.
fn check_unsafety(tcx: TyCtxt<'_>, body: LocalDefId) {
    let checked = handed(tcx, body, |places, _| places.has_types().then_some(())).is_some();
    if !checked {
        (upstream().queries.check_unsafety)(tcx, body);
    }
}

fn mir_borrowck<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: LocalDefId,
) -> Result<&'tcx FxIndexMap<LocalDefId, DefinitionSiteHiddenType<'tcx>>, ErrorGuaranteed> {
    match handed(tcx, body, |places, from| places.hidden_types(from)) {
        Some(hidden_types) => Ok(tcx.arena.alloc(hidden_types.into_iter().collect::<FxIndexMap<_, _>>())),
        None => (upstream().queries.mir_borrowck)(tcx, body),
    }
}

/// A body whose borrow check was handed had its transmutes checked after it.
fn check_transmutes(tcx: TyCtxt<'_>, body: LocalDefId) -> Result<(), ErrorGuaranteed> {
    let checked = handed(tcx, body, |places, _| places.has_hidden_types().then_some(())).is_some();
    if checked {
        return Ok(());
    }
    (upstream().queries.check_transmutes)(tcx, body)
}

fn has_ffi_unwind_calls(tcx: TyCtxt<'_>, body: LocalDefId) -> bool {
    match handed(tcx, body, |places, from| places.effects(from)) {
        Some((unwinds, _)) => unwinds,
        None => (upstream().queries.has_ffi_unwind_calls)(tcx, body),
    }
}

fn check_liveness<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> Liveness<'tcx> {
    match handed(tcx, body, |places, from| places.effects(from)) {
        Some((_, liveness)) => liveness,
        None => (upstream().queries.check_liveness)(tcx, body),
    }
}

/// A body whose MIR was handed as the rest of a compilation reads it has every form of it handed, and nothing
/// else reads the MIR those were made from: what stands here for it has been taken, as upstream leaves it once
/// they are made.
fn mir_drops_elaborated_and_const_checked<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> &'tcx Steal<Body<'tcx>> {
    let taken = || {
        let taken = tcx.alloc_steal_mir(Body::new_cfg_only(IndexVec::new()));
        drop(taken.steal());
        taken
    };
    let ready = handed(tcx, body, |places, _| places.has_ready().then_some(())).is_some();
    if ready {
        return taken();
    }
    // MIR written once the body had been evaluated was taken from this query by the evaluation, and is so here.
    match handed(tcx, body, |places, _| places.stage()) {
        Some(Stage::Elaborated) => match handed(tcx, body, |places, from| places.mir(from)) {
            Some(mir) => tcx.alloc_steal_mir(mir),
            None => (upstream().queries.mir_drops_elaborated_and_const_checked)(tcx, body),
        },
        Some(Stage::Evaluated) => taken(),
        None => (upstream().queries.mir_drops_elaborated_and_const_checked)(tcx, body),
    }
}

fn promoted_mir<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> &'tcx IndexVec<Promoted, Body<'tcx>> {
    let read =
        |places: &Places, from: &Relocated<'_, 'tcx>| places.ready_promoted(from).or_else(|| places.promoted(from));
    let promoted = match handed(tcx, body, read) {
        Some(promoted) => tcx.arena.alloc(promoted),
        None => (upstream().queries.promoted_mir)(tcx, body),
    };
    made::note_promoted(tcx, body.to_def_id(), promoted);
    promoted
}

fn mir_for_ctfe<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> &'tcx Body<'tcx> {
    let read = |places: &Places, from: &Relocated<'_, 'tcx>| {
        let evaluated = places.stage() == Some(Stage::Evaluated);
        places.ready_for_evaluation(from).or_else(|| evaluated.then(|| places.mir(from)).flatten())
    };
    let mir = match handed(tcx, body, read) {
        Some(mir) => tcx.arena.alloc(mir),
        None => (upstream().queries.mir_for_ctfe)(tcx, body),
    };
    made::note_mir(tcx, body.to_def_id(), Form::ForEvaluation, mir);
    mir
}

fn optimized_mir<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> &'tcx Body<'tcx> {
    let read = handed_optimised(tcx, body).or_else(|| handed(tcx, body, |places, from| places.ready_optimized(from)));
    let mir = match read {
        Some(mir) => tcx.arena.alloc(mir),
        None => (upstream().queries.optimized_mir)(tcx, body),
    };
    made::note_mir(tcx, body.to_def_id(), Form::Optimized, mir);
    mir
}

fn trivial_const<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> Option<(ConstValue, Ty<'tcx>)> {
    match handed(tcx, body, |places, from| places.early(from)) {
        Some(early) => early.trivial,
        None => (upstream().queries.trivial_const)(tcx, body),
    }
}

fn mir_const_qualif(tcx: TyCtxt<'_>, body: LocalDefId) -> ConstQualifs {
    if let Some(qualifs) = handed(tcx, body, |places, from| places.early(from)?.qualifs) {
        return qualifs;
    }
    works_out(Derived::Qualifs, body);
    (upstream().queries.mir_const_qualif)(tcx, body)
}

fn mir_coroutine_witnesses<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> Option<CoroutineLayout<'tcx>> {
    if let Some(witnesses) = handed(tcx, body, |places, from| places.early(from)?.witnesses) {
        return witnesses;
    }
    works_out(Derived::Witnesses, body);
    (upstream().queries.mir_coroutine_witnesses)(tcx, body)
}

fn mir_inliner_callees<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: ty::InstanceKind<'tcx>,
) -> &'tcx [(DefId, GenericArgsRef<'tcx>)] {
    let ty::InstanceKind::Item(item) = instance else {
        return (upstream().queries.mir_inliner_callees)(tcx, instance);
    };
    let Some(body) = item.as_local() else {
        return (upstream().queries.mir_inliner_callees)(tcx, instance);
    };
    if let Some(callees) = handed(tcx, body, |places, from| places.early(from)?.callees) {
        return tcx.arena.alloc_from_iter(callees);
    }
    works_out(Derived::Callees, body);
    (upstream().queries.mir_inliner_callees)(tcx, instance)
}
