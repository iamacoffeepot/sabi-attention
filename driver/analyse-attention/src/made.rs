//! Where each allocation of memory was made, so that another instance comes by the same one.
//!
//! A compilation tells two allocations apart by more than their bytes. The same bytes are one allocation where
//! two literals spell them, and two where two constants are evaluated to them; and the crate's metadata lists
//! each allocation the MIR it carries refers to, once. So a compilation that takes MIR another instance wrote
//! must end up with the same allocations *shared* in the same places as one that built the MIR itself. Their
//! numbers never matter: only which references are to one allocation.
//!
//! An allocation of memory is one of three things, and each is written as what it is ([`Name`]):
//!
//! - **Shared by content.** A literal's bytes are one allocation wherever they are spelled (upstream's
//!   `allocate_bytes_dedup`). It is written as its content, and a reader asks for the allocation of that content.
//! - **Made by something a compilation can do again** ([`Maker`]): the MIR of a body in one of its forms, which
//!   optimisation gives allocations of its own and which carries those of the MIR inlined into it; a constant
//!   evaluated to memory; a constant of the type system turned into a value. Doing it again, in any instance,
//!   makes the same allocations in the same order, so an allocation is written as what made it and its place
//!   among what that made, and a reader does the same and takes the one at that place. Where the reader was
//!   handed that very MIR, "doing it again" is reading it.
//! - **Neither**, as far as this module can tell. It is written as its content, as upstream's caches write one,
//!   and a reader makes a new allocation of it.
//!
//! What made an allocation is the first thing done that it came out of. Something done inside something else
//! finishes first (a body's MIR is ready before the MIR it is inlined into; a constant is evaluated before the
//! body that uses it), so the first is the one that made it, whatever order an instance does its work in.
//! That is seen by standing in front of upstream's providers for the queries that make allocations
//! ([`note_what_is_made`], through the hook [`crate::handed`] uses): each asks upstream, and notes what came
//! back. Only a task notes: nothing else writes what it worked out.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexSet};
use rustc_index::IndexVec;
use rustc_middle::mir::interpret::{
    AllocId, CTFE_ALLOC_SALT, ConstAllocation, EvalToAllocationRawResult, GlobalAlloc, GlobalId, Scalar,
};
use rustc_middle::mir::visit::Visitor;
use rustc_middle::mir::{Body, Const, ConstOperand, ConstValue, Location, Promoted};
use rustc_middle::ty::{self, TyCtxt, TypeVisitableExt};
use rustc_middle::util::Providers;
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_span::def_id::{DefId, DefPathHash};
use rustc_span::{SpanDecoder, SpanEncoder};

use crate::handed::upstream;
use crate::relocate::{self, Opened};

/// Which MIR of a body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Form {
    /// Its promoted constants (`promoted_mir`).
    Promoted,
    /// For evaluation at compile time (`mir_for_ctfe`).
    ForEvaluation,
    /// Optimised (`optimized_mir`).
    Optimized,
}

impl Form {
    fn of_number(number: u8) -> Self {
        match number {
            0 => Self::Promoted,
            1 => Self::ForEvaluation,
            2 => Self::Optimized,
            number => panic!("a maker of allocations written as {number}"),
        }
    }
}

/// Something a compilation does that makes allocations, named so that any instance compiling the crate can do
/// it too.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Maker {
    /// The MIR of a body, of this crate or another, in one of its forms.
    Mir(DefPathHash, Form),
    /// A constant evaluated to memory (`eval_to_allocation_raw`): the parameter environment and the constant,
    /// written for any instance.
    Evaluation(Rc<[u8]>),
    /// A constant of the type system turned into a value (`valtree_to_const_val`): the constant, likewise.
    Value(Rc<[u8]>),
}

/// What an allocation is written as.
pub(crate) enum Name<'tcx> {
    /// Memory shared by content.
    Shared(ConstAllocation<'tcx>),
    /// Memory that came out of `Maker`, at this place among what it made.
    Made(Maker, usize, ConstAllocation<'tcx>),
    /// Anything else: a function, a static, a vtable, a type's identity (each of which a compilation already
    /// shares by what it is), or memory nothing here saw made.
    AsUpstreamWritesIt,
}

thread_local! {
    /// Whether this instance notes what makes allocations: a task does.
    static NOTING: Cell<bool> = const { Cell::new(false) };
    /// What made each allocation of memory noted so far, and its place among what that made.
    static MADE: RefCell<FxHashMap<AllocId, (Maker, usize)>> = RefCell::default();
    /// The allocations found to be shared by content.
    static SHARED: RefCell<FxHashSet<AllocId>> = RefCell::default();
    /// What each maker a reader has been asked about made in this instance, in order.
    static FOUND: RefCell<FxHashMap<Maker, Rc<[AllocId]>>> = RefCell::default();
}

/// Has this instance note what makes allocations from here on.
pub(crate) fn note_from_here_on() {
    NOTING.with(|noting| noting.set(true));
}

/// Stands in front of upstream's providers for the queries that make allocations and that [`crate::handed`] does
/// not already stand in front of.
pub(crate) fn note_what_is_made(providers: &mut Providers) {
    providers.queries.eval_to_allocation_raw = eval_to_allocation_raw;
    providers.queries.valtree_to_const_val = valtree_to_const_val;
    providers.extern_queries.promoted_mir = promoted_mir_of_another_crate;
    providers.extern_queries.mir_for_ctfe = mir_for_ctfe_of_another_crate;
    providers.extern_queries.optimized_mir = optimized_mir_of_another_crate;
}

fn eval_to_allocation_raw<'tcx>(
    tcx: TyCtxt<'tcx>,
    key: ty::PseudoCanonicalInput<'tcx, GlobalId<'tcx>>,
) -> EvalToAllocationRawResult<'tcx> {
    let evaluated = (upstream().queries.eval_to_allocation_raw)(tcx, key);
    if let Ok(evaluated) = evaluated {
        let after_analysis = matches!(key.typing_env.typing_mode(), ty::TypingMode::PostAnalysis);
        // A key that holds an error cannot be written, and a compilation that holds one takes nothing from tasks.
        let can_be_written = !key.references_error();
        if after_analysis && can_be_written {
            let maker = || {
                Maker::Evaluation(relocate::written_alone(tcx, |encoder| {
                    key.typing_env.param_env.encode(encoder);
                    key.value.encode(encoder);
                }))
            };
            note(tcx, maker, FxIndexSet::from_iter([evaluated.alloc_id]));
        }
    }
    evaluated
}

fn valtree_to_const_val<'tcx>(tcx: TyCtxt<'tcx>, key: ty::Value<'tcx>) -> ConstValue {
    let value = (upstream().queries.valtree_to_const_val)(tcx, key);
    if key.references_error() {
        return value;
    }
    let mut direct = FxIndexSet::default();
    referred_to_by_value(value, &mut direct);
    note(tcx, || Maker::Value(relocate::written_alone(tcx, |encoder| key.encode(encoder))), direct);
    value
}

fn promoted_mir_of_another_crate<'tcx>(tcx: TyCtxt<'tcx>, body: DefId) -> &'tcx IndexVec<Promoted, Body<'tcx>> {
    let promoted = (upstream().extern_queries.promoted_mir)(tcx, body);
    note_promoted(tcx, body, promoted);
    promoted
}

fn mir_for_ctfe_of_another_crate<'tcx>(tcx: TyCtxt<'tcx>, body: DefId) -> &'tcx Body<'tcx> {
    let mir = (upstream().extern_queries.mir_for_ctfe)(tcx, body);
    note_mir(tcx, body, Form::ForEvaluation, mir);
    mir
}

fn optimized_mir_of_another_crate<'tcx>(tcx: TyCtxt<'tcx>, body: DefId) -> &'tcx Body<'tcx> {
    let mir = (upstream().extern_queries.optimized_mir)(tcx, body);
    note_mir(tcx, body, Form::Optimized, mir);
    mir
}

/// Notes the allocations that came out of the MIR of `body` in the form `form`, now that it is made.
pub(crate) fn note_mir<'tcx>(tcx: TyCtxt<'tcx>, body: DefId, form: Form, mir: &Body<'tcx>) {
    note(tcx, || Maker::Mir(tcx.def_path_hash(body), form), referred_to_by(mir));
}

/// Notes the allocations that came out of the promoted constants of `body`, now that they are made.
pub(crate) fn note_promoted<'tcx>(tcx: TyCtxt<'tcx>, body: DefId, promoted: &IndexVec<Promoted, Body<'tcx>>) {
    note(tcx, || Maker::Mir(tcx.def_path_hash(body), Form::Promoted), referred_to_by_promoted(promoted));
}

/// Notes each allocation of memory among `direct` and those within them that nothing was noted to have made
/// before, and that is not shared by content: `maker` made it.
fn note(tcx: TyCtxt<'_>, maker: impl FnOnce() -> Maker, direct: FxIndexSet<AllocId>) {
    let noting = NOTING.with(Cell::get);
    if !noting || direct.is_empty() {
        return;
    }

    let mut new = Vec::new();
    for (place, allocation) in with_those_within(tcx, direct).into_iter().enumerate() {
        let is_memory = matches!(tcx.try_get_global_alloc(allocation), Some(GlobalAlloc::Memory(_)));
        if !is_memory {
            continue;
        }
        let noted = MADE.with(|made| made.borrow().contains_key(&allocation));
        if !noted {
            new.push((allocation, place));
        }
    }
    if new.is_empty() {
        return;
    }
    let maker = maker();
    MADE.with(|made| {
        let mut made = made.borrow_mut();
        for (allocation, place) in new {
            made.insert(allocation, (maker.clone(), place));
        }
    });
}

/// What `allocation` is written as.
pub(crate) fn name_of(tcx: TyCtxt<'_>, allocation: AllocId) -> Name<'_> {
    let Some(GlobalAlloc::Memory(memory)) = tcx.try_get_global_alloc(allocation) else {
        return Name::AsUpstreamWritesIt;
    };
    // Whether it is shared by content is asked first: what is noted as having made an allocation is noted for
    // every allocation that came out of it, the shared ones among them.
    if shared_by_content(tcx, allocation, memory) {
        return Name::Shared(memory);
    }
    let made = MADE.with(|made| made.borrow().get(&allocation).cloned());
    match made {
        Some((maker, place)) => Name::Made(maker, place, memory),
        None => Name::AsUpstreamWritesIt,
    }
}

/// Whether `allocation`, whose memory is `memory`, is the one allocation every literal of that content shares.
/// Asking for the allocation shared by the content answers it: this one, or another. Asking makes the other
/// where there was none, which changes nothing a task writes: an allocation is never written as its number.
/// It is asked only by an instance that writes, a task: a compilation that goes on is left with the allocations
/// a whole one has.
fn shared_by_content<'tcx>(tcx: TyCtxt<'tcx>, allocation: AllocId, memory: ConstAllocation<'tcx>) -> bool {
    let known = SHARED.with(|shared| shared.borrow().contains(&allocation));
    if known {
        return true;
    }
    // Only memory that never changes and points nowhere is shared by content.
    let inner = memory.inner();
    let could_be = inner.mutability.is_not() && inner.provenance().ptrs().is_empty();
    if !could_be {
        return false;
    }
    let shared = tcx.reserve_and_set_memory_dedup(memory, CTFE_ALLOC_SALT) == allocation;
    if shared {
        SHARED.with(|known| known.borrow_mut().insert(allocation));
    }
    shared
}

/// This instance's allocation for the one `maker` made at `place`: the maker's work is done here, or read where
/// it was handed, and the allocation at that place among what came out is the one.
pub(crate) fn made_by(tcx: TyCtxt<'_>, maker: &Maker, place: usize) -> AllocId {
    let found = FOUND.with(|found| found.borrow().get(maker).cloned());
    let found = match found {
        Some(found) => found,
        None => {
            // Nothing is borrowed while the maker's work is done: it may read more that was handed.
            let made: Rc<[AllocId]> = make(tcx, maker).into();
            FOUND.with(|found| found.borrow_mut().insert(maker.clone(), Rc::clone(&made)));
            made
        }
    };
    let Some(allocation) = found.get(place) else {
        panic!("{maker:?} made {} allocations here, and one was written at place {place}", found.len());
    };
    *allocation
}

/// Does what `maker` names, and lists the allocations that come out, in order.
fn make(tcx: TyCtxt<'_>, maker: &Maker) -> Vec<AllocId> {
    let direct = match maker {
        Maker::Mir(name, form) => {
            let Some(body) = tcx.def_path_hash_to_def_id(*name) else {
                panic!("this compilation has no body named {name:?}");
            };
            match form {
                Form::Promoted => referred_to_by_promoted(tcx.promoted_mir(body)),
                Form::ForEvaluation => referred_to_by(tcx.mir_for_ctfe(body)),
                Form::Optimized => referred_to_by(tcx.optimized_mir(body)),
            }
        }
        Maker::Evaluation(key) => {
            let key = read_alone(tcx, key, |decoder| {
                let param_env = ty::ParamEnv::decode(decoder);
                let value = GlobalId::decode(decoder);
                let typing_env = ty::TypingEnv::new(param_env, ty::TypingMode::PostAnalysis);
                ty::PseudoCanonicalInput { typing_env, value }
            });
            let evaluated = tcx.eval_to_allocation_raw(key).ok();
            evaluated.map(|evaluated| evaluated.alloc_id).into_iter().collect()
        }
        Maker::Value(key) => {
            let key = read_alone(tcx, key, |decoder| ty::Value::decode(decoder));
            let mut direct = FxIndexSet::default();
            referred_to_by_value(tcx.valtree_to_const_val(key), &mut direct);
            direct
        }
    };
    with_those_within(tcx, direct)
}

/// Reads one value [`relocate::written_alone`] wrote.
fn read_alone<'tcx, T>(
    tcx: TyCtxt<'tcx>,
    written: &[u8],
    read: impl FnOnce(&mut relocate::Decoder<'_, '_, 'tcx>) -> T,
) -> T {
    let Ok(opened) = Opened::open(written.into()) else {
        panic!("a key written alone does not open");
    };
    read(&mut opened.read_by(tcx).root())
}

/// `direct`, then every allocation the memory of those points to, and so on: each once, in the order met.
fn with_those_within(tcx: TyCtxt<'_>, direct: FxIndexSet<AllocId>) -> Vec<AllocId> {
    let mut all = direct;
    let mut next = 0;
    while next < all.len() {
        if let Some(GlobalAlloc::Memory(memory)) = tcx.try_get_global_alloc(all[next]) {
            for pointer in memory.inner().provenance().ptrs().values() {
                all.insert(pointer.alloc_id());
            }
        }
        next += 1;
    }
    all.into_iter().collect()
}

/// The allocations `mir` refers to itself, each once, in the order a visit of the body meets them.
fn referred_to_by(mir: &Body<'_>) -> FxIndexSet<AllocId> {
    let mut direct = Direct { found: FxIndexSet::default() };
    direct.visit_body(mir);
    direct.found
}

/// The allocations the bodies of `promoted` refer to, in the order of the bodies.
fn referred_to_by_promoted(promoted: &IndexVec<Promoted, Body<'_>>) -> FxIndexSet<AllocId> {
    let mut direct = Direct { found: FxIndexSet::default() };
    for mir in promoted {
        direct.visit_body(mir);
    }
    direct.found
}

/// The allocations `value` refers to, added to `found`.
fn referred_to_by_value(value: ConstValue, found: &mut FxIndexSet<AllocId>) {
    match value {
        ConstValue::Scalar(Scalar::Ptr(pointer, _)) => {
            found.insert(pointer.provenance.alloc_id());
        }
        ConstValue::Slice { alloc_id, .. } | ConstValue::Indirect { alloc_id, .. } => {
            found.insert(alloc_id);
        }
        ConstValue::Scalar(Scalar::Int(_)) | ConstValue::ZeroSized => {}
    }
}

/// Gathers the allocations the constants of a body refer to.
struct Direct {
    found: FxIndexSet<AllocId>,
}

impl<'tcx> Visitor<'tcx> for Direct {
    fn visit_const_operand(&mut self, constant: &ConstOperand<'tcx>, _: Location) {
        if let Const::Val(value, _) = constant.const_ {
            referred_to_by_value(value, &mut self.found);
        }
    }
}

impl Maker {
    /// Writes the maker.
    pub(crate) fn write(&self, encoder: &mut impl SpanEncoder) {
        match self {
            Self::Mir(name, form) => {
                encoder.emit_u8(*form as u8);
                name.encode(encoder);
            }
            Self::Evaluation(key) => {
                encoder.emit_u8(EVALUATION);
                key.to_vec().encode(encoder);
            }
            Self::Value(key) => {
                encoder.emit_u8(VALUE);
                key.to_vec().encode(encoder);
            }
        }
    }

    /// Reads a maker [`Maker::write`] wrote.
    pub(crate) fn read(decoder: &mut impl SpanDecoder) -> Self {
        let kind = decoder.read_u8();
        match kind {
            EVALUATION => Self::Evaluation(Vec::<u8>::decode(decoder).into()),
            VALUE => Self::Value(Vec::<u8>::decode(decoder).into()),
            form => Self::Mir(DefPathHash::decode(decoder), Form::of_number(form)),
        }
    }
}

/// A maker written as a constant evaluated to memory, after the forms of MIR.
const EVALUATION: u8 = 3;

/// A maker written as a constant of the type system turned into a value.
const VALUE: u8 = 4;
