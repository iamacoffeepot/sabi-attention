//! What checking bodies works out, written for another instance, and read back against what this one works out.
//!
//! Checking a body here is what upstream's analysis does for each body of a crate
//! (`rustc_interface::passes::run_required_analyses`), step for step: its unsafety, its borrows, its transmutes,
//! its calls that unwind across a foreign boundary, its liveness, its MIR with drops elaborated where code is
//! wanted or the body is a constant's, and the layout of a coroutine. What is kept of that are the values the
//! rest of a compilation reads: the body's types, the hidden types its borrow check settled, whether it calls
//! across a foreign boundary that may unwind, what its liveness found, its MIR with drops elaborated, and its
//! promoted constants.
//!
//! [`write`] checks some bodies and writes those values ([`crate::relocate`]), each where a reader can find it
//! without reading the others ([`Places`]), behind what a reader must know before it uses any ([`Root`]).
//! [`compare`] reads what another instance wrote, checks the same bodies itself, and says whether each value read
//! is the value it worked out. Two values are the same when their stable hashes are, which is the compiler's own
//! word for "the same value in another session": a hash over what things are named, never over where an
//! instance holds them. A compilation that is handed what was written answers its own queries from it
//! ([`crate::handed`]).
//!
//! Two orders matter, and both are the order a whole compilation keeps. A constant written among types (a
//! const argument, say) has its type from whoever lowered the path it stands in, so the item that holds it is
//! checked for well-formedness, and that item's body type-checked, before the constant is. And a constant's MIR
//! is taken out of the query that made it the first time the constant is evaluated, which another body's check
//! may do: the MIR written for a body is the MIR as far as this instance has taken it ([`Stage`]).
//!
//! Bodies with errors are not written. An error cannot be written at all (the compiler refuses to encode the
//! proof that one was reported), and what a body with errors means to the rest of a compilation is the error.

use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_data_structures::steal::Steal;
use rustc_hir::ConstContext;
use rustc_hir::def::DefKind;
use rustc_index::IndexVec;
use rustc_middle::mir::{Body, ConstQualifs, ConstValue, CoroutineLayout, Promoted};
use rustc_middle::ty::{self, DefinitionSiteHiddenType, Ty, TyCtxt, TypeVisitableExt, TypeckResults};
use rustc_serialize::{Decodable, Decoder as _, Encodable, Encoder as _};
use rustc_span::Symbol;
use rustc_span::def_id::{DefId, DefPathHash, LocalDefId};
use sabi_contracts::ItemName;

use crate::handed::{self, Derived};
use crate::made::Form;
use crate::relocate::{Encoder, Opened, Relocated};

/// The hidden types a borrow check settled, in the order it settled them.
pub(crate) type HiddenTypes<'tcx> = Vec<(LocalDefId, DefinitionSiteHiddenType<'tcx>)>;

/// What the liveness of a body found: the captures of a closure that are never read.
pub(crate) type Liveness<'tcx> = rustc_middle::queries::check_liveness::ProvidedValue<'tcx>;

/// What checking one body worked out, as this instance holds it.
struct Checked<'tcx> {
    /// The body's types: none for a body whose types are checked with the body around it, as a closure's are.
    types: Option<&'tcx TypeckResults<'tcx>>,
    /// The hidden types the body's borrow check settled: none for a body borrow-checked with the body around it,
    /// and for a constant plain enough to have no MIR.
    hidden_types: Option<HiddenTypes<'tcx>>,
    /// Whether the body calls across a foreign boundary that may unwind, and what its liveness found: none for a
    /// constant plain enough to have no MIR.
    effects: Option<(bool, &'tcx Liveness<'tcx>)>,
    /// The body's MIR with drops elaborated, and its promoted constants: none where the analysis does not ask
    /// for them (no code is wanted and the body is not a constant's).
    mir: Option<(&'tcx Steal<Body<'tcx>>, &'tcx IndexVec<Promoted, Body<'tcx>>)>,
    /// The body's MIR as the rest of a compilation reads it: none where it was not asked for ([`Wanted`]), and
    /// for a body that runs when no code is wanted.
    ready: Option<Ready<'tcx>>,
    /// The body's optimised MIR, where that alone was asked for ([`Wanted::Optimised`]).
    optimised: Option<&'tcx Body<'tcx>>,
}

/// A body's MIR as the rest of a compilation reads it, every form the body has: nothing reads the MIR these were
/// made from once they are.
struct Ready<'tcx> {
    promoted: &'tcx IndexVec<Promoted, Body<'tcx>>,
    /// For evaluation at compile time (`mir_for_ctfe`): of a constant, a static, and a function that may be
    /// called at compile time.
    for_evaluation: Option<&'tcx Body<'tcx>>,
    /// Optimised (`optimized_mir`): of a body that runs.
    optimized: Option<&'tcx Body<'tcx>>,
}

/// The MIR of `body` as the rest of a compilation reads it: none for a body that runs when no code is wanted,
/// whose optimised MIR a compilation makes only where the crate's metadata carries it.
fn ready<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId) -> Option<Ready<'tcx>> {
    let context = tcx.hir_body_const_context(body);
    let runs = matches!(context, None | Some(ConstContext::ConstFn));
    let wants_code = tcx.sess.opts.output_types.should_codegen();
    if runs && !wants_code {
        return None;
    }

    let promoted = tcx.promoted_mir(body);
    let for_evaluation = context.is_some().then(|| tcx.mir_for_ctfe(body));
    let optimized = runs.then(|| tcx.optimized_mir(body));
    Some(Ready { promoted, for_evaluation, optimized })
}

/// How far an instance has taken a body's MIR: which query holds it now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// With drops elaborated (`mir_drops_elaborated_and_const_checked`).
    Elaborated,
    /// Ready for evaluation at compile time (`mir_for_ctfe`): the MIR of a constant or a static that has been
    /// evaluated, which took it from the stage before.
    Evaluated,
}

/// Looks at the MIR of `body` as far as this instance has taken it, given the query result that held it with
/// drops elaborated.
///
/// # Errors
///
/// A body whose MIR was taken for a stage that is not written: a function's, optimised.
fn latest_mir<'tcx, R>(
    tcx: TyCtxt<'tcx>,
    body: LocalDefId,
    elaborated: &Steal<Body<'tcx>>,
    look: impl FnOnce(Stage, &Body<'tcx>) -> R,
) -> Result<R, String> {
    if !elaborated.is_stolen() {
        return Ok(look(Stage::Elaborated, &elaborated.borrow()));
    }
    let context = tcx.hir_body_const_context(body);
    let evaluated = matches!(context, Some(ConstContext::Const { .. } | ConstContext::Static(_)));
    if evaluated {
        return Ok(look(Stage::Evaluated, tcx.mir_for_ctfe(body)));
    }
    Err(format!("the MIR of {} was taken for a later step", tcx.def_path_str(body)))
}

/// How much of a body's check is done and written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wanted {
    /// Everything upstream's analysis does for a body, its MIR with drops elaborated and its promoted constants
    /// among what is written.
    Everything,
    /// What a compilation that goes on takes ([`crate::handed`]): the types, the borrow check, the checks done
    /// with them, and the MIR with drops elaborated, which no other body's MIR goes into. Optimising is left to
    /// the compilation that goes on: optimised MIR has the MIR of what it calls inlined, so a task that made it
    /// would do the work of the bodies its own call, which other tasks do too. Where this instance has optimised
    /// a body already (a coroutine's layout asks for it), the body's MIR is written as the rest of a compilation
    /// reads it.
    WhatARunTakes,
    /// The optimised MIR of each body that runs, for a compilation that goes on after its analysis: nothing is
    /// checked, since the compilation that paused has checked everything.
    Optimised,
}

/// Checks `body` as upstream's analysis checks each body of a crate, as far as `wanted`.
fn check<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId, wanted: Wanted) -> Result<Checked<'tcx>, String> {
    if wanted == Wanted::Optimised {
        let context = tcx.hir_body_const_context(body);
        let runs = matches!(context, None | Some(ConstContext::ConstFn));
        let wants_code = tcx.sess.opts.output_types.should_codegen();
        let optimised = (runs && wants_code).then(|| tcx.optimized_mir(body));
        return Ok(Checked { types: None, hidden_types: None, effects: None, mir: None, ready: None, optimised });
    }

    // A constant among types takes its type from the lowering of the path it stands in, which is done when the
    // item that holds it is checked for well-formedness (a path in the item's signature) or type-checked (a path
    // in its body). A whole compilation has done both for every item before it checks any body.
    if tcx.def_kind(body) == DefKind::AnonConst {
        let holder = tcx.local_def_id_to_hir_id(body).owner.def_id;
        tcx.ensure_ok().check_well_formed(holder);
        if tcx.hir_maybe_body_owned_by(holder).is_some() {
            tcx.ensure_ok().typeck(holder);
        }
    }

    let alone = !tcx.is_typeck_child(body.to_def_id());
    let types = alone.then(|| tcx.typeck(body));
    if alone {
        tcx.ensure_ok().check_unsafety(body);
    }
    if tcx.is_trivial_const(body) {
        return Ok(Checked { types, hidden_types: None, effects: None, mir: None, ready: None, optimised: None });
    }

    let mut hidden_types = None;
    if alone {
        let settled = tcx.mir_borrowck(body);
        let settled = settled.map_err(|_| format!("{} does not pass the borrow check", tcx.def_path_str(body)))?;
        hidden_types = Some(settled.iter().map(|(of, hidden)| (*of, *hidden)).collect());
        tcx.ensure_ok().check_transmutes(body);
        if !tcx.sess.opts.unstable_opts.offload.is_empty() {
            tcx.ensure_ok().check_offloads(body);
        }
    }
    let effects = Some((tcx.has_ffi_unwind_calls(body), tcx.check_liveness(body)));

    let wants_mir = tcx.sess.opts.output_types.should_codegen() || tcx.hir_body_const_context(body).is_some();
    let mir = wants_mir.then(|| (tcx.mir_drops_elaborated_and_const_checked(body), tcx.promoted_mir(body)));
    if wanted == Wanted::WhatARunTakes {
        return Ok(Checked { types, hidden_types, effects, mir, ready: None, optimised: None });
    }

    let is_coroutine = tcx.is_coroutine(body.to_def_id());
    if is_coroutine && !tcx.is_async_drop_in_place_coroutine(body.to_def_id()) {
        let coroutine = tcx.type_of(body).instantiate_identity().skip_norm_wip();
        tcx.ensure_ok().layout_of(ty::TypingEnv::codegen(tcx, body.to_def_id()).as_query_input(coroutine));
    }
    Ok(Checked { types, hidden_types, effects, mir, ready: None, optimised: None })
}

/// Where the values of one body are written: a position for each value there is, so that a reader takes one
/// without reading the others.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Places {
    types: Option<u64>,
    hidden_types: Option<u64>,
    effects: Option<u64>,
    /// The stage the MIR was written at, the MIR, and the promoted constants.
    mir: Option<(Stage, u64, u64)>,
    /// The MIR as the rest of a compilation reads it: the promoted constants, the MIR for evaluation, and the
    /// optimised MIR, each where the body has it.
    ready: Option<(u64, Option<u64>, Option<u64>)>,
    /// What upstream works out from the body's MIR before its drops are elaborated, and reads later ([`Early`]).
    early: Option<u64>,
    /// The optimised MIR alone, as a task of the second wave writes it.
    optimised: Option<u64>,
}

/// What upstream works out from a body's MIR before its drops are elaborated, and reads once that MIR is gone:
/// a compilation handed the later MIR without these would build the earlier MIR again to work them out.
pub(crate) struct Early<'tcx> {
    /// The constant's value, when the constant is plain enough to have one without evaluation
    /// (`trivial_const`).
    pub(crate) trivial: Option<(ConstValue, Ty<'tcx>)>,
    /// What the body's result may hold, as constant checking needs it (`mir_const_qualif`), where the writer
    /// worked it out.
    pub(crate) qualifs: Option<ConstQualifs>,
    /// What a coroutine keeps across its suspension points (`mir_coroutine_witnesses`), where the writer worked
    /// it out.
    pub(crate) witnesses: Option<Option<CoroutineLayout<'tcx>>>,
    /// The functions the body calls, as the inliner's search for cycles reads them (`mir_inliner_callees`),
    /// where the writer worked them out.
    pub(crate) callees: Option<Vec<(DefId, ty::GenericArgsRef<'tcx>)>>,
}

impl Stage {
    fn of_number(number: u8) -> Self {
        match number {
            0 => Self::Elaborated,
            1 => Self::Evaluated,
            number => panic!("MIR written at the stage {number}"),
        }
    }
}

impl Places {
    fn write(self, encoder: &mut Encoder<'_>) {
        let mir = self.mir.map(|(stage, mir, promoted)| (stage as u8, mir, promoted));
        (self.types, self.hidden_types, self.effects, mir, self.ready, self.early, self.optimised).encode(encoder);
    }

    /// The places written at `at`.
    pub(crate) fn read(from: &Relocated<'_, '_>, at: u64) -> Self {
        type Ready = Option<(u64, Option<u64>, Option<u64>)>;
        type Written = (Option<u64>, Option<u64>, Option<u64>, Option<(u8, u64, u64)>, Ready, Option<u64>, Option<u64>);
        let (types, hidden_types, effects, mir, ready, early, optimised) = Written::decode(&mut from.at(at as usize));
        let mir = mir.map(|(stage, mir, promoted)| (Stage::of_number(stage), mir, promoted));
        Self { types, hidden_types, effects, mir, ready, early, optimised }
    }

    /// Whether these are the places of a body's optimised MIR alone.
    pub(crate) fn has_optimised(&self) -> bool {
        self.optimised.is_some()
    }

    /// The body's optimised MIR, as a task of the second wave wrote it.
    pub(crate) fn optimised<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<Body<'tcx>> {
        self.optimised.map(|at| Body::decode(&mut from.at(at as usize)))
    }

    /// What upstream works out from the body's early MIR, when it was written.
    pub(crate) fn early<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<Early<'tcx>> {
        type Written<'tcx> = (
            Option<(ConstValue, Ty<'tcx>)>,
            Option<ConstQualifs>,
            Option<Option<CoroutineLayout<'tcx>>>,
            Option<Vec<(DefId, ty::GenericArgsRef<'tcx>)>>,
        );
        let (trivial, qualifs, witnesses, callees) = Written::decode(&mut from.at(self.early? as usize));
        Some(Early { trivial, qualifs, witnesses, callees })
    }

    /// Whether the body's MIR was written as the rest of a compilation reads it.
    pub(crate) fn has_ready(&self) -> bool {
        self.ready.is_some()
    }

    /// The body's promoted constants, as the rest of a compilation reads them.
    pub(crate) fn ready_promoted<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<IndexVec<Promoted, Body<'tcx>>> {
        self.ready.map(|(at, _, _)| IndexVec::decode(&mut from.at(at as usize)))
    }

    /// The body's MIR for evaluation at compile time.
    pub(crate) fn ready_for_evaluation<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<Body<'tcx>> {
        let (_, at, _) = self.ready?;
        at.map(|at| Body::decode(&mut from.at(at as usize)))
    }

    /// The body's optimised MIR.
    pub(crate) fn ready_optimized<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<Body<'tcx>> {
        let (_, _, at) = self.ready?;
        at.map(|at| Body::decode(&mut from.at(at as usize)))
    }

    /// Whether the body's types were written: it was type-checked alone, and its unsafety checked with it.
    pub(crate) fn has_types(&self) -> bool {
        self.types.is_some()
    }

    /// Whether the body's hidden types were written: it was borrow-checked alone, and its transmutes checked.
    pub(crate) fn has_hidden_types(&self) -> bool {
        self.hidden_types.is_some()
    }

    /// The body's types, when they were written.
    pub(crate) fn types<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<TypeckResults<'tcx>> {
        self.types.map(|at| TypeckResults::decode(&mut from.at(at as usize)))
    }

    /// The hidden types the body's borrow check settled, when it was borrow-checked alone.
    pub(crate) fn hidden_types<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<HiddenTypes<'tcx>> {
        self.hidden_types.map(|at| HiddenTypes::decode(&mut from.at(at as usize)))
    }

    /// Whether the body calls across a foreign boundary that may unwind, and what its liveness found.
    pub(crate) fn effects<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<(bool, Liveness<'tcx>)> {
        self.effects.map(|at| <(bool, Liveness<'tcx>)>::decode(&mut from.at(at as usize)))
    }

    /// The stage the body's MIR was written at, when it was written.
    pub(crate) fn stage(&self) -> Option<Stage> {
        self.mir.map(|(stage, _, _)| stage)
    }

    /// The body's MIR, as far as the writer had taken it.
    pub(crate) fn mir<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<Body<'tcx>> {
        self.mir.map(|(_, at, _)| Body::decode(&mut from.at(at as usize)))
    }

    /// The body's promoted constants.
    pub(crate) fn promoted<'tcx>(&self, from: &Relocated<'_, 'tcx>) -> Option<IndexVec<Promoted, Body<'tcx>>> {
        self.mir.map(|(_, _, at)| IndexVec::decode(&mut from.at(at as usize)))
    }
}

impl<'tcx> Checked<'tcx> {
    /// Writes the values, and then where each is: the position of those [`Places`].
    fn write(
        &self,
        tcx: TyCtxt<'tcx>,
        of: LocalDefId,
        wanted: Wanted,
        encoder: &mut Encoder<'tcx>,
    ) -> Result<u64, String> {
        let mut places = Places {
            types: None,
            hidden_types: None,
            effects: None,
            mir: None,
            ready: None,
            early: None,
            optimised: None,
        };
        if let Some(mir) = self.optimised {
            places.optimised = Some(encoder.position() as u64);
            encoder.writes_mir(of.to_def_id(), Form::Optimized);
            mir.encode(encoder);
        }
        if wanted == Wanted::WhatARunTakes {
            // Each is read where this instance has worked it out, which is from the MIR it has since taken
            // further: asking again for one it has not would ask for that MIR.
            let item = ty::InstanceKind::Item(of.to_def_id());
            let trivial = tcx.trivial_const(of);
            // A constant plain enough to have its value without evaluation still has its MIR as it was built,
            // which is what its qualifs are worked out from.
            let has_qualifs = handed::worked_out(Derived::Qualifs, of) || trivial.is_some();
            let qualifs = has_qualifs.then(|| tcx.mir_const_qualif(of));
            let witnesses = handed::worked_out(Derived::Witnesses, of).then(|| tcx.mir_coroutine_witnesses(of));
            let callees = handed::worked_out(Derived::Callees, of).then(|| tcx.mir_inliner_callees(item).to_vec());
            places.early = Some(encoder.position() as u64);
            (trivial, qualifs, witnesses, callees).encode(encoder);
        }
        if let Some(types) = self.types {
            places.types = Some(encoder.position() as u64);
            types.encode(encoder);
        }
        if let Some(hidden_types) = &self.hidden_types {
            places.hidden_types = Some(encoder.position() as u64);
            hidden_types.encode(encoder);
        }
        if let Some((unwinds, liveness)) = self.effects {
            places.effects = Some(encoder.position() as u64);
            (unwinds, liveness).encode(encoder);
        }
        let context = tcx.hir_body_const_context(of);
        let runs = matches!(context, None | Some(ConstContext::ConstFn));
        let optimized_already = self.mir.is_some_and(|(elaborated, _)| elaborated.is_stolen()) && runs;
        let ready_now = if optimized_already && wanted == Wanted::WhatARunTakes {
            ready(tcx, of)
        } else {
            None
        };
        let written_ready = ready_now.is_some();
        if let Some((elaborated, promoted)) = self.mir
            && !written_ready
        {
            let at = encoder.position() as u64;
            let stage = latest_mir(tcx, of, elaborated, |stage, mir| {
                mir.encode(encoder);
                stage
            })?;
            places.mir = Some((stage, at, encoder.position() as u64));
            encoder.writes_mir(of.to_def_id(), Form::Promoted);
            promoted.encode(encoder);
        }
        if let Some(ready) = self.ready.as_ref().or(ready_now.as_ref()) {
            let promoted = encoder.position() as u64;
            encoder.writes_mir(of.to_def_id(), Form::Promoted);
            ready.promoted.encode(encoder);
            let for_evaluation = ready.for_evaluation.map(|mir| {
                let at = encoder.position() as u64;
                encoder.writes_mir(of.to_def_id(), Form::ForEvaluation);
                mir.encode(encoder);
                at
            });
            let optimized = ready.optimized.map(|mir| {
                let at = encoder.position() as u64;
                encoder.writes_mir(of.to_def_id(), Form::Optimized);
                mir.encode(encoder);
                at
            });
            places.ready = Some((promoted, for_evaluation, optimized));
        }

        let at = encoder.position() as u64;
        places.write(encoder);
        Ok(at)
    }
}

/// What a reader starts from: what it must know before it uses any value, and where each body's values are.
pub(crate) struct Root<'tcx> {
    /// Whether checking the bodies said anything: emitted a diagnostic, or met a lint the source expects. What
    /// was said went to the writer's instance and is lost with it, so a compilation that would have said it too
    /// must check these bodies itself.
    pub(crate) said_something: bool,
    /// Every feature of the language or the library the writer had used by the time it had checked the bodies. A
    /// compilation that takes the values without doing the work has not used them, and would report one as
    /// declared and never used.
    pub(crate) features_used: Vec<Symbol>,
    /// The type of each constant written among types that an item of these bodies holds, by the constant's
    /// name. No query works such a type out: the constant is given it, by side effect, when the path it stands
    /// in is lowered, which for a path in a body is the body's type-check. A compilation that takes a body's
    /// types without checking it gives its constants their types from here.
    pub(crate) constant_types: Vec<(DefPathHash, Ty<'tcx>)>,
    /// Where the [`Places`] of each body are, by the body's name.
    pub(crate) bodies: Vec<(DefPathHash, u64)>,
}

impl<'tcx> Root<'tcx> {
    fn write(&self, encoder: &mut Encoder<'tcx>) {
        encoder.emit_bool(self.said_something);
        self.features_used.encode(encoder);
        self.constant_types.encode(encoder);
        self.bodies.encode(encoder);
    }

    /// The root of what `from` reads.
    pub(crate) fn read(from: &Relocated<'_, 'tcx>) -> Self {
        let mut decoder = from.root();
        let said_something = decoder.read_bool();
        let features_used = Vec::<Symbol>::decode(&mut decoder);
        let constant_types = Vec::<(DefPathHash, Ty<'tcx>)>::decode(&mut decoder);
        let bodies = Vec::<(DefPathHash, u64)>::decode(&mut decoder);
        Self { said_something, features_used, constant_types, bodies }
    }
}

/// The type of each constant written among types that the items of `bodies` hold, as this instance has it once
/// the bodies are checked, in the order of the constants' names. A constant that was given no type (its path did
/// not resolve) has an error for one, and is left out.
fn constant_types<'tcx>(tcx: TyCtxt<'tcx>, bodies: &[LocalDefId]) -> Vec<(DefPathHash, Ty<'tcx>)> {
    let item_of = |body: LocalDefId| tcx.local_def_id_to_hir_id(body).owner.def_id;
    let items: Vec<LocalDefId> = bodies.iter().copied().map(item_of).collect();

    let mut types = Vec::new();
    for constant in tcx.hir_body_owners() {
        let among_types = tcx.def_kind(constant) == DefKind::AnonConst
            && tcx.anon_const_kind(constant) != ty::AnonConstKind::NonTypeSystemInline;
        if !among_types || !items.contains(&item_of(constant)) {
            continue;
        }
        let given = tcx.type_of(constant).skip_binder();
        if !given.references_error() {
            types.push((tcx.def_path_hash(constant.to_def_id()), given));
        }
    }
    types.sort_unstable_by_key(|(name, _)| *name);
    types
}

/// The stable hash of each value checking a body works out: what [`Checked`] holds, by value.
#[derive(Debug, PartialEq, Eq)]
struct Prints {
    types: Option<Fingerprint>,
    hidden_types: Option<Fingerprint>,
    effects: Option<Fingerprint>,
    /// The stage the MIR is at, the MIR, and the promoted constants.
    mir: Option<(Stage, Fingerprint, Fingerprint)>,
}

impl Prints {
    /// Of what this instance worked out.
    fn of<'tcx>(tcx: TyCtxt<'tcx>, body: LocalDefId, checked: &Checked<'tcx>) -> Result<Self, String> {
        let mut mir = None;
        if let Some((elaborated, promoted)) = checked.mir {
            let (stage, latest) = latest_mir(tcx, body, elaborated, |stage, mir| (stage, print(tcx, mir)))?;
            mir = Some((stage, latest, print(tcx, promoted)));
        }
        let types = checked.types.map(|types| print(tcx, types));
        let hidden_types = checked.hidden_types.as_ref().map(|hidden_types| print(tcx, hidden_types));
        let effects = checked.effects.map(|(unwinds, liveness)| print(tcx, &(unwinds, liveness)));
        Ok(Self { types, hidden_types, effects, mir })
    }

    /// Of what another instance wrote at `places`, and the MIR it wrote, kept to say where a difference lies.
    fn read<'tcx>(tcx: TyCtxt<'tcx>, from: &Relocated<'_, 'tcx>, places: Places) -> (Self, Option<Body<'tcx>>) {
        let types = places.types(from).map(|types| print(tcx, &types));
        let hidden_types = places.hidden_types(from).map(|hidden_types| print(tcx, &hidden_types));
        let effects = places.effects(from).map(|(unwinds, liveness)| print(tcx, &(unwinds, &liveness)));
        let written = places.mir(from);
        let latest = written.as_ref().map(|written| print(tcx, written));
        let promoted = places.promoted(from).map(|promoted| print(tcx, &promoted));
        let mir = match (places.stage(), latest, promoted) {
            (Some(stage), Some(latest), Some(promoted)) => Some((stage, latest, promoted)),
            _ => None,
        };
        (Self { types, hidden_types, effects, mir }, written)
    }
}

/// Where two MIR bodies that should be one first differ, as the compiler prints them. An allocation's number is
/// left out: it is the instance's own.
fn first_difference(read: &Body<'_>, own: &Body<'_>) -> String {
    let unnumbered = |line: &str| {
        let unnumbered = |part: &str| part.trim_start_matches(|digit: char| digit.is_ascii_digit()).to_owned();
        line.trim().split("alloc").map(unnumbered).collect::<Vec<String>>().join("alloc")
    };
    let (read, own) = (format!("{read:#?}"), format!("{own:#?}"));
    let lines = read.lines().map(unnumbered).zip(own.lines().map(unnumbered));
    let differing = lines.enumerate().find(|(_, (read, own))| read != own);
    match differing {
        Some((line, (read, own))) => format!("at line {line} of the MIR, read `{read}` and worked out `{own}`"),
        None => "the MIR prints alike".to_owned(),
    }
}

/// The stable hash of `value`.
fn print<T: StableHash>(tcx: TyCtxt<'_>, value: &T) -> Fingerprint {
    tcx.with_stable_hashing_context(|mut context| {
        let mut hasher = StableHasher::new();
        value.stable_hash(&mut context, &mut hasher);
        hasher.finish()
    })
}

/// The body of this crate named `name`.
fn named(tcx: TyCtxt<'_>, name: DefPathHash) -> Result<LocalDefId, String> {
    let item = tcx.def_path_hash_to_def_id(name).and_then(|item| item.as_local());
    let item = item.ok_or_else(|| format!("the crate has no item named {name:?}"))?;
    if tcx.hir_maybe_body_owned_by(item).is_none() {
        return Err(format!("{} has no body", tcx.def_path_str(item)));
    }
    Ok(item)
}

/// Checks each of `bodies`, as far as `wanted`, and writes what that worked out, behind its [`Root`].
/// `said_something` is asked once the bodies are checked: whether this instance has emitted a diagnostic since
/// the caller began to count.
///
/// This is for an instance that does nothing else with its compilation: the lints the source expects that were
/// met before the checks are forgotten, so that the ones the checks meet can be told apart.
///
/// # Errors
///
/// What stops the bodies being written: a name that is no body of this crate, an error in a body, or a report of
/// its own fault that the compiler holds back to its end.
pub(crate) fn write(
    tcx: TyCtxt<'_>,
    bodies: &[ItemName],
    wanted: Wanted,
    said_something: impl FnOnce() -> bool,
) -> Result<Vec<u8>, String> {
    drop(tcx.dcx().steal_fulfilled_expectation_ids());

    let mut checked = Vec::new();
    for body in bodies {
        let name = DefPathHash(Fingerprint::new(body.crate_id, body.path_hash));
        let body = named(tcx, name)?;
        checked.push((name, body, check(tcx, body, wanted)?));
    }
    if tcx.dcx().has_errors().is_some() {
        return Err("the bodies have errors".to_owned());
    }
    // The compiler holds some reports back to its end: a fault of its own, which it reports only when no error
    // was, and a diagnostic kept for a later check to finish. Both would be lost with this instance. The first
    // stops the bodies being written; the second is emitted here, so that it counts as something said.
    if tcx.dcx().has_errors_or_delayed_bugs().is_some() {
        return Err("the compiler holds a report of its own fault".to_owned());
    }
    // Told to skip checks of constants (`-Zunleash-the-miri-inside-of-you`), the compiler keeps which it skipped
    // in its session and warns of them at its end. Those of a task would be lost with its instance too.
    if tcx.sess.opts.unstable_opts.unleash_the_miri_inside_of_you {
        return Err("the compiler says at its end which checks of constants it skipped".to_owned());
    }
    tcx.dcx().emit_stashed_diagnostics();
    let met_an_expected_lint = !tcx.dcx().steal_fulfilled_expectation_ids().is_empty();
    let said_something = said_something() || met_an_expected_lint;

    // Symbols are numbered by the instance, so the features are put in the order of their names.
    let mut features_used: Vec<Symbol> = tcx.query_system.used_features.lock().keys().copied().collect();
    features_used.sort_unstable_by(|first, second| first.as_str().cmp(second.as_str()));

    let checked_bodies: Vec<LocalDefId> = checked.iter().map(|(_, body, _)| *body).collect();
    // A compilation that has passed its analysis has given every constant among types its type.
    let type_checked: &[LocalDefId] = if wanted == Wanted::Optimised {
        &[]
    } else {
        &checked_bodies
    };
    let constant_types = constant_types(tcx, type_checked);

    let mut encoder = Encoder::new(tcx);
    let mut places: Vec<(DefPathHash, u64)> = Vec::new();
    for (name, body, checked) in &checked {
        // A body the second wave has nothing for is not listed: what is listed stands for the body.
        let nothing_optimised = wanted == Wanted::Optimised && checked.optimised.is_none();
        if nothing_optimised {
            continue;
        }
        places.push((*name, checked.write(tcx, *body, wanted, &mut encoder)?));
    }
    let root = encoder.position();
    Root { said_something, features_used, constant_types, bodies: places }.write(&mut encoder);
    Ok(encoder.finish(root))
}

/// Reads what [`write`] wrote in another instance, checks the same bodies here, and compares: how many bodies
/// there were, when every value read is the value this instance worked out. Everything is read before anything
/// is checked here, so what is read cannot lean on what this instance has already worked out.
///
/// # Errors
///
/// The first body whose values differ, what stops this instance checking a body, and a definition or an expansion
/// that what was written names and this instance does not have: one that checking the bodies made.
pub(crate) fn compare(tcx: TyCtxt<'_>, written: &[u8]) -> Result<u64, String> {
    let opened = Opened::open(written.into())?;
    opened
        .names_only_what_is_held_by(tcx)
        .map_err(|unheld| format!("what was written cannot be read here: {unheld}"))?;
    let relocated = opened.read_by(tcx);
    let places = Root::read(&relocated).bodies;

    let mut read = Vec::new();
    for (name, at) in &places {
        let body = named(tcx, *name)?;
        read.push((body, Prints::read(tcx, &relocated, Places::read(&relocated, *at))));
    }

    // Every body is checked before any is looked at, as the writer checked every body before it wrote any: how
    // far a constant's MIR has been taken depends on which bodies have been checked.
    let mut checked = Vec::new();
    for (body, _) in &read {
        checked.push(check(tcx, *body, Wanted::Everything)?);
    }

    for ((body, (read, written)), checked) in read.iter().zip(&checked) {
        let own = Prints::of(tcx, *body, checked)?;
        if *read == own {
            continue;
        }
        let mut whereabouts = String::new();
        if let (Some(written), Some((elaborated, _))) = (written, checked.mir) {
            whereabouts = latest_mir(tcx, *body, elaborated, |_, own| first_difference(written, own))?;
        }
        let body = tcx.def_path_str(*body);
        return Err(format!("{body}: {whereabouts}; read {read:?}, and this instance works out {own:?}"));
    }
    Ok(places.len() as u64)
}
