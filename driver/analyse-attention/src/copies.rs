//! Small functions copied into every unit that calls them, calls or not (`analyse.copy_size=<n>`).
//!
//! rustc gives a function that is *cross-crate inlinable* a copy in every codegen unit, and every downstream crate,
//! that uses it (`MonoItem::instantiation_mode`: `LocalCopy`), instead of one instance in one unit that every other
//! unit calls. A copy is a body the emit program's step 3 can take in, where a call into a sibling unit stays a call.
//! rustc's own inference (`rustc_mir_transform/src/cross_crate_inline.rs`) copies only functions with no calls; this
//! rule also copies a function whose optimised MIR has at most `copy_size` statements and terminators when it makes
//! calls, in this crate and, where the MIR is there to copy (generic functions, or ones their own crate marked), in
//! the crates it uses. A size of 0 copies nothing more than rustc does.
//!
//! A second size, `analyse.copy_branching_size`, copies a larger generic function the same way when one of its
//! parameters decides a branch in it: a caller that passes a constant there folds the branch once the body is taken
//! in, which a call into a sibling unit never can. Only a generic function, which every crate that uses it
//! instantiates from its MIR anyway; a plain one copied by this rule cost `emit` far more than it earned. Its
//! default, 0, copies none by this rule.
//!
//! The answer stands in front of upstream's `cross_crate_inlinable` query for this crate's functions and other
//! crates', so everything rustc decides from it agrees: which MIR the crate's metadata holds, which symbols it
//! exports, what the MIR inliner may take in ("not exported" otherwise), and how each instance is placed. A function
//! this crate marks is recorded so in its metadata, and a downstream crate reads the record whatever its own size.

use rustc_hir as hir;
use rustc_hir::attrs::InlineAttr;
use rustc_hir::def::DefKind;
use rustc_index::IndexVec;
use rustc_middle::mir::visit::{PlaceContext, Visitor};
use rustc_middle::mir::{Body, Local, Location, Operand, StatementKind, TerminatorKind};
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_session::config::OptLevel;
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_analyse_lower::program_settings::{self, BackendWords};

use crate::handed::upstream;

/// Stands in front of upstream's `cross_crate_inlinable`, for this crate's functions and other crates'.
pub(crate) fn copy_small(providers: &mut Providers) {
    providers.queries.cross_crate_inlinable = local_inlinable;
    providers.extern_queries.cross_crate_inlinable = other_crate_inlinable;
}

fn local_inlinable(tcx: TyCtxt<'_>, function: LocalDefId) -> bool {
    let inferred = (upstream().queries.cross_crate_inlinable)(tcx, function);
    inferred || copied(tcx, function.to_def_id())
}

fn other_crate_inlinable(tcx: TyCtxt<'_>, function: DefId) -> bool {
    let recorded = (upstream().extern_queries.cross_crate_inlinable)(tcx, function);
    recorded || copied(tcx, function)
}

/// Whether the size rules copy `function`: a plain function or method with MIR to copy, not shared under a
/// symbol of its own, not `#[inline(never)]`, not compile-time only, and within the crate's `copy_size`, or generic
/// and within its `copy_branching_size` with a parameter that decides a branch.
///
/// A build without optimisation copies nothing, as rustc's own inference does not: a copy there only moves a call
/// out of the crate that defines the function, and a program may rely on that call to have the crate's object
/// linked (`tests/ui/attributes/used_with_archive.rs`: the call is what brings in the object whose constructor
/// must run).
fn copied(tcx: TyCtxt<'_>, function: DefId) -> bool {
    let BackendWords { copy_size, copy_branching_size, .. } = settings(tcx);
    let no_size = copy_size.max(copy_branching_size) == 0;
    let unoptimised = matches!(tcx.sess.opts.optimize, OptLevel::No);
    let copies_nothing = no_size || unoptimised;
    if copies_nothing {
        return false;
    }

    let kind = tcx.def_kind(function);
    let a_function = matches!(kind, DefKind::Fn | DefKind::AssocFn);
    if !a_function {
        return false;
    }

    if !tcx.is_mir_available(function) {
        return false;
    }

    let attributes = tcx.codegen_fn_attrs(function);
    let shared = attributes.contains_extern_indicator();
    let kept_apart = matches!(attributes.inline, InlineAttr::Never);
    let comptime = matches!(tcx.constness(function), hir::Constness::Const { always: true });
    let refused = shared || kept_apart || comptime;
    if refused {
        return false;
    }

    let body = tcx.optimized_mir(function);
    let size = size(body);
    let small = size <= copy_size;
    let within_branching = size <= copy_branching_size;
    let branching = within_branching && generic(tcx, function) && a_parameter_decides_a_branch(body);
    small || branching
}

/// Whether `function` has type or const parameters of its own or of its impl, so that every crate using it
/// instantiates it from its MIR anyway.
fn generic(tcx: TyCtxt<'_>, function: DefId) -> bool {
    tcx.generics_of(function).requires_monomorphization(tcx)
}

/// The crate's analyse settings. The backend's `init` has read the same words and refused a malformed one before
/// any query runs, so a refusal here is reported the same way.
fn settings(tcx: TyCtxt<'_>) -> BackendWords {
    match program_settings::read(&tcx.sess.opts.cg.llvm_args) {
        Ok(words) => words,
        Err(refusal) => tcx.dcx().fatal(refusal),
    }
}

/// Whether a `SwitchInt` of `body` switches on a value computed from a parameter: through assignments, and through
/// calls given such a value. Two passes over the blocks see a value assigned in a later block than it is read.
fn a_parameter_decides_a_branch(body: &Body<'_>) -> bool {
    let mut from_parameter = IndexVec::from_elem(false, &body.local_decls);
    for parameter in body.args_iter() {
        from_parameter[parameter] = true;
    }

    for _ in 0..2 {
        for (block, data) in body.basic_blocks.iter_enumerated() {
            for (index, statement) in data.statements.iter().enumerate() {
                let StatementKind::Assign(assignment) = &statement.kind else {
                    continue;
                };
                let (place, value) = &**assignment;
                let location = Location { block, statement_index: index };
                let mut reads = Reads { from_parameter: &from_parameter, found: false };
                reads.visit_rvalue(value, location);
                if reads.found {
                    from_parameter[place.local] = true;
                }
            }
            let TerminatorKind::Call { args, destination, .. } = &data.terminator().kind else {
                continue;
            };
            let given = args.iter().any(|argument| reads_parameter(&from_parameter, &argument.node));
            if given {
                from_parameter[destination.local] = true;
            }
        }
    }

    let mut switches = body.basic_blocks.iter().filter_map(|data| match &data.terminator().kind {
        TerminatorKind::SwitchInt { discr, .. } => Some(discr),
        _ => None,
    });
    switches.any(|discr| reads_parameter(&from_parameter, discr))
}

/// Whether `operand` reads a local computed from a parameter.
fn reads_parameter(from_parameter: &IndexVec<Local, bool>, operand: &Operand<'_>) -> bool {
    let mut reads = Reads { from_parameter, found: false };
    reads.visit_operand(operand, Location::START);
    reads.found
}

/// Finds a read of a local computed from a parameter.
struct Reads<'a> {
    from_parameter: &'a IndexVec<Local, bool>,
    found: bool,
}

impl<'tcx> Visitor<'tcx> for Reads<'_> {
    fn visit_local(&mut self, local: Local, _context: PlaceContext, _location: Location) {
        self.found |= self.from_parameter[local];
    }
}

/// A body's statements and terminators, storage markers included: what the rule's sizes were measured in.
fn size(body: &Body<'_>) -> usize {
    body.basic_blocks.iter().map(|block| block.statements.len() + 1).sum()
}
