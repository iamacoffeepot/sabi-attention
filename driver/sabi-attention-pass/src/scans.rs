//! Linear scans repeated by a loop: an O(N) operation on a collection that stays the same while the loop turns.
//!
//! `seen.contains(x)` inside `for x in items` costs `items` times `seen`. `row.contains(x)` inside `for row in rows` does
//! not: each row is looked through once, so the whole is as long as the data. The two differ in where the collection
//! comes from, so each operation is followed back to the local that holds its collection, and counts only when that
//! local is not set again inside the loop.

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_middle::mir::{
    BasicBlock, Body, CastKind, Local, Operand, Place, ProjectionElem, Rvalue, START_BLOCK, StatementKind,
    TerminatorKind,
};
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{self, TyCtxt};
use rustc_span::def_id::{DefId, LocalDefId};

use super::classify::{canonical_def_path, span_to_source_span};
use super::hazards::QuadraticLoopSite;

/// A linear operation a function does on what one of its arguments holds.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ArgumentScan {
    /// The argument's place among the function's arguments, from 0.
    argument: usize,
    /// Whether the collection is a field of the argument, and not the argument itself.
    in_field: bool,
    operation: String,
}

/// Where the collection an operation works on comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Origin {
    /// An argument of the function, or a field of one.
    Argument { argument: usize, in_field: bool },
    /// A local set in these blocks.
    Made(Vec<BasicBlock>),
    /// An element of another collection.
    Element,
    /// A constant or an array, whose length does not grow with the data.
    Fixed,
}

/// Finds every linear scan a loop repeats, in each of `body_owners`.
pub(crate) fn repeated_scans<'tcx>(tcx: TyCtxt<'tcx>, body_owners: &[LocalDefId]) -> Vec<QuadraticLoopSite> {
    let scans = argument_scans(tcx, body_owners);
    let mut found = Vec::new();
    for &function in body_owners {
        let body = tcx.optimized_mir(function.to_def_id());
        let loops: Vec<FxHashSet<BasicBlock>> =
            natural_loops(body).into_iter().filter(|blocks| !is_over_array(tcx, body, blocks)).collect();
        if loops.is_empty() {
            continue;
        }

        let sources = Sources::of(tcx, body);
        let repeats = |block: BasicBlock, collection: &Operand<'tcx>| {
            let origin = sources.origin(body, collection);
            loops.iter().filter(|blocks| blocks.contains(&block)).any(|blocks| origin.outlives_turn_of(blocks))
        };

        let mut seen = FxHashSet::default();
        for (block, data) in body.basic_blocks.iter_enumerated() {
            let Some((callee, args, span)) = call_in(tcx, body, data) else {
                continue;
            };
            let called = if let Some(operation) = linear_operation(tcx, callee) {
                args.first().filter(|collection| repeats(block, collection)).map(|_| operation)
            } else {
                callee
                    .as_local()
                    .and_then(|local| scans.get(&local))
                    .into_iter()
                    .flatten()
                    .find(|scan| args.get(scan.argument).is_some_and(|argument| repeats(block, argument)))
                    .map(|scan| format!("{} -> {}", tcx.def_path_str(callee), scan.operation))
            };
            let Some(callee_name) = called else {
                continue;
            };

            let span = span_to_source_span(tcx, span);
            if seen.insert((callee_name.clone(), span.start_line)) {
                let caller_name = tcx.def_path_str(function.to_def_id());
                found.push(QuadraticLoopSite { caller_def_id: function, caller_name, callee_name, span });
            }
        }
    }
    found
}

impl Origin {
    /// Whether the collection is the same one in the next turn of the loop made of `blocks`.
    fn outlives_turn_of(&self, blocks: &FxHashSet<BasicBlock>) -> bool {
        match self {
            Self::Argument { .. } => true,
            Self::Made(set_in) => !set_in.iter().any(|block| blocks.contains(block)),
            Self::Element | Self::Fixed => false,
        }
    }
}

/// The linear scans each function does on its arguments.
///
/// A scan of an argument that is itself the collection is followed through any number of helpers that hand it on. One of
/// a field is taken from the function that does it alone, and only where every call that does its work reaches it:
/// nearly every method of a large type scans something on some path, which says nothing about a loop that calls it.
fn argument_scans(tcx: TyCtxt<'_>, body_owners: &[LocalDefId]) -> FxHashMap<LocalDefId, Vec<ArgumentScan>> {
    let mut scans: FxHashMap<LocalDefId, Vec<ArgumentScan>> = FxHashMap::default();
    // For each function, who hands it an argument on: the caller, which argument there, and which one here.
    let mut handed: FxHashMap<LocalDefId, Vec<(LocalDefId, usize, usize)>> = FxHashMap::default();

    for &function in body_owners {
        let body = tcx.optimized_mir(function.to_def_id());
        let sources = Sources::of(tcx, body);
        for (block, data) in body.basic_blocks.iter_enumerated() {
            let Some((callee, args, _)) = call_in(tcx, body, data) else {
                continue;
            };
            if let Some(operation) = linear_operation(tcx, callee) {
                let Some(collection) = args.first() else { continue };
                let Origin::Argument { argument, in_field } = sources.origin(body, collection) else { continue };
                if !in_field || is_always_reached(body, block) {
                    scans.entry(function).or_default().push(ArgumentScan { argument, in_field, operation });
                }
            } else if let Some(local) = callee.as_local() {
                for (there, operand) in args.iter().enumerate() {
                    if let Origin::Argument { argument, in_field: false } = sources.origin(body, operand) {
                        handed.entry(local).or_default().push((function, argument, there));
                    }
                }
            }
        }
    }

    let mut waiting: Vec<(LocalDefId, ArgumentScan)> = scans
        .iter()
        .flat_map(|(&function, found)| found.iter().map(move |scan| (function, scan.clone())))
        .filter(|(_, scan)| !scan.in_field)
        .collect();
    while let Some((function, scan)) = waiting.pop() {
        for &(caller, argument, there) in handed.get(&function).into_iter().flatten() {
            if there != scan.argument {
                continue;
            }
            let of_caller = ArgumentScan { argument, in_field: false, operation: scan.operation.clone() };
            let known = scans.entry(caller).or_default();
            if !known.iter().any(|other| !other.in_field && other.argument == argument) {
                known.push(of_caller.clone());
                waiting.push((caller, of_caller));
            }
        }
    }
    for found in scans.values_mut() {
        found.sort_by(|left, right| (left.argument, &left.operation).cmp(&(right.argument, &right.operation)));
    }
    scans
}

/// How each local of a body is set.
struct Sources<'tcx> {
    set: FxHashMap<Local, Vec<(BasicBlock, Source<'tcx>)>>,
}

#[derive(Clone, Copy)]
enum Source<'tcx> {
    /// It is, borrows or views what this place holds.
    Of(Place<'tcx>),
    /// A constant, or a slice of an array.
    Fixed,
    /// An element of what this place holds.
    ElementOf,
    Other,
}

impl<'tcx> Sources<'tcx> {
    fn of(tcx: TyCtxt<'tcx>, body: &Body<'tcx>) -> Self {
        let mut set: FxHashMap<Local, Vec<(BasicBlock, Source<'tcx>)>> = FxHashMap::default();
        for (block, data) in body.basic_blocks.iter_enumerated() {
            if data.is_cleanup {
                continue;
            }
            for statement in &data.statements {
                let StatementKind::Assign(assign) = &statement.kind else {
                    continue;
                };
                let (target, value) = assign.as_ref();
                if target.projection.is_empty() {
                    set.entry(target.local).or_default().push((block, Source::of_value(tcx, body, value)));
                }
            }
            let Some(terminator) = &data.terminator else { continue };
            let TerminatorKind::Call { func, args, destination, .. } = &terminator.kind else { continue };
            if destination.projection.is_empty() {
                let source = Source::of_call(tcx, func.ty(body, tcx), args.first().map(|arg| &arg.node));
                set.entry(destination.local).or_default().push((block, source));
            }
        }
        Self { set }
    }

    fn origin(&self, body: &Body<'tcx>, collection: &Operand<'tcx>) -> Origin {
        let Some(mut place) = place_of(collection) else {
            return Origin::Fixed;
        };
        let mut in_field = false;
        // A chain of borrows is as long as the expression that makes it; a cycle of moves would never end.
        for _ in 0..32 {
            for element in place.projection {
                match element {
                    ProjectionElem::Index(_) | ProjectionElem::ConstantIndex { .. } | ProjectionElem::Subslice { .. } => {
                        return Origin::Element;
                    }
                    ProjectionElem::Field(..) => in_field = true,
                    _ => {}
                }
            }

            let set = self.set.get(&place.local).map_or(&[][..], Vec::as_slice);
            match set {
                [] if (1..=body.arg_count).contains(&place.local.as_usize()) => {
                    return Origin::Argument { argument: place.local.as_usize() - 1, in_field };
                }
                [(_, Source::Of(from))] => place = *from,
                [(_, Source::Fixed)] => return Origin::Fixed,
                [(_, Source::ElementOf)] => return Origin::Element,
                _ => return Origin::Made(set.iter().map(|(block, _)| *block).collect()),
            }
        }
        Origin::Made(Vec::new())
    }
}

impl<'tcx> Source<'tcx> {
    fn of_value(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, value: &Rvalue<'tcx>) -> Self {
        match value {
            Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) | Rvalue::CopyForDeref(place) => Self::Of(*place),
            Rvalue::Use(operand, _) => place_of(operand).map_or(Self::Fixed, Self::Of),
            Rvalue::Cast(kind, operand, _) => {
                let held = operand.ty(body, tcx).builtin_deref(true);
                let is_array = held.is_some_and(|ty| matches!(ty.kind(), ty::Array(..)));
                match kind {
                    CastKind::PointerCoercion(PointerCoercion::Unsize, _) if is_array => Self::Fixed,
                    _ => place_of(operand).map_or(Self::Fixed, Self::Of),
                }
            }
            _ => Self::Other,
        }
    }

    fn of_call(tcx: TyCtxt<'tcx>, callee: ty::Ty<'tcx>, receiver: Option<&Operand<'tcx>>) -> Self {
        let (ty::FnDef(callee, _), Some(receiver)) = (callee.kind(), receiver) else {
            return Self::Other;
        };
        let canonical = canonical_def_path(tcx, *callee);
        match canonical.rsplit("::").next().unwrap_or(canonical.as_str()) {
            "deref" | "deref_mut" | "as_slice" | "as_mut_slice" | "as_ref" | "as_mut" | "borrow" | "borrow_mut" | "unwrap"
            | "expect" | "lock" | "read" | "write" => place_of(receiver).map_or(Self::Fixed, Self::Of),
            "index" | "index_mut" | "get" | "get_mut" | "first" | "last" | "first_mut" | "last_mut" => Self::ElementOf,
            _ => Self::Other,
        }
    }
}

fn place_of<'tcx>(operand: &Operand<'tcx>) -> Option<Place<'tcx>> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => Some(*place),
        Operand::Constant(_) | Operand::RuntimeChecks(_) => None,
    }
}

/// The call a block ends in: the function, its arguments and where it is written.
fn call_in<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    data: &rustc_middle::mir::BasicBlockData<'tcx>,
) -> Option<(DefId, Vec<Operand<'tcx>>, rustc_span::Span)> {
    if data.is_cleanup {
        return None;
    }
    let TerminatorKind::Call { func, args, fn_span, .. } = &data.terminator.as_ref()?.kind else {
        return None;
    };
    let ty::FnDef(callee, _) = func.ty(body, tcx).kind() else {
        return None;
    };
    Some((*callee, args.iter().map(|arg| arg.node.clone()).collect(), *fn_span))
}

/// The name of an operation that goes through its whole collection, the first argument.
fn linear_operation(tcx: TyCtxt<'_>, callee: DefId) -> Option<String> {
    if callee.is_local() {
        return None;
    }
    let canonical = canonical_def_path(tcx, callee);
    let tail = canonical.rsplit("::").next().unwrap_or(canonical.as_str());
    let is_vec_shift = canonical.contains("::vec::") && matches!(tail, "remove" | "insert" | "retain" | "retain_mut");
    let is_search = tail == "contains" && canonical.contains("::slice::");
    (is_vec_shift || is_search).then(|| tcx.def_path_str(callee))
}

/// Whether the loop goes through an array by value, so turns as often as the source says.
fn is_over_array<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, blocks: &FxHashSet<BasicBlock>) -> bool {
    blocks.iter().any(|&block| {
        let Some(terminator) = &body.basic_blocks[block].terminator else {
            return false;
        };
        let TerminatorKind::Call { func, .. } = &terminator.kind else {
            return false;
        };
        let ty::FnDef(callee, args) = func.ty(body, tcx).kind() else {
            return false;
        };
        let is_next = tcx.item_name(*callee).as_str() == "next";
        is_next && args.skip_binder().types().next().is_some_and(|iterator| format!("{iterator}").contains("array::IntoIter<"))
    })
}

/// Whether every way from the start of `body` to its return goes through `block`.
fn is_always_reached(body: &Body<'_>, block: BasicBlock) -> bool {
    let mut seen = FxHashSet::default();
    let mut waiting = vec![START_BLOCK];
    while let Some(at) = waiting.pop() {
        if at == block || !seen.insert(at) {
            continue;
        }
        let data = &body.basic_blocks[at];
        let Some(terminator) = &data.terminator else { continue };
        if matches!(terminator.kind, TerminatorKind::Return) {
            return false;
        }
        waiting.extend(terminator.successors().filter(|next| !body.basic_blocks[*next].is_cleanup));
    }
    true
}

/// The blocks of each natural loop of `body`, one set for each header.
fn natural_loops(body: &Body<'_>) -> Vec<FxHashSet<BasicBlock>> {
    let next_of = |block: BasicBlock| -> Vec<BasicBlock> {
        let terminator = body.basic_blocks[block].terminator.as_ref();
        terminator
            .into_iter()
            .flat_map(|terminator| terminator.successors())
            .filter(|&next| !body.basic_blocks[next].is_cleanup)
            .collect()
    };

    // Depth first: an edge to a block still on the path closes a loop.
    let mut on_path: FxHashMap<BasicBlock, bool> = FxHashMap::default();
    let mut latches: Vec<(BasicBlock, Vec<BasicBlock>)> = Vec::new();
    let mut previous: FxHashMap<BasicBlock, Vec<BasicBlock>> = FxHashMap::default();
    let mut path = vec![(START_BLOCK, next_of(START_BLOCK), 0)];
    on_path.insert(START_BLOCK, true);
    while let Some((block, nexts, at)) = path.last_mut() {
        let block = *block;
        let Some(&next) = nexts.get(*at) else {
            on_path.insert(block, false);
            path.pop();
            continue;
        };
        *at += 1;
        previous.entry(next).or_default().push(block);
        match on_path.get(&next) {
            None => {
                on_path.insert(next, true);
                path.push((next, next_of(next), 0));
            }
            Some(true) => match latches.iter_mut().find(|(header, _)| *header == next) {
                Some((_, from)) => from.push(block),
                None => latches.push((next, vec![block])),
            },
            Some(false) => {}
        }
    }

    latches
        .into_iter()
        .map(|(header, mut waiting)| {
            let mut blocks = FxHashSet::default();
            blocks.insert(header);
            while let Some(block) = waiting.pop() {
                if blocks.insert(block) {
                    waiting.extend(previous.get(&block).into_iter().flatten().copied());
                }
            }
            blocks
        })
        .collect()
}
