//! A task: one piece of work on the paused compilation, done in an instance that is dropped afterwards.
//!
//! The runner pauses a run ([`super::run_until`]), keeps the program, and gives what it kept to as many instances
//! as it has tasks, each with its task at `/in/task`. A task looks at the compilation without going on with it
//! (`rustc_interface::pause::enter`), so whatever it makes the compiler compute stays in its own instance, and it
//! writes its answer where a run writes its result. The run's own result is never written there: the instance
//! that goes on with the compilation is another one.
//!
//! A task names an item by its def path hash (`ItemName`), which is the same in every compilation of the crate,
//! and never by an index of this one.

use std::panic::{self, AssertUnwindSafe};

use rustc_data_structures::fx::{FxHashMap, FxIndexMap};
use rustc_hir::OwnerId;
use rustc_middle::ty::TyCtxt;
use rustc_span::def_id::{DefId, LocalDefId};
use sabi_analyse_lower::facts::CrateFacts;
use sabi_analyse_lower::units;
use sabi_contracts::{
    Bodies, BodiesTask, CheckBodiesTask, CheckGroupTask, CheckedBodies, CompareCheckedTask, ComparedChecked, ItemName,
    Kind, LowerUnitTask, OptimiseGroupTask, tag_of, unframe,
};
use sabi_program::{ProgramError, Run};

use super::{Fault, paused};
use crate::checked::{self, Wanted};
use crate::pause;

/// Does the task the run was given on the compilation this program has paused, and writes its answer.
///
/// # Errors
///
/// [`Fault::NotCarried`] when no compilation is paused, the task is of a kind this program does not do, or the
/// compiler panicked in it; and the [`Fault`] of a task that cannot be read or an answer that cannot be written.
pub fn task(run: &Run) -> Result<(), Fault> {
    if !rustc_interface::pause::is_paused() {
        return Err(Fault::NotCarried("a task for a program that has no compilation paused".to_owned()));
    }

    let framed = run.task()?;
    let undecoded = |error| Fault::Program(ProgramError::Decode("/in/task".into(), error));
    let kind = tag_of(&framed).map_err(undecoded)?;
    if kind == BodiesTask::TAG {
        let BodiesTask = unframe(&framed).map_err(undecoded)?;
        let bodies = looking(bodies)?;
        run.finish(&Bodies { bodies })?;
        return Ok(());
    }
    if kind == LowerUnitTask::TAG {
        let LowerUnitTask { name } = unframe(&framed).map_err(undecoded)?;
        let diagnostics_before = diagnostics_bytes();
        let lowered = looking(|tcx| units::named(tcx, &name, &CrateFacts::of(tcx)))?;
        let Some(unit) = lowered else {
            return Err(Fault::NotCarried(format!("the crate has no unit named {name}")));
        };
        // A diagnostic emitted here would be lost with this instance, so a unit whose lowering says anything is
        // not answered: the compilation lowers the crate's units itself, and says it there.
        let said_something = diagnostics_bytes() != diagnostics_before;
        if said_something {
            return Err(Fault::NotCarried(format!("lowering the unit {name} emitted a diagnostic")));
        }
        run.finish(&unit)?;
        return Ok(());
    }
    if kind == CheckBodiesTask::TAG {
        let CheckBodiesTask { bodies } = unframe(&framed).map_err(undecoded)?;
        // What the task says from here on is lost with its instance, so what it writes says whether it said
        // anything. Lowering the crate is done by then: the compilation that goes on says that itself.
        let written = looking(|tcx| {
            let said_before = diagnostics_bytes();
            checked::write(tcx, &bodies, Wanted::Everything, || diagnostics_bytes() != said_before)
        })?;
        let written = written.map_err(Fault::NotCarried)?;
        run.finish(&CheckedBodies(written))?;
        return Ok(());
    }
    if kind == CheckGroupTask::TAG {
        let CheckGroupTask { group, groups } = unframe(&framed).map_err(undecoded)?;
        let written = looking(|tcx| {
            let of_group = group_of(tcx, group, groups);
            let said_before = diagnostics_bytes();
            checked::write(tcx, &of_group, Wanted::WhatARunTakes, || diagnostics_bytes() != said_before)
        })?;
        let written = written.map_err(Fault::NotCarried)?;
        run.finish(&CheckedBodies(written))?;
        return Ok(());
    }
    if kind == OptimiseGroupTask::TAG {
        let OptimiseGroupTask { group, groups } = unframe(&framed).map_err(undecoded)?;
        let written = looking(|tcx| {
            let of_group = group_of(tcx, group, groups);
            let said_before = diagnostics_bytes();
            checked::write(tcx, &of_group, Wanted::Optimised, || diagnostics_bytes() != said_before)
        })?;
        let written = written.map_err(Fault::NotCarried)?;
        run.finish(&CheckedBodies(written))?;
        return Ok(());
    }
    if kind == CompareCheckedTask::TAG {
        // The task names what to compare by its digest, for whoever remembers the answer; the bytes are the ones
        // the runner gave beside it.
        let CompareCheckedTask { checked: _ } = unframe(&framed).map_err(undecoded)?;
        let Some(CheckedBodies(written)) = run.given(GIVEN_CHECKED)? else {
            return Err(Fault::NotCarried("a task to compare checked bodies, given none".to_owned()));
        };
        let bodies = looking(|tcx| checked::compare(tcx, &written))?.map_err(Fault::NotCarried)?;
        run.finish(&ComparedChecked { bodies })?;
        return Ok(());
    }
    Err(Fault::NotCarried(format!("a task of the kind {kind}")))
}

/// The name, under `/in`, of the checked bodies a runner gives a task that compares them.
const GIVEN_CHECKED: &str = "checked";

/// Runs `look` inside the paused compilation, with the crate lowered to HIR. A panic of the compiler is the task's
/// failure and not the program's end, so that the runner hears a status.
///
/// Lowering a crate makes definitions and expansions, and what tells two like expansions apart is the order they
/// were made in. Upstream lowers an item when something first asks for it, and the first thing its analysis asks
/// for is every item of the crate, in the crate's order. A task would ask for something else first, so every task
/// begins as the analysis does: its instance then holds the definitions and expansions every other task holds,
/// and the ones the compilation has once it goes on to analysis.
///
/// The lowering is the task's own, done in its instance and dropped with it. The paused compilation is kept as
/// upstream has it at the pause, where a compilation after expansion has lowered nothing: one that is never
/// analysed never lowers its crate, and what upstream does before analysis still finds the crate as it was parsed.
fn looking<T>(look: impl for<'tcx> FnOnce(TyCtxt<'tcx>) -> T) -> Result<T, Fault> {
    let lowered_then_look = || {
        rustc_interface::pause::enter(|_, tcx| {
            tcx.ensure_done().hir_crate_items(());
            look(tcx)
        })
    };
    let looked = panic::catch_unwind(AssertUnwindSafe(lowered_then_look));
    looked.map_err(|_| Fault::NotCarried("the compiler panicked in a task".to_owned()))
}

/// Every item of the crate that has a body, in ascending order of its name.
fn bodies(tcx: TyCtxt<'_>) -> Vec<ItemName> {
    tcx.hir_body_owners().map(|owner| item_name(tcx, owner.to_def_id())).collect()
}

/// The bodies of group `group` when the crate's bodies are split into `groups` groups of about equal weight, in
/// the order of the source. An item's weight is the number of nodes its HIR has, and every body of an item (its
/// closures, its constants) is in the item's group: they are checked with it. An item belongs to the group its
/// place in the crate's whole weight falls in, so every task splits the bodies alike.
fn group_of(tcx: TyCtxt<'_>, group: u64, groups: u64) -> Vec<ItemName> {
    let bodies: Vec<LocalDefId> = tcx.hir_body_owners().collect();
    let item_of = |body: LocalDefId| tcx.local_def_id_to_hir_id(body).owner;
    let weight_of = |item: OwnerId| tcx.hir_owner_nodes(item).nodes.len() as u128;

    let mut weighed: FxIndexMap<OwnerId, u128> = FxIndexMap::default();
    for body in &bodies {
        let item = item_of(*body);
        weighed.entry(item).or_insert_with(|| weight_of(item));
    }
    let whole: u128 = weighed.values().sum::<u128>().max(1);

    let mut before = 0;
    let mut groups_of_items: FxHashMap<OwnerId, u128> = FxHashMap::default();
    for (item, weight) in &weighed {
        groups_of_items.insert(*item, before * u128::from(groups) / whole);
        before += weight;
    }
    let in_group = |body: &LocalDefId| groups_of_items.get(&item_of(*body)) == Some(&u128::from(group));
    bodies.iter().filter(|body| in_group(body)).map(|body| item_name(tcx, body.to_def_id())).collect()
}

/// How many bytes of diagnostics the paused compilation has emitted so far.
fn diagnostics_bytes() -> usize {
    paused::paused(pause::Paused::diagnostics_bytes).unwrap_or_default()
}

/// The name an item keeps across compilations.
fn item_name(tcx: TyCtxt<'_>, item: DefId) -> ItemName {
    let hash = tcx.def_path_hash(item);
    ItemName { crate_id: hash.stable_crate_id().as_u64(), path_hash: hash.local_hash().as_u64() }
}
