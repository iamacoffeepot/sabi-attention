//! The analyse program with the attention pass in it: one compilation under the run contract.
//!
//! This is the entry point of Sabi's own `analyse` program (`programs/analyse/driver/src/bin/analyse/main.rs`), which
//! has to be a file here because its exports are the program's and not the driver library's. The only change is that
//! `main` registers the attention pass with the driver first.
//!
//! It takes no arguments and reads no environment. The input is `/in/input` and the artifacts it reaches under
//! `/store`; the result is `/out/result` and `/out/staged`. A compile error is a result. Anything this returns
//! as a failure is a fault of the attempt, and the runner records it as one.
//!
//! A runner may instead run it in two steps (a library-set snapshot): [`rp_analyse_prepare`] on a world whose
//! `/in/input` is a `LibrarySet`, after which the program has returned and nothing is on its stack, then `__main_void`,
//! the `main` below, on a crate's world, in an instance given the memory the first step left.
//!
//! A runner may also take the compilation in parts: [`rp_analyse_run_until`] in place of `main`, which runs `main`
//! up to a callback of upstream's driver and returns with the compilation paused there and nothing on the program's
//! stack, then [`rp_analyse_resume_until`], as often as it pauses again. The result is the one `main` writes.
//!
//! And a runner may give an instance that holds a paused compilation a task in place of going on
//! ([`rp_analyse_task`]): the instance answers the task and is dropped, and the compilation goes on elsewhere.

// The crates this links are the compiler's own.
#![feature(rustc_private)]

use std::path::Path;
use std::process::ExitCode;
#[cfg(rp_fills)]
use std::sync::atomic::{AtomicU32, Ordering};

use sabi_analyse_driver::{Compilation, program, register_after_analysis_hook};
#[cfg(rp_fills)]
use sabi_contracts::Blob;
use sabi_program::Run;

/// Where the compiler may write its intermediate files: inside the one directory a program can write to. It is
/// made and removed again within the run, so it is never among the outputs.
const SCRATCH: &str = "/out/scratch";

fn main() -> ExitCode {
    register_after_analysis_hook(|tcx| {
        sabi_attention_pass::emit(tcx);
        Compilation::Continue
    });

    #[cfg(rp_fills)]
    if let Some(pause) = pause_named(UNTIL.load(Ordering::Relaxed)) {
        return ExitCode::from(status(program::run_until(&Run::contract(), Path::new(SCRATCH), pause)));
    }

    match program::run(&Run::contract(), Path::new(SCRATCH)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(fault) => {
            eprintln!("analyse: {fault}");
            ExitCode::FAILURE
        }
    }
}

/// The first step of a run from a library-set snapshot (`program::prepare`). 0 when the set's metadata was read and
/// kept; 1 when not, with the reason on standard error.
#[unsafe(no_mangle)]
pub extern "C" fn rp_analyse_prepare() -> i32 {
    match program::prepare(&Run::contract()) {
        Ok(_) => 0,
        Err(fault) => {
            eprintln!("analyse: {fault}");
            1
        }
    }
}

/// A whole call's worth of a run taken in parts ended at the run's end: the result is written.
#[cfg(rp_fills)]
const FINISHED: u8 = 0;

/// A call of a run taken in parts ended at the pause it was asked for.
#[cfg(rp_fills)]
const PAUSED: u8 = 1;

/// A call of a run taken in parts failed, with the reason on standard error.
#[cfg(rp_fills)]
const FAULT: u8 = 2;

/// A call of a run taken in parts ended at the run's end, with a result that is not the one a whole run writes:
/// the runner is to throw it away and run the crate whole.
#[cfg(rp_fills)]
const NOT_AS_WHOLE: u8 = 3;

/// What [`UNTIL`] holds when `main` runs to the run's end, and what [`rp_analyse_resume_until`] is given to go on
/// to it.
#[cfg(rp_fills)]
const TO_THE_END: u32 = 0;

/// The number of the pause `main` runs to: [`TO_THE_END`] unless [`rp_analyse_run_until`] named one.
#[cfg(rp_fills)]
static UNTIL: AtomicU32 = AtomicU32::new(TO_THE_END);

/// The pause a number names to the two entries below: 1 is after expansion, 2 after analysis, 3 once code
/// generation is started, where the crate is split into units and none is lowered, and 4 with the crate's items
/// checked and no body checked, which a compilation meets between 1 and 2.
#[cfg(rp_fills)]
fn pause_named(number: u32) -> Option<sabi_analyse_driver::pause::Pause> {
    use sabi_analyse_driver::pause::Pause;

    match number {
        1 => Some(Pause::AfterExpansion),
        2 => Some(Pause::AfterAnalysis),
        3 => Some(Pause::CodeStarted),
        4 => Some(Pause::ItemsChecked),
        _ => None,
    }
}

/// What a call of a run taken in parts returns.
#[cfg(rp_fills)]
fn status(progress: Result<program::Progress, program::Fault>) -> u8 {
    match progress {
        Ok(program::Progress::Finished) => FINISHED,
        Ok(program::Progress::Paused) => PAUSED,
        Ok(program::Progress::NotAsWhole) => NOT_AS_WHOLE,
        Err(fault) => {
            eprintln!("analyse: {fault}");
            FAULT
        }
    }
}

/// Runs `main` up to the pause `pause` names. [`PAUSED`] when it paused there; [`FINISHED`] when the run ended
/// first, as a run does that stops early; [`NOT_AS_WHOLE`] when it ended first and a whole run would say
/// otherwise; [`FAULT`] when it failed or `pause` names none.
///
/// The run starts through the program's own start and not through a call of its own, so that the standard
/// library's runtime is as a whole run has it: a panic names the thread `main`, as a whole run's does.
#[cfg(rp_fills)]
#[unsafe(no_mangle)]
pub extern "C" fn rp_analyse_run_until(pause: u32) -> i32 {
    if pause_named(pause).is_none() {
        eprintln!("analyse: no pause is numbered {pause}");
        return i32::from(FAULT);
    }
    UNTIL.store(pause, Ordering::Relaxed);
    program::start()
}

/// Goes on with the paused compilation: to the pause `pause` names, or to its end when `pause` is 0. The statuses
/// are those of [`rp_analyse_run_until`].
#[cfg(rp_fills)]
#[unsafe(no_mangle)]
pub extern "C" fn rp_analyse_resume_until(pause: u32) -> i32 {
    let onward = match (pause, pause_named(pause)) {
        (TO_THE_END, _) => program::Onward::ToTheEnd,
        (_, Some(pause)) => program::Onward::Until(pause),
        (_, None) => {
            eprintln!("analyse: no pause is numbered {pause}");
            return i32::from(FAULT);
        }
    };
    i32::from(status(program::resume(&Run::contract(), onward)))
}

/// Does the task `/in/task` names on the paused compilation, and writes the task's answer where `main` writes a
/// run's result. [`FINISHED`] when the answer is written, and [`FAULT`] when no compilation is paused or the task
/// failed. The instance has then done its work: its compilation is not gone on with.
#[cfg(rp_fills)]
#[unsafe(no_mangle)]
pub extern "C" fn rp_analyse_task() -> i32 {
    match program::task(&Run::contract()) {
        Ok(()) => i32::from(FINISHED),
        Err(fault) => {
            eprintln!("analyse: {fault}");
            // The standard error of an instance that holds a paused compilation is that compilation's, kept for
            // its result, and is dropped with the instance. A task says why it has no answer where its runner
            // looks for that.
            let why = format!("{fault}\n{}", last_said());
            let _ = Run::contract().leave(NO_ANSWER, &Blob(why.into_bytes()));
            i32::from(FAULT)
        }
    }
}

/// The end of what the paused compilation's standard error holds: where a panic of the compiler in a task said
/// what it was.
#[cfg(rp_fills)]
fn last_said() -> String {
    /// As much as a few lines of a panic take.
    const LAST_BYTES: usize = 1500;
    let said = std::fs::read(Path::new(SCRATCH).with_extension("standard-error")).unwrap_or_default();
    let from = said.len().saturating_sub(LAST_BYTES);
    String::from_utf8_lossy(&said[from..]).into_owned()
}

/// The name, under `/out`, of what a task that has no answer leaves: why, as text.
#[cfg(rp_fills)]
const NO_ANSWER: &str = "fault";
