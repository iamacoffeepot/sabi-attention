//! The driver as a program of the run contract: an `rp.analyse.input.v4` artifact goes in, an
//! `rp.analyse.result.v4` artifact and the artifacts it refers to come out.
//!
//! Nothing here knows about a command line. The caller gives the run's view of the world (`/in`, `/store`, `/out`
//! under some root). Every library the compiler sees, the standard library included, comes from the input's
//! `LibrarySet`: the compiler is given a sysroot that holds nothing.

mod arguments;
mod environment;
mod input;
mod libraries;
mod library_source;
mod outputs;
#[cfg(rp_fills)]
mod paused;
#[cfg(rp_fills)]
mod task;
mod refusal;
mod result;
mod streams;

use std::path::{Path, PathBuf};
use std::{fmt, fs, io};

use sabi_contracts::{AnalyseInput, LibrarySet};
use sabi_program::{ProgramError, Run};

pub use self::arguments::{Refused, arguments, format_arguments};
#[cfg(rp_fills)]
pub use self::paused::{Onward, Progress, resume, run_until, start};
#[cfg(rp_fills)]
pub use self::task::task;
pub use self::streams::{Held, Texts};
use self::input::Prepared;
use crate::backend;
use crate::compile::{Outcome, compile};
use crate::metadata_loader::{self, PrepareFault};
use crate::request::Request;

/// Why a run produced no result. A compile error is not one of these: it is a result.
#[derive(Debug)]
pub enum Fault {
    /// The input could not be read, or a result could not be written.
    Program(ProgramError),
    /// The scratch directory could not be made or removed.
    Scratch(PathBuf, io::Error),
    /// The standard streams could not be taken for the result, or given back.
    Streams(io::Error),
    /// The input asks for something the driver does not carry yet.
    NotCarried(String),
    /// The compiler wrote a diagnostic that is not UTF-8.
    DiagnosticsText,
}

impl fmt::Display for Fault {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Program(error) => write!(out, "{error}"),
            Self::Scratch(path, error) => write!(out, "{}: {error}", path.display()),
            Self::Streams(error) => write!(out, "the standard streams: {error}"),
            Self::NotCarried(what) => write!(out, "not carried yet: {what}"),
            Self::DiagnosticsText => write!(out, "a diagnostic is not UTF-8"),
        }
    }
}

impl std::error::Error for Fault {}

impl From<ProgramError> for Fault {
    fn from(error: ProgramError) -> Self {
        Self::Program(error)
    }
}

/// Runs one compilation under the run contract.
///
/// `scratch` is a directory the compiler may write intermediate files into; it must not exist yet and is removed
/// again before the result is written, so nothing of it remains among the outputs.
pub fn run(run: &Run, scratch: &Path) -> Result<(), Fault> {
    let (outcome, texts) = match begin(run, scratch)? {
        Prepared::Request(request) => compile_holding_streams(request, scratch)?,
        Prepared::Refused(refused) => (refusal::outcome(&refused), Texts::default()),
    };
    finish(run, scratch, outcome, texts)
}

/// The start of a run: reads the input, makes the scratch directory with the output directory inside it, and
/// prepares the compilation the input asks for.
fn begin(run: &Run, scratch: &Path) -> Result<Prepared, Fault> {
    let input: AnalyseInput = run.input()?;
    let options = run.read(input.options)?;
    environment::establish(&options);

    let scratch_fault = |error| Fault::Scratch(scratch.to_path_buf(), error);
    fs::create_dir(scratch).map_err(scratch_fault)?;
    fs::create_dir(scratch.join(outputs::DIRECTORY)).map_err(scratch_fault)?;
    input::prepare(run, &input, &options, scratch)
}

/// The end of a run: gathers the files the compiler left, removes the scratch directory, and writes the result.
fn finish(run: &Run, scratch: &Path, outcome: Outcome, texts: Texts) -> Result<(), Fault> {
    let scratch_fault = |error| Fault::Scratch(scratch.to_path_buf(), error);
    let output_directory = scratch.join(outputs::DIRECTORY);
    let written = outputs::gather(&output_directory, outcome.metadata_file.as_deref()).map_err(scratch_fault)?;
    fs::remove_dir_all(scratch).map_err(scratch_fault)?;

    result::write(run, outcome, texts, written)
}

/// The first step of a run from a library-set snapshot: `/in/input` is a `LibrarySet`, and the metadata of each of
/// its libraries is read, checked against its digest and kept (`metadata_loader::prepare`). Nothing of a crate is
/// read, and nothing is written. Returns the number of libraries kept.
///
/// # Errors
///
/// The [`Fault`] of a read that fails, and [`Fault::NotCarried`] for a second preparation.
pub fn prepare(run: &Run) -> Result<usize, Fault> {
    let set: LibrarySet = run.input()?;
    metadata_loader::prepare(run, &set).map_err(|fault| match fault {
        PrepareFault::Program(error) => Fault::Program(error),
        PrepareFault::Twice => Fault::NotCarried("a second library-set preparation".to_owned()),
    })
}

/// Compiles with the two standard streams held, so what the compiler prints is gathered for the result
/// (`standard_output` and `standard_error` of `rp.analyse.result.v4`) and not only shown.
fn compile_holding_streams(request: Request, scratch: &Path) -> Result<(Outcome, Texts), Fault> {
    let held = Held::take(scratch).map_err(Fault::Streams)?;
    let outcome = compile(request, backend::lowering());
    let texts = held.give_back().map_err(Fault::Streams)?;
    Ok((outcome?, texts))
}
