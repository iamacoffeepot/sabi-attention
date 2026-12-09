//! Turns the input artifact and what it refers to into one compilation request.

use std::path::Path;

use sabi_contracts::{AnalyseInput, Options};
use sabi_program::Run;

use crate::program::arguments::{Refused, arguments, format_arguments, refuse_argument_file};
use crate::program::{Fault, environment, libraries, library_source, outputs};
use crate::request::Request;
use crate::source::SourceTree;

/// The sysroot the compiler is told: a fixed path that holds nothing, so it never looks beside its own executable
/// and finds every library, the standard library included, among those of the input. It is the default team
/// analyse-host's build bakes in as well.
const PROGRAM_SYSROOT: &str = "/sysroot";

/// What the input asks for.
pub enum Prepared {
    Request(Request),
    /// The options hold something a program refuses; the result is a diagnostic that says so.
    Refused(Refused),
}

pub fn prepare(
    run: &Run,
    input: &AnalyseInput,
    options: &Options,
    scratch: &Path,
) -> Result<Prepared, Fault> {
    let mut source = SourceTree::new();
    for (path, blob) in &run.read(input.source)?.files {
        source.insert(path, run.read(*blob)?.0);
    }

    let set = run.read(input.libraries)?;
    let shown = libraries::show(run, &set, scratch)?;
    let library_source = library_source::list(run, &set)?;

    let checked = environment::check(options).and_then(|()| refuse_argument_file(&input.root));
    let listed = checked.and_then(|()| format_arguments(options)).and_then(|format| Ok((format, arguments(options)?)));
    let mut arguments = match listed {
        Ok((format, given)) => [format, given].concat(),
        Err(refused) => return Ok(Prepared::Refused(refused)),
    };
    arguments.extend(["--sysroot".to_owned(), PROGRAM_SYSROOT.to_owned()]);
    arguments.extend(shown.arguments);

    let request = Request {
        source,
        library_source,
        root: input.root.clone(),
        arguments,
        library_file_names: shown.file_names,
        libraries: shown.libraries,
        output_directory: scratch.join(outputs::DIRECTORY),
    };
    Ok(Prepared::Request(request))
}
