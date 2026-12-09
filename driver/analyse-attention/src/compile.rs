//! One compilation from request to results.
//!
//! The compilation itself is upstream's own driver, `rustc_driver_impl::run_compiler`, given the argument list
//! native rustc would be given. So every branch of it is upstream's code and stays in step with it: option
//! parsing, the options that print and stop (`--print`, `-Z unpretty`, `--explain`, `--version`, the help lists,
//! `-Z ls`), dep-info and interface writing, and the pipeline from parsing to the backend's `link`. What is ours
//! goes in through the one hook upstream's driver gives every tool built on it, `Callbacks::config`: where source
//! is read from, where intermediate files go, and which backend lowers the crate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::{env, panic, thread};

use rustc_driver_impl::{Callbacks, Compilation};
use rustc_errors::FatalErrorMarker;
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{Jobs, LinkerJobs, OutputType};
use rustc_span::source_map::FileLoader;

use sabi_contracts::{Ref, UnitIr};
use sabi_program::ProgramError;

use crate::backend::{LinkDirectives, MakeBackend, Sink};
use crate::diagnostics::{self, DiagnosticsBuffer};
use crate::ice_file::{self, IceFileOff};
use crate::linked_crates;
use crate::linker_lints;
use crate::logger;
use crate::metadata_loader::StoreFault;
use crate::pause::{Pause, Pauses};
use crate::request::Request;
use crate::source::TreeLoader;

/// How a run ended. A compile error is a result like any other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The crate compiled; any diagnostics are warnings.
    Compiled,
    /// The compiler ended without an error and without a crate, because an option asked it to stop before then:
    /// it printed what was asked for (`-Z unpretty`, `-W help`, `-C help`) or was told how far to go
    /// (`-Z parse-crate-root-only`, `-Z no-analysis`). Native rustc exits with status 0 and writes no output file.
    Stopped,
    /// The crate has errors; the diagnostics say which.
    Errors,
    /// The compiler panicked: an internal compiler error. The diagnostics hold what was emitted before the panic,
    /// and the standard error holds the panic's message and upstream's report of it, as native rustc writes them
    /// before it exits with status 101.
    InternalError,
}

/// Everything one run produces.
pub struct Outcome {
    pub status: Status,
    /// The `Diagnostics` result: rustc's JSON diagnostics, one per line, in emission order.
    pub diagnostics: Vec<u8>,
    /// The `CrateMetadata` result, when the crate compiled and its type has metadata.
    pub metadata: Option<Vec<u8>>,
    /// One `UnitIr` per codegen unit, when the crate compiled and code was asked for.
    pub units: Vec<UnitIr>,
    /// The same units by reference, when tasks lowered them and this compilation did not: `units` is then empty.
    pub units_by_tasks: Vec<Ref<UnitIr>>,
    /// What the link program needs to know, when the crate compiled.
    pub link: LinkDirectives,
    /// The crate types rustc resolved, in its order and its words, when the crate compiled.
    pub crate_types: Vec<String>,
    /// The Rust crates rustc hands the linker, in its order, each as the position of its library in the request's
    /// `library_file_names`; empty unless the crate compiled and is linked.
    pub linked_libraries: Vec<u32>,
    /// The file the crate's metadata is written to under `--emit metadata`, relative to the output directory.
    /// `None` when analysis did not pass, and then no such file was written.
    pub metadata_file: Option<PathBuf>,
}

/// What upstream's driver takes as `argv[0]` and drops.
const PROGRAM_NAME: &str = "rustc";

/// Ends the options, so that the crate root is an input file whatever its first character is.
const END_OF_OPTIONS: &str = "--";

/// The job counts every compile runs with, whatever the options and the machine say: a program runs on the one
/// thread it was started on. Upstream parses `-Z threads` first, so a value it refuses is refused in its words;
/// a count it accepts changes nothing in a result (the option is untracked upstream for that reason), and here it
/// changes nothing at all. Left alone, the back-end count would be the machine's number of processors.
const SINGLE_THREADED: Jobs = Jobs { frontend: None, backend: None, linker: LinkerJobs::Default };

/// Compiles one crate.
///
/// A panic that is not the compiler's own "fatal error" marker is an internal compiler error. Native rustc
/// reports it on standard error and exits with status 101; here it is a status like the others, and the report is
/// whatever upstream's panic hook wrote to standard error, which the caller holds.
///
/// # Errors
///
/// The store read that failed when the compiler loaded a library's metadata (`crate::metadata_loader`): a broken
/// input, which ends the run as a fault and never as a result.
pub fn compile(request: Request, make_backend: MakeBackend) -> Result<Outcome, ProgramError> {
    let underway = Underway::begin(&request);
    let sink = underway.sink.clone();
    let run = panic::AssertUnwindSafe(|| run(request, make_backend, sink, Pauses::never()));
    underway.conclude(panic::catch_unwind(run))
}

/// A compilation between its start and its end: what its outcome is read from once the compiler has returned.
pub(crate) struct Underway {
    pub(crate) buffer: DiagnosticsBuffer,
    pub(crate) sink: Sink,
    library_file_names: Vec<String>,
    working_directory: PathBuf,
}

impl Underway {
    /// Sets up what the compiler writes into, before it is started on `request`.
    pub(crate) fn begin(request: &Request) -> Self {
        let buffer = DiagnosticsBuffer::default();
        diagnostics::collect_into(buffer.clone());

        Self {
            buffer,
            sink: Sink::new(request.libraries.clone()),
            library_file_names: request.library_file_names.clone(),
            working_directory: env::current_dir().expect("the program has a working directory"),
        }
    }

    /// The outcome of a compilation whose compiler returned as `ended` says.
    pub(crate) fn conclude(self, ended: thread::Result<()>) -> Result<Outcome, ProgramError> {
        let Self { buffer, sink, library_file_names, working_directory } = self;
        enter(&working_directory);

        // The report of an internal error is upstream's panic hook, installed for the compile (`run`). A panic of
        // the program's own after this point is reported by the standard hook.
        drop(panic::take_hook());

        // Whether the crate compiled is what the backend says: its `link` is the last thing upstream's driver does
        // for a crate, or, when `--emit` asks for neither `link` nor `metadata` (`--emit=obj`), the join of its
        // code, after which upstream calls no `link`. None of the branches that stop before codegen reach the
        // backend at all. So no condition of upstream's driver is repeated here to tell "stopped" from "compiled".
        let collected = sink.take();
        let status = match ended {
            Ok(()) if collected.linked => Status::Compiled,
            Ok(()) => Status::Stopped,
            Err(payload) if payload.is::<FatalErrorMarker>() => Status::Errors,
            Err(payload) => match payload.downcast::<StoreFault>() {
                Ok(fault) => return Err(fault.0),
                Err(_) => Status::InternalError,
            },
        };

        let compiled = status == Status::Compiled;
        let linked_libraries = if compiled {
            linked_crates::positions(&library_file_names, &collected.linked_crate_files)
        } else {
            Vec::new()
        };
        let outcome = Outcome {
            status,
            diagnostics: buffer.take(),
            metadata: collected.metadata.filter(|_| compiled),
            units: if compiled { collected.units } else { Vec::new() },
            units_by_tasks: if compiled { collected.units_by_tasks } else { Vec::new() },
            link: if compiled { collected.link } else { LinkDirectives::default() },
            crate_types: if compiled { collected.crate_types } else { Vec::new() },
            linked_libraries,
            metadata_file: collected.metadata_file,
        };
        Ok(outcome)
    }
}

/// Makes `directory` the working directory. It was made by the caller and stays for the run, so a failure is the
/// program's own fault.
fn enter(directory: &Path) {
    if let Err(error) = env::set_current_dir(directory) {
        panic!("could not enter {}: {error}", directory.display());
    }
}

/// The argument list native rustc would be started with for this request. An empty root is "no input file": the
/// options that need no crate (`-C help`, `-W help`) still answer, and a compile is upstream's own error.
fn command_line(arguments: Vec<String>, root: String) -> Vec<String> {
    let mut line = vec![PROGRAM_NAME.to_owned()];
    line.extend(arguments);
    if !root.is_empty() {
        line.extend([END_OF_OPTIONS.to_owned(), root]);
    }
    line
}

/// What the driver sets on upstream's configuration, handed over when upstream asks for it.
struct Settings {
    ice_file: IceFileOff,
    loader: Box<dyn FileLoader + Send + Sync>,
    make_backend: MakeBackend,
    sink: Sink,
    output_directory: PathBuf,
}

/// The driver's side of upstream's `Callbacks`. Upstream calls `config` once, after the options are parsed and
/// before the compiler is made, `after_expansion` once for a crate that was resolved, and `after_analysis` once for
/// a crate that passed analysis.
pub(crate) struct Hooks {
    settings: Option<Settings>,
    sink: Sink,
    pauses: Pauses,
}

impl Hooks {
    /// The hooks of a compilation that is past its configuration: one going on from a pause.
    #[cfg(rp_fills)]
    pub(crate) fn past_configuration(sink: Sink, pauses: Pauses) -> Self {
        Self { settings: None, sink, pauses }
    }
}

impl Callbacks for Hooks {
    /// Upstream's option tables leave path trimming off; its own driver turns it on in this hook
    /// (`rustc_driver_impl/src/lib.rs`, `TimePassesCallbacks::config`), and every diagnostic that prints a type or
    /// an item path depends on it: with it off, ``unused `Result` `` reads ``unused `core::result::Result` ``.
    // The session does not exist at this point, so the field is written directly, as upstream's hook writes it.
    #[allow(rustc::bad_opt_access)]
    fn config(&mut self, config: &mut interface::Config) {
        let Some(settings) = self.settings.take() else { return };
        let Settings { ice_file, loader, make_backend, sink, output_directory } = settings;

        ice_file.restore();

        config.opts.trimmed_def_paths = true;
        config.opts.jobs = SINGLE_THREADED;
        config.output_file = None;
        config.output_dir = None;
        // Native rustc started in a crate's directory with no `--out-dir` names its outputs by file name alone and
        // writes them where it was started (contracts/README.md, "Output files", point 4). The output directory is
        // entered once the session and its source map are made, so the working directory they record is still the
        // file loader's `/` (and `-Z remap-cwd-prefix` still maps `/`), and before the first output is written
        // (`dep-info` of a pretty-printing run is written before every later hook).
        config.psess_created = Some(Box::new(move |_| enter(&output_directory)));
        config.file_loader = Some(loader);
        config.make_codegen_backend = Some(Box::new(move |early_sess| make_backend(early_sess, sink)));
        config.override_queries = Some(crate::handed::answer_from_what_is_handed);
    }

    fn after_expansion<'tcx>(&mut self, _compiler: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        self.pauses.answer(Pause::AfterExpansion, tcx)
    }

    /// The linker lints are read here because this is the last place upstream hands a tool the type context: the
    /// backend's `link`, where the rest of the link directives are gathered, is given the session alone.
    fn after_analysis<'tcx>(&mut self, _compiler: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        self.sink.set_linker_lints(linker_lints::at_crate_root(tcx));
        self.sink.set_metadata_file(tcx.output_filenames(()).path(OutputType::Metadata).as_path().to_path_buf());
        crate::attention::emit(tcx);
        self.pauses.answer(Pause::AfterAnalysis, tcx)
    }
}

pub(crate) fn run(request: Request, make_backend: MakeBackend, sink: Sink, pauses: Pauses) {
    let Request { source, library_source, root, arguments, output_directory, .. } = request;

    let loader = Box::new(TreeLoader::new(Arc::new(source), library_source));
    let settings = Settings { ice_file: ice_file::turn_off(), loader, make_backend, sink: sink.clone(), output_directory };
    let mut hooks = Hooks { settings: Some(settings), sink, pauses };

    // What upstream's `main` does before it runs the compiler, less what a program has no use for (signal
    // handlers): the logger, and the panic hook that reports an internal compiler error. The hook asks where the
    // report file goes, which is decided, as "nowhere", from the moment the file was turned off above.
    logger::start();
    rustc_driver_impl::install_ice_hook(rustc_driver_impl::DEFAULT_BUG_REPORT_URL, |_| ());

    rustc_driver_impl::run_compiler(&command_line(arguments, root), &mut hooks);
}
