//! The backend socket: what the driver needs from whatever lowers the crate.

use std::any::Any;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use sabi_contracts::{LinkerLint, NamedNativeLibrary, Ref, UnitIr};
use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo};
use rustc_metadata::EncodedMetadata;
use rustc_metadata::creader::MetadataLoaderDyn;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OutputFilenames, OutputType};
use rustc_session::{IncrCompSession, Session};

use sabi_analyse_lower::backend::BackendSession;

use crate::metadata_loader::StoreLibraries;

/// What the link program needs to know about the crate, beyond its objects.
#[derive(Clone, Debug, Default)]
pub struct LinkDirectives {
    /// The symbols the finished module must export, ascending by bytes, no two equal.
    pub exported_symbols: Vec<String>,
    /// What the linker is given beyond objects and libraries, in order: each `link-arg` directive rustc would
    /// pass on, then each `-C link-arg`.
    pub link_args: Vec<String>,
    /// The native libraries the crate names, in rustc's order (`crate::native_libraries`).
    pub native_libraries: Vec<NamedNativeLibrary>,
    /// The level and notes of each lint rustc reports a linker's output under (`crate::linker_lints`).
    pub linker_lints: Vec<LinkerLint>,
}

/// What a backend hands back to the driver in place of files on disk.
#[derive(Default)]
pub struct Collected {
    /// The crate's metadata as rustc encodes it, when the crate type has metadata.
    pub metadata: Option<Vec<u8>>,
    /// The lowered units, ascending by name.
    pub units: Vec<UnitIr>,
    /// Who lowers the units.
    pub lowering: Lowering,
    /// The crate's units as tasks lowered them, by reference and ascending by name: what the units are when the
    /// backend left the lowering to others and whoever went on with the compilation was given them. Empty
    /// otherwise, and `units` then holds them.
    pub units_by_tasks: Vec<Ref<UnitIr>>,
    pub link: LinkDirectives,
    /// The crate types rustc resolved for the crate, in its order and its words (`rlib`, `bin`, `proc-macro`).
    pub crate_types: Vec<String>,
    /// The file of each Rust crate rustc would hand the linker, in its order (`crate::linked_crates`).
    pub linked_crate_files: Vec<PathBuf>,
    /// Whether the backend heard the end of the crate (its `link`, or the join of its code when upstream calls no
    /// `link`): the compiler went all the way and the crate compiled.
    pub linked: bool,
    /// Where rustc writes the crate's metadata under `--emit metadata`, set when analysis passed.
    pub metadata_file: Option<PathBuf>,
}

/// Who lowers the crate's units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Lowering {
    /// The backend, when upstream asks it for the crate's code.
    #[default]
    Backend,
    /// Whoever goes on with the compilation once it has paused with code generation started. The backend has not
    /// been asked for the crate's code yet, and may never be.
    Left,
    /// As `Left`, and the backend was asked for the crate's code and handed back no unit: the units are owed.
    Owed,
}

/// Shared between the driver and the backend it creates. The backend fills it during `link`.
#[derive(Clone)]
pub struct Sink {
    collected: Arc<Mutex<Collected>>,
    /// Where the backend's metadata loader reads the libraries' metadata.
    libraries: StoreLibraries,
}

impl Sink {
    #[must_use]
    pub fn new(libraries: StoreLibraries) -> Self {
        Self { collected: Arc::default(), libraries }
    }

    pub fn set_metadata(&self, metadata: &EncodedMetadata) {
        let bytes = metadata.full();
        if !bytes.is_empty() {
            self.collected.lock().unwrap().metadata = Some(bytes.to_vec());
        }
    }

    pub fn push_unit(&self, unit: UnitIr) {
        self.collected.lock().unwrap().units.push(unit);
    }

    /// Leaves the lowering of the crate's units to whoever goes on with the compilation once it has paused with
    /// code generation started.
    pub fn leave_units_to_others(&self) {
        self.collected.lock().unwrap().lowering = Lowering::Left;
    }

    /// Whether the backend was asked for the crate's code and left its units to others: they are owed.
    #[must_use]
    pub fn units_owed(&self) -> bool {
        self.collected.lock().unwrap().lowering == Lowering::Owed
    }

    /// Takes the crate's units as tasks lowered them, ascending by name, in place of lowering them.
    pub fn set_units_by_tasks(&self, units: Vec<Ref<UnitIr>>) {
        self.collected.lock().unwrap().units_by_tasks = units;
    }

    /// Whether the units are owed and nobody handed them over: whoever goes on with the compilation lowers them.
    #[must_use]
    pub fn lowers_owed_units(&self) -> bool {
        let collected = self.collected.lock().unwrap();
        collected.lowering == Lowering::Owed && collected.units_by_tasks.is_empty()
    }

    /// Records what the session and the crate say about linking, and that the backend's `link`, or the join of
    /// its code, was reached. Both may come for one crate; the second records the same.
    ///
    /// Upstream turns each exported symbol into an `--export` argument for the linker process
    /// (`WasmLd::export_symbols`); here the names leave as data for the link program.
    pub fn set_link(&self, sess: &Session, crate_info: &CrateInfo) {
        let mut exported_symbols: Vec<String> = crate_info
            .crate_types
            .iter()
            .filter_map(|crate_type| crate_info.exported_symbols.get(crate_type))
            .flatten()
            .map(|symbol| symbol.name.clone())
            .collect();
        exported_symbols.sort();
        exported_symbols.dedup();

        let named = crate::native_libraries::named(sess, crate_info);
        let mut link_args = named.link_args;
        link_args.extend(sess.opts.cg.link_args.iter().cloned());

        // `contracts/README.md`, "`emit` and where a crate ends": a crate nobody asked code of has no units. For
        // `metadata` and `dep-info` alone upstream never starts the backend; for `mir` it does, as native rustc
        // does and with the diagnostics that brings, and what was lowered is dropped here.
        let code_asked = sess.opts.output_types.keys().any(needs_code);

        let mut collected = self.collected.lock().unwrap();
        if !code_asked {
            collected.units.clear();
            collected.units_by_tasks.clear();
        }
        collected.link.exported_symbols = exported_symbols;
        collected.link.link_args = link_args;
        collected.link.native_libraries = named.libraries;
        collected.crate_types = crate_info.crate_types.iter().map(ToString::to_string).collect();
        collected.linked_crate_files = crate::linked_crates::files(sess, crate_info);
        collected.linked = true;
    }

    /// Records the linker lints as they stand at the crate root. The driver calls this once analysis is done,
    /// which is before any backend runs.
    pub fn set_linker_lints(&self, linker_lints: Vec<LinkerLint>) {
        self.collected.lock().unwrap().link.linker_lints = linker_lints;
    }

    /// Records the file the crate's metadata goes to, so that it is left out of the outputs.
    pub fn set_metadata_file(&self, metadata_file: PathBuf) {
        self.collected.lock().unwrap().metadata_file = Some(metadata_file);
    }

    pub fn take(&self) -> Collected {
        std::mem::take(&mut self.collected.lock().unwrap())
    }
}

/// Whether an output kind is made of the crate's code: every kind but the three the front of the compiler writes.
fn needs_code(kind: &OutputType) -> bool {
    match kind {
        OutputType::Metadata | OutputType::DepInfo | OutputType::Mir => false,
        OutputType::Exe
        | OutputType::Object
        | OutputType::Assembly
        | OutputType::LlvmAssembly
        | OutputType::Bitcode
        | OutputType::ThinLinkBitcode => true,
    }
}

/// Creates the session's backend. Goes into the `make_codegen_backend` socket.
pub type MakeBackend = Box<dyn FnOnce(&BackendSession, Sink) -> Box<dyn CodegenBackend> + Send>;

/// The full backend: every codegen unit lowered to a `UnitIr` artifact by the lower crate.
pub fn lowering() -> MakeBackend {
    Box::new(|_, sink| Box::new(sabi_analyse_lower::LowerBackend::new(sink)))
}

impl sabi_analyse_lower::Deliver for Sink {
    fn unit(&self, unit: UnitIr) {
        self.push_unit(unit);
    }

    fn joined(&self, sess: &Session, crate_info: &CrateInfo) {
        self.set_link(sess, crate_info);
    }

    fn finish(&self, sess: &Session, crate_info: &CrateInfo, metadata: &EncodedMetadata) {
        self.set_metadata(metadata);
        self.set_link(sess, crate_info);
    }

    fn metadata_loader(&self) -> Box<MetadataLoaderDyn> {
        self.libraries.loader()
    }

    fn units_left_to_others(&self) -> bool {
        let mut collected = self.collected.lock().unwrap();
        let left = collected.lowering != Lowering::Backend;
        if left {
            collected.lowering = Lowering::Owed;
        }
        left
    }
}

/// A backend for runs that stop after analysis and metadata. It carries no lowering at all, so
/// it is also the smallest thing to bring up on a new host.
pub struct FrontOnly {
    sink: Sink,
}

impl FrontOnly {
    pub fn make() -> MakeBackend {
        Box::new(|_, sink| Box::new(FrontOnly { sink }))
    }
}

impl CodegenBackend for FrontOnly {
    fn name(&self) -> &'static str {
        "analyse-front-only"
    }

    fn target_cpu(&self, sess: &Session) -> String {
        sess.target.cpu.as_ref().to_owned()
    }

    fn metadata_loader(&self) -> Box<MetadataLoaderDyn> {
        self.sink.libraries.loader()
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        tcx.dcx().fatal("this backend stops after metadata; ask for `--emit=metadata`")
    }

    fn join_codegen(
        &self,
        _ongoing_codegen: Box<dyn Any>,
        _sess: &Session,
        _incr_comp_session: Option<&IncrCompSession>,
        _outputs: &OutputFilenames,
        _crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        unreachable!("`codegen_crate` never returns")
    }

    /// No linker and no archive: the metadata goes to the sink and nothing is started.
    fn link(
        &self,
        sess: &Session,
        _compiled_modules: CompiledModules,
        crate_info: CrateInfo,
        metadata: EncodedMetadata,
        _outputs: &OutputFilenames,
    ) {
        self.sink.set_metadata(&metadata);
        self.sink.set_link(sess, &crate_info);
    }
}
