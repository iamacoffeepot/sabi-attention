//! The native libraries a crate names, as data for the pipeline and the link program.
//!
//! Upstream walks the crate's own `#[link]` and `-l` directives and those in its libraries' metadata while it
//! builds a linker's command line, and writes each as a `-l` argument. Here nothing is started: the same walk,
//! in the same order, gives the names, and the pipeline finds what each stands for.
//!
//! Two lists, by what becomes of the crate (`contracts/README.md`, `LinkDirectives.native_libraries`):
//!
//! - a crate that is linked (any crate type but `rlib` and `staticlib`): what rustc would name to the linker,
//!   in its order. First the crate's own; then, crate by crate, the `static` libraries of the Rust libraries
//!   linked statically that do not already ride inside the library; then, crate by crate, the others;
//! - a crate that is packed: the crate's own. Upstream looks for each bundled `static` one while it writes the
//!   `.rlib` and fails when it is not found; the pipeline does that when it packs, because only it is given the
//!   libraries a build may name.
//!
//! A directive whose `cfg` does not hold is in neither.

use sabi_contracts::NamedNativeLibrary;
use rustc_attr_parsing::eval_config_entry;
use rustc_codegen_ssa::{CrateInfo, NativeLib};
use rustc_middle::middle::dependency_format::Linkage;
use rustc_session::Session;
use rustc_span::def_id::CrateNum;
use rustc_structures::{CrateType, NativeLibKind};

/// What the crate's directives come to.
#[derive(Default)]
pub struct Named {
    /// The libraries, in rustc's order.
    pub libraries: Vec<NamedNativeLibrary>,
    /// Each directive of kind `link-arg` that rustc would pass to the linker, in its order. They are arguments,
    /// not libraries, and travel with the `-C link-arg` ones.
    pub link_args: Vec<String>,
}

pub fn named(sess: &Session, crate_info: &CrateInfo) -> Named {
    match linked_type(crate_info) {
        Some(crate_type) => for_link(sess, crate_info, crate_type),
        None => own(sess, crate_info),
    }
}

/// The crate type the crate is linked as, when it is: the first of its types that upstream starts a linker for,
/// which is every type but `rlib` and `staticlib`.
pub fn linked_type(crate_info: &CrateInfo) -> Option<CrateType> {
    let is_linked = |crate_type: &CrateType| !matches!(crate_type, CrateType::Rlib | CrateType::StaticLib);
    crate_info.crate_types.iter().copied().find(is_linked)
}

/// Whether the directive's `cfg` holds, or it has none.
fn is_relevant(sess: &Session, library: &NativeLib) -> bool {
    library.cfg.as_ref().is_none_or(|cfg| eval_config_entry(sess, cfg).as_bool())
}

/// The crate's own directives, for a crate that is packed. The kinds that never name a library file
/// (`raw-dylib`, `link-arg`, a `wasm_import_module`) stay in the crate's metadata and are not listed.
fn own(sess: &Session, crate_info: &CrateInfo) -> Named {
    let relevant = crate_info.used_libraries.iter().filter(|library| is_relevant(sess, library));
    Named { libraries: relevant.filter_map(describe).collect(), link_args: Vec::new() }
}

/// Which of a crate's directives one pass over them takes; upstream makes three kinds of pass.
#[derive(Clone, Copy)]
struct Pass {
    /// The crate being compiled: its `static` libraries are named whether bundled or not, since no library
    /// holds them yet.
    local: bool,
    link_static: bool,
    link_dynamic: bool,
}

struct Walk<'a> {
    sess: &'a Session,
    /// Whether a library given without a kind is linked as a static one. Upstream decides it from the kind of
    /// output: only a statically linked executable on a target whose static C runtime rules out dynamic
    /// libraries.
    unspecified_is_static: bool,
    named: Named,
}

impl Walk<'_> {
    fn pass(&mut self, libraries: &[NativeLib], pass: Pass) {
        let mut last = None;
        for library in libraries.iter().filter(|library| is_relevant(self.sess, library)) {
            // A directive equal to the one before it is named once.
            let this = (library.name, library.kind, library.verbatim);
            if last == Some(this) {
                continue;
            }
            last = Some(this);

            let is_named = match library.kind {
                NativeLibKind::Static { bundle, .. } => {
                    let rides_in_its_library = bundle.unwrap_or(true) && !pass.local;
                    pass.link_static && !rides_in_its_library
                }
                NativeLibKind::Dylib { .. } | NativeLibKind::Framework { .. } => pass.link_dynamic,
                NativeLibKind::Unspecified if self.unspecified_is_static => pass.link_static,
                NativeLibKind::Unspecified => pass.link_dynamic,
                NativeLibKind::LinkArg => {
                    if pass.link_static {
                        self.named.link_args.push(library.name.to_string());
                    }
                    false
                }
                NativeLibKind::RawDylib { .. } | NativeLibKind::WasmImportModule => false,
            };
            if is_named {
                self.named.libraries.extend(describe(library));
            }
        }
    }
}

fn for_link(sess: &Session, crate_info: &CrateInfo, crate_type: CrateType) -> Named {
    // `-Z link-native-libraries=no`: whoever links supplies the libraries itself.
    if !sess.opts.unstable_opts.link_native_libraries {
        return Named::default();
    }
    // `--emit` with no kind that links (`metadata`, `dep-info`: a check): upstream starts no linker and its
    // dependency formats are empty lists (`rustc_metadata/src/dependency_format.rs`, `calculate_type`), so
    // there is nothing to walk and nothing is named.
    if !sess.opts.output_types.should_link() {
        return Named::default();
    }

    let is_static_executable =
        crate_type == CrateType::Executable && !sess.is_wasi_reactor() && sess.crt_static(Some(crate_type));
    let unspecified_is_static = is_static_executable && !sess.target.crt_static_allows_dylibs;
    let mut walk = Walk { sess, unspecified_is_static, named: Named::default() };

    walk.pass(&crate_info.used_libraries, Pass { local: true, link_static: true, link_dynamic: true });

    let formats =
        crate_info.dependency_formats.get(&crate_type).expect("failed to find crate type in dependency format list");
    let is_runtime = |cnum: CrateNum| crate_info.compiler_builtins == Some(cnum) || crate_info.profiler_runtime == Some(cnum);
    for &cnum in &crate_info.used_crates {
        let link_static = match formats[cnum] {
            Linkage::Static => true,
            Linkage::IncludedFromDylib | Linkage::NotLinked => is_runtime(cnum),
            Linkage::Dynamic => false,
        };
        walk.pass(&crate_info.native_libraries[&cnum], Pass { local: false, link_static, link_dynamic: false });
    }
    for &cnum in &crate_info.used_crates {
        walk.pass(&crate_info.native_libraries[&cnum], Pass { local: false, link_static: false, link_dynamic: true });
    }
    walk.named
}

/// The directive in rustc's words, or nothing for a kind that names no library file.
///
/// The modifiers come back in a fixed order (`bundle`, `whole-archive`, `export-symbols`, `as-needed`,
/// `verbatim`), not the order they were written in, which the compiler does not keep; and `-verbatim`, the
/// default, is not told from no `verbatim` at all.
fn describe(library: &NativeLib) -> Option<NamedNativeLibrary> {
    let mut modifiers = Vec::new();
    let mut modifier = |name: &str, given: Option<bool>| {
        if let Some(on) = given {
            let sign = if on { '+' } else { '-' };
            modifiers.push(format!("{sign}{name}"));
        }
    };
    let kind = match library.kind {
        NativeLibKind::Static { bundle, whole_archive, export_symbols } => {
            modifier("bundle", bundle);
            modifier("whole-archive", whole_archive);
            modifier("export-symbols", export_symbols);
            Some("static")
        }
        NativeLibKind::Dylib { as_needed } => {
            modifier("as-needed", as_needed);
            Some("dylib")
        }
        NativeLibKind::Framework { as_needed } => {
            modifier("as-needed", as_needed);
            Some("framework")
        }
        NativeLibKind::Unspecified => None,
        NativeLibKind::RawDylib { .. } | NativeLibKind::LinkArg | NativeLibKind::WasmImportModule => return None,
    };
    modifier("verbatim", library.verbatim.then_some(true));
    Some(NamedNativeLibrary { name: library.name.to_string(), kind: kind.map(str::to_owned), modifiers })
}
