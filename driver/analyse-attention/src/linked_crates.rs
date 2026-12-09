//! The Rust crates rustc hands the linker for a crate that is linked, as libraries of the input's set.
//!
//! Upstream walks the crate's dependency list while it builds a linker's command line and passes each crate's
//! library file, in that order (`rustc_codegen_ssa/src/back/link.rs`, `add_upstream_rust_crates`). Here nothing
//! is started: the same walk gives each file, and the file's name says which library of the input's `LibrarySet`
//! it is, because the program wrote every library of the set under a name of its own
//! (`crate::program::libraries`).
//!
//! The pipeline gives the link program the objects of these libraries and of no other. The set may hold more
//! than one crate links: both panic runtimes are in the standard library's set, and a program built to unwind
//! must not be linked against the one that aborts.

use std::path::PathBuf;

use rustc_codegen_ssa::CrateInfo;
use rustc_middle::middle::dependency_format::Linkage;
use rustc_session::Session;
use rustc_span::def_id::CrateNum;

use crate::native_libraries::linked_type;

/// The file of each Rust crate rustc would pass to the linker, in its order. Empty for a crate that is only
/// packed, or whose `--emit` has no kind that links (a check: upstream's dependency formats are then empty lists,
/// `rustc_metadata/src/dependency_format.rs`, `calculate_type`). A crate rustc does not link is not in it: a proc
/// macro, a crate only another crate's macros use.
pub fn files(sess: &Session, crate_info: &CrateInfo) -> Vec<PathBuf> {
    if !sess.opts.output_types.should_link() {
        return Vec::new();
    }
    let Some(crate_type) = linked_type(crate_info) else { return Vec::new() };
    let formats =
        crate_info.dependency_formats.get(&crate_type).expect("failed to find crate type in dependency format list");

    // Upstream links these two statically even where the dependency list says they ride in a dynamic library.
    let is_runtime = |cnum: CrateNum| crate_info.compiler_builtins == Some(cnum) || crate_info.profiler_runtime == Some(cnum);

    let mut files = Vec::new();
    for &cnum in &crate_info.used_crates {
        let source = &crate_info.used_crate_source[&cnum];
        let file = match formats[cnum] {
            Linkage::Static => source.rlib.as_ref(),
            Linkage::IncludedFromDylib | Linkage::NotLinked if is_runtime(cnum) => source.rlib.as_ref(),
            Linkage::IncludedFromDylib | Linkage::NotLinked => None,
            Linkage::Dynamic => source.dylib.as_ref(),
        };
        files.extend(file.cloned());
    }
    files
}

/// Each linked file as the position of its library in the input's set. `shown` holds the file name every library
/// of the set was written under, in the set's order.
///
/// # Panics
/// When rustc links a file that is no library of the set. The compiler is given a sysroot that holds nothing and
/// one search directory, so every crate it loads is one the program wrote there; anything else is a fault of the
/// attempt, never a result.
pub fn positions(shown: &[String], linked: &[PathBuf]) -> Vec<u32> {
    let position = |file: &PathBuf| {
        let name = file.file_name().and_then(|name| name.to_str());
        let found = shown.iter().position(|shown| Some(shown.as_str()) == name);
        let found = found.unwrap_or_else(|| panic!("rustc links {}, which is no library of the input's set", file.display()));
        u32::try_from(found).expect("a library set holds fewer than 2^32 libraries")
    };
    linked.iter().map(position).collect()
}
