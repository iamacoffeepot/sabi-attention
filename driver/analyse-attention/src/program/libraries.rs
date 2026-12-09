//! Shows the compiler the libraries of the input's `LibrarySet`.
//!
//! rustc's crate locator reads the file system and looks for files named `lib<crate>*.rlib`; it has no socket that
//! could be pointed at a store. So each library gets an empty file in the run's scratch directory under the name the
//! locator looks for, and the backend's metadata loader (`crate::metadata_loader`) answers rustc's read of that
//! file from the store, when and only when rustc loads the crate. A library the crate never loads is neither read
//! nor checked here; the runner checked every file of the input's closure before the run began.
//!
//! The library's code is not in the file. Nothing in this program reads it: lowering stops at Cranelift IR, and
//! the objects go from the `LibrarySet` to the link program.
//!
//! A proc macro library is shown as the locator expects one, a dynamic library of the proc macro target, again
//! holding only metadata. Its code is a macro program, named in a second file beside the first; team macro's
//! relay, which fills the compiler's proc macro loading hole, is handed the first path and reads the second.
//!
//! A library with its metadata alone (`LibraryCode::Metadata`, a crate checked with `--emit=metadata`) is shown as
//! native rustc's `.rmeta` file of it, `lib<crate>-<digest>.rmeta`, holding the metadata. The locator reads such a
//! file itself rather than through the backend's loader (`rustc_metadata/src/locator.rs`,
//! `get_rmeta_metadata_section`), so the metadata is read from the store and checked when the file is written. The
//! locator then records the crate's source as an `.rmeta` and no `.rlib`, so rustc decides what native rustc
//! decides: a check of a crate that uses it passes, and a crate that would link it is refused with rustc's own
//! error ("crate `<name>` required to be available in rlib format, but was not found in this form",
//! `rustc_metadata/src/dependency_format.rs`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use sabi_contracts::{LibraryCode, LibrarySet};
use sabi_program::Run;

use crate::metadata_loader::StoreLibraries;
use crate::program::Fault;

/// The locator takes a proc macro crate only from a file named as a dynamic library of the proc macro target is
/// named, which for a WASM target is `<name>.wasm` (`rustc_metadata/src/locator.rs`, `find_commandline_library`).
const PROC_MACRO_SUFFIX: &str = ".wasm";

/// Appended to a proc macro library's file name: the file that holds the digest of its macro program
/// (`programs/macro/hosted/src/loader.rs`).
const PROGRAM_NAME_SUFFIX: &str = ".macro-program";

/// The libraries as the compiler was shown them.
pub struct Shown {
    /// The options that make the locator find them: one `--extern` per direct dependency, one search directory.
    pub arguments: Vec<String>,
    /// The file name each library of the set was written under, in the set's order. The compiler names a crate
    /// it links by its file, and this says which library of the set that is (`crate::linked_crates`).
    pub file_names: Vec<String>,
    /// Where the metadata of each `.rlib` placeholder is read from, for the metadata loader.
    pub libraries: StoreLibraries,
}

/// Writes every library of the set into `<scratch>/libraries`.
pub fn show(run: &Run, set: &LibrarySet, scratch: &Path) -> Result<Shown, Fault> {
    let mut placeholders = BTreeMap::new();
    let mut shown = Shown { arguments: Vec::new(), file_names: Vec::new(), libraries: StoreLibraries::new(run, BTreeMap::new()) };
    if set.libraries.is_empty() {
        return Ok(shown);
    }

    let directory = scratch.join("libraries");
    let scratch_fault = |error| Fault::Scratch(directory.clone(), error);
    fs::create_dir(&directory).map_err(scratch_fault)?;

    for library in &set.libraries {
        // The digest keeps two versions of one crate apart, as the hash in a file name does for cargo.
        let digest = library.metadata.digest().to_string();
        let file_name = match &library.code {
            LibraryCode::Objects { .. } => format!("lib{}-{}.rlib", library.crate_name, &digest[..16]),
            LibraryCode::ProcMacro { .. } => format!("{}-{}{PROC_MACRO_SUFFIX}", library.crate_name, &digest[..16]),
            LibraryCode::Metadata {} => format!("lib{}-{}.rmeta", library.crate_name, &digest[..16]),
        };
        let file = directory.join(&file_name);

        match &library.code {
            LibraryCode::Objects { .. } => {
                // Empty: the locator only lists names, and the bytes come through the metadata loader.
                fs::write(&file, b"").map_err(scratch_fault)?;
                placeholders.insert(file_name.clone(), library.metadata);
            }
            LibraryCode::ProcMacro { program } => {
                // A proc macro library keeps its file: upstream's loader reads it as a dynamic library's section,
                // and the macro relay reads the program's digest beside it. They are few and small.
                let metadata = run.read(library.metadata)?.0;
                fs::write(&file, dynamic_library_section(&metadata)).map_err(scratch_fault)?;

                // Team macro's relay is given this path by the loader and reads the program's digest beside it.
                let mut named = file.clone().into_os_string();
                named.push(PROGRAM_NAME_SUFFIX);
                fs::write(named, program.digest().to_string()).map_err(scratch_fault)?;
            }
            LibraryCode::Metadata {} => {
                // The metadata itself: an `.rmeta` file is the crate's metadata, header first, and nothing else.
                let metadata = run.read(library.metadata)?.0;
                fs::write(&file, metadata).map_err(scratch_fault)?;
            }
        }
        shown.file_names.push(file_name);

        if let Some(extern_name) = &library.extern_name {
            shown.arguments.extend(["--extern".to_owned(), format!("{extern_name}={}", file.display())]);
        }
    }

    // Libraries that are only reached through another one are found by searching.
    shown.arguments.extend(["-L".to_owned(), directory.display().to_string()]);
    shown.libraries = StoreLibraries::new(run, placeholders);
    Ok(shown)
}

/// What the loader reads as a dynamic library's `.rustc` section: the metadata header, the length of the metadata
/// as 8 little-endian bytes, and the metadata (`rustc_metadata/src/locator.rs`, `get_metadata_section`). A file that
/// is not an object file is taken to be that section itself (`rustc_codegen_ssa/src/back/metadata.rs`,
/// `search_for_section`), so no module is written around it.
fn dynamic_library_section(metadata: &[u8]) -> Vec<u8> {
    let header_bytes = metadata.len().min(rustc_metadata::METADATA_HEADER.len());
    let mut out = metadata[..header_bytes].to_vec();
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    out.extend_from_slice(metadata);
    out
}
