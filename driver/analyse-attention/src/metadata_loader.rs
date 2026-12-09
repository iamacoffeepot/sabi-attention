//! rustc's `MetadataLoader`, answered from the run's store.
//!
//! `program::libraries` writes each library of the input's set as an empty placeholder file under the name the
//! crate locator looks for. When rustc loads one of those crates it asks the backend's loader for the file's
//! metadata, and this loader reads the `CrateMetadata` artifact the placeholder stands for: checked against its
//! digest, as every read of the store is, and handed over with the frame's tag sliced off, so the metadata is not
//! copied again in the guest. A library rustc never loads is never read, and one it asks for twice (the locator
//! asks again on some error paths, such as a crate that names a `std` the set does not hold) is read once.
//!
//! What rustc is given is the bytes it was given before: the payload of a `CrateMetadata` artifact, which upstream's
//! loader took from a one-member archive and, finding no object file in it, used whole
//! (`rustc_codegen_ssa/src/back/metadata.rs`, `search_for_section`).
//!
//! A store read that fails mid-compile is not a compile error: the loader panics with a [`StoreFault`], which
//! `crate::compile` turns back into the run's fault.
//!
//! A run may also start from a library-set snapshot ([`prepare`]): the metadata of a whole set read and checked
//! before any crate's input, in the first of two steps, and kept in the program's memory for the step that analyses
//! one crate. The loader serves a library from there when its digest is among those read, and from the store as
//! above when it is not, so the snapshot decides how early a library's bytes were read and checked, never which
//! bytes rustc is given.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
use rustc_data_structures::owned_slice::{OwnedSlice, slice_owned};
use rustc_metadata::creader::{MetadataLoader, MetadataLoaderDyn};
use rustc_target::spec::Target;
use sabi_contracts::{CrateMetadata, DecodeError, Digest, Kind, LibrarySet, Ref, TAG_BYTES, tag_of, unframe};
use sabi_program::{ProgramError, Run};

/// The panic payload of a store read that failed inside the compiler.
pub struct StoreFault(pub ProgramError);

/// The placeholders' metadata and the store it is read from.
#[derive(Clone)]
pub struct StoreLibraries {
    run: Run,
    /// The artifact each placeholder stands for, by the placeholder's file name, which is unique in the set.
    metadata: Arc<BTreeMap<String, Ref<CrateMetadata>>>,
    /// What each placeholder's read gave, by file name, so that a second ask is not read and hashed again.
    read: Arc<Mutex<BTreeMap<String, OwnedSlice>>>,
}

impl StoreLibraries {
    #[must_use]
    pub fn new(run: &Run, metadata: BTreeMap<String, Ref<CrateMetadata>>) -> Self {
        Self { run: run.clone(), metadata: Arc::new(metadata), read: Arc::default() }
    }

    /// The loader to put in the backend's `metadata_loader` socket.
    #[must_use]
    pub fn loader(&self) -> Box<MetadataLoaderDyn> {
        Box::new(self.clone())
    }
}

impl MetadataLoader for StoreLibraries {
    fn get_rlib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        let Some(reference) = self.metadata.get(name) else {
            return DefaultMetadataLoader.get_rlib_metadata(target, path);
        };
        if let Some(read) = self.read.lock().unwrap().get(name) {
            return Ok(read.clone());
        }
        if let Some(framed) = PREPARED.get().and_then(|prepared| prepared.get(&reference.digest())) {
            let read = slice_owned(framed.as_slice(), |bytes| &bytes[TAG_BYTES..]);
            self.read.lock().unwrap().insert(name.to_owned(), read.clone());
            return Ok(read);
        }
        let framed = match self.run.read_framed(reference.digest()) {
            Ok(framed) => framed,
            Err(error) => std::panic::panic_any(StoreFault(error)),
        };
        if let Err(error) = of_kind(&framed) {
            let path = PathBuf::from(format!("store/{}", reference.digest()));
            std::panic::panic_any(StoreFault(ProgramError::Decode(path, error)));
        }
        // A leaf kind's payload is the bytes after the tag, to the end (`contracts`, `kinds/leaf.rs`).
        let read = slice_owned(framed, |bytes| &bytes[TAG_BYTES..]);
        self.read.lock().unwrap().insert(name.to_owned(), read.clone());
        Ok(read)
    }

    fn get_dylib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        DefaultMetadataLoader.get_dylib_metadata(target, path)
    }
}

/// The framed metadata of a library set, by digest, as [`prepare`] read and checked it: never changed once set.
static PREPARED: OnceLock<BTreeMap<Digest, Vec<u8>>> = OnceLock::new();

/// Why [`prepare`] kept nothing.
#[derive(Debug)]
pub enum PrepareFault {
    /// A library's metadata could not be read, or is not crate metadata.
    Program(ProgramError),
    /// The program already prepared a set: a second would change what the first step's state means.
    Twice,
}

/// Reads and checks the metadata of every library of `set`, as the loader would when rustc asks for it, and keeps
/// it for the rest of the program's life. It is the first step of a run from a snapshot: it reads nothing of a
/// crate, so the state it leaves is the same for every crate analysed against the set. Returns the number of
/// libraries read.
///
/// # Errors
///
/// [`PrepareFault::Program`] for a read that fails or an artifact that is not crate metadata, and
/// [`PrepareFault::Twice`] when a set was already prepared.
pub fn prepare(run: &Run, set: &LibrarySet) -> Result<usize, PrepareFault> {
    if PREPARED.get().is_some() {
        return Err(PrepareFault::Twice);
    }
    let mut prepared = BTreeMap::new();
    for library in &set.libraries {
        let digest = library.metadata.digest();
        let framed = run.read_framed(digest).map_err(PrepareFault::Program)?;
        if let Err(error) = of_kind(&framed) {
            let path = PathBuf::from(format!("store/{digest}"));
            return Err(PrepareFault::Program(ProgramError::Decode(path, error)));
        }
        prepared.insert(digest, framed);
    }
    let count = prepared.len();
    PREPARED.set(prepared).map_err(|_| PrepareFault::Twice)?;
    Ok(count)
}

/// Whether the framed bytes are a `CrateMetadata` artifact, the one check `Run::read` makes beyond the digest.
fn of_kind(framed: &[u8]) -> Result<(), DecodeError> {
    if tag_of(framed)? == CrateMetadata::TAG {
        return Ok(());
    }
    unframe::<CrateMetadata>(framed).map(drop)
}
