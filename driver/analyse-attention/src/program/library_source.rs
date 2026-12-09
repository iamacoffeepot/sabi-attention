//! Lists the source files the input's libraries came with, for the loader to serve when a diagnostic quotes one.

use std::collections::BTreeSet;

use sabi_contracts::LibrarySet;
use sabi_program::Run;

use crate::program::Fault;
use crate::source::LibrarySource;

/// The files of every library's `source` tree, each to be read from the run's store when first asked for.
///
/// The trees are read here; the files are not. A file the store then does not hold is a broken input, found in
/// the middle of the compile: the read panics, which ends the run as a fault and never as a result that quietly
/// quotes less.
pub fn list(run: &Run, set: &LibrarySet) -> Result<LibrarySource, Fault> {
    let store = run.clone();
    let mut source = LibrarySource::new(Box::new(move |file| match store.read(file) {
        Ok(blob) => blob.0.into(),
        Err(error) => panic!("a library source file of the input cannot be read: {error}"),
    }));

    // The libraries of one build usually share one tree (the standard library's crates do), so each is read once.
    let mut read = BTreeSet::new();
    for tree in set.libraries.iter().filter_map(|library| library.source) {
        if !read.insert(tree.digest()) {
            continue;
        }
        for (path, file) in &run.read(tree)?.files {
            source.insert(path, *file);
        }
    }
    Ok(source)
}
