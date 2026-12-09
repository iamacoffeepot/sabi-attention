use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use sabi_contracts::{Blob, Ref};

use super::normalize;

/// Reads one library source file out of the store.
pub type ReadBlob = Box<dyn Fn(Ref<Blob>) -> Arc<[u8]> + Send + Sync>;

/// The source text of the request's libraries, for diagnostics that quote it.
///
/// A file is named by the library's virtual path without the leading `/` (`rustc/<commit>/library/core/src/...`
/// for the standard library), which is the path its metadata records and the path a diagnostic prints. Only the
/// list is held; a file is read when the compiler first asks for it, which for most runs is never.
pub struct LibrarySource {
    files: BTreeMap<String, Ref<Blob>>,
    read: ReadBlob,
}

impl LibrarySource {
    pub fn new(read: ReadBlob) -> LibrarySource {
        LibrarySource { files: BTreeMap::new(), read }
    }

    /// Adds a file. A path that an earlier library already gave keeps the earlier file.
    pub fn insert(&mut self, path: &str, contents: Ref<Blob>) {
        self.files.entry(path.to_owned()).or_insert(contents);
    }

    /// The contents of the file the compiler names `path`, or `None` when no library gave it.
    pub fn get(&self, path: &Path) -> Option<Arc<[u8]>> {
        let contents = self.files.get(&normalize(path)?)?;
        Some((self.read)(*contents))
    }
}
