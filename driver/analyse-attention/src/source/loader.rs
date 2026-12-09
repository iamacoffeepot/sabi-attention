use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustc_span::source_map::FileLoader;

use super::{LibrarySource, SourceTree};

/// Serves the compiler's file reads from a [`SourceTree`] and, for text quoted out of a library, from a
/// [`LibrarySource`].
///
/// This is the `file_loader` socket of `rustc_interface::interface::Config`. Every path the
/// parser, `include_str!`, `include_bytes!` and `#[path]` resolution ask for comes through here,
/// so no source read reaches the host.
///
/// A library's file is asked for by the virtual path its metadata records: for a file that came from another
/// crate and has no local path, upstream reads the recorded path itself and keeps the text only when it matches
/// the hash in the metadata (`rustc_span/src/source_map.rs`, `ensure_source_file_source_present`). So serving
/// that path is all it takes for a diagnostic to quote library text, and the path it prints stays the virtual
/// one. A library file does not exist as far as module resolution is concerned: `file_exists` answers for the
/// crate's own tree only.
pub struct TreeLoader {
    tree: Arc<SourceTree>,
    libraries: LibrarySource,
}

impl TreeLoader {
    pub fn new(tree: Arc<SourceTree>, libraries: LibrarySource) -> TreeLoader {
        TreeLoader { tree, libraries }
    }

    fn bytes(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        if let Some(own) = self.tree.get(path) {
            return Ok(own.clone());
        }
        self.libraries.get(path).ok_or_else(not_found)
    }
}

/// The error text native rustc prints on Linux for a missing file. The text is fixed here so a
/// diagnostic that quotes it reads the same whatever host or sandbox runs the program.
fn not_found() -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, "No such file or directory (os error 2)")
}

/// The error text `std` gives when a file read as text is not UTF-8.
fn not_utf8() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "stream did not contain valid UTF-8")
}

impl FileLoader for TreeLoader {
    fn file_exists(&self, path: &Path) -> bool {
        self.tree.contains(path)
    }

    fn read_file(&self, path: &Path) -> io::Result<String> {
        let bytes = self.bytes(path)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| not_utf8())?;
        Ok(text.to_owned())
    }

    fn read_binary_file(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        self.bytes(path)
    }

    fn current_directory(&self) -> io::Result<PathBuf> {
        Ok(PathBuf::from("/"))
    }
}
