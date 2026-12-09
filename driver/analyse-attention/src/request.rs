use std::path::PathBuf;

use crate::metadata_loader::StoreLibraries;
use crate::source::{LibrarySource, SourceTree};

/// One compilation: a pure function's whole input.
pub struct Request {
    /// Every source file the crate may read.
    pub source: SourceTree,
    /// The source text of the libraries, which the compiler reads only to quote it in a diagnostic.
    pub library_source: LibrarySource,
    /// Tree path of the crate root, such as `src/lib.rs`.
    pub root: String,
    /// Compiler options in rustc's own command-line syntax, without the input file and without
    /// output locations. Every option native rustc accepts is parsed by the same upstream code.
    pub arguments: Vec<String>,
    /// The file name each library the arguments name or let the compiler find was written under, in the order
    /// of the input's set. A result names a linked library by its position in this list.
    pub library_file_names: Vec<String>,
    /// Where the compiler's metadata loader reads each library the compiler loads, by the file name it was shown.
    pub libraries: StoreLibraries,
    /// The compiler's output directory, empty and inside the run's scratch space. It becomes the working
    /// directory once the session is made, so outputs are named as native rustc names them in the directory it
    /// was started in; nothing in a result names the directory itself.
    pub output_directory: PathBuf,
}
