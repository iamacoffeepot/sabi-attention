//! The request's source tree, held in memory, the source of its libraries, and the loader that serves both to
//! the compiler.

mod library;
mod loader;
mod tree;

pub use library::{LibrarySource, ReadBlob};
pub use loader::TreeLoader;
pub use tree::{SourceTree, normalize};
