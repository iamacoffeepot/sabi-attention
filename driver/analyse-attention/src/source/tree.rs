use std::collections::BTreeMap;
use std::path::{Component, Path};
use std::sync::Arc;

/// A map from tree path to file contents.
///
/// A tree path is relative, uses `/` between components, and has no `.` or `..` component.
/// The tree knows nothing about the host: it is the whole world of source files for one run.
#[derive(Clone, Debug, Default)]
pub struct SourceTree {
    files: BTreeMap<String, Arc<[u8]>>,
}

impl SourceTree {
    pub fn new() -> SourceTree {
        SourceTree::default()
    }

    /// Adds a file. Returns false, and adds nothing, when the path leaves the tree.
    pub fn insert(&mut self, path: &str, contents: impl Into<Arc<[u8]>>) -> bool {
        let Some(path) = normalize(Path::new(path)) else { return false };
        self.files.insert(path, contents.into());
        true
    }

    pub fn contains(&self, path: &Path) -> bool {
        normalize(path).is_some_and(|path| self.files.contains_key(&path))
    }

    pub fn get(&self, path: &Path) -> Option<&Arc<[u8]>> {
        self.files.get(&normalize(path)?)
    }

    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }
}

/// Turns a path the compiler asks for into a tree path.
///
/// The compiler joins relative paths onto the working directory, which is the tree's root `/`,
/// so a leading root is dropped. `.` is dropped and `..` steps up; a path that steps above the
/// root names nothing in the tree.
pub fn normalize(path: &Path) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for component in path.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::Normal(part) => parts.push(part.to_str()?),
            Component::Prefix(_) => return None,
        }
    }
    Some(parts.join("/"))
}
