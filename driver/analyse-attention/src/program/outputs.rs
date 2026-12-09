//! The files the compiler left in its output directory: `AnalyseResult.outputs` (contracts/README.md, "Output
//! files").
//!
//! The compiler is given no output directory, as native rustc started in a crate's directory with no `--out-dir`
//! and no `-o`, so it names each file by its path alone (`demo.d`, `mir_dump/demo.add.0.nll.0.mir`) in
//! `dep-info` and in `artifact` items. What makes those relative names land in the run's scratch space is the
//! working directory: `compile` enters this directory once the session is made (`crate::compile`, `Settings`).

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// The output directory's name below the run's scratch directory. The scratch directory also holds the
/// libraries shown to the locator and the two stream files, which are not outputs.
pub const DIRECTORY: &str = "outputs";

/// One file the compiler wrote: its path below the output directory, `/` between parts, and its bytes.
pub struct Written {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Every file under `directory`, sorted by the bytes of its name, less the crate's own metadata file (rule 3:
/// `lib<crate>.rmeta` under `--emit metadata` is `Compiled.metadata`, its one copy). The tree is walked with a
/// work list.
pub fn gather(directory: &Path, metadata_file: Option<&Path>) -> io::Result<Vec<Written>> {
    let mut found = Vec::new();
    let mut pending = vec![PathBuf::new()];
    while let Some(relative) = pending.pop() {
        for entry in fs::read_dir(directory.join(&relative))? {
            let entry = entry?;
            let path = relative.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                pending.push(path);
                continue;
            }
            let is_metadata = metadata_file == Some(path.as_path());
            if is_metadata {
                continue;
            }
            let bytes = fs::read(directory.join(&path))?;
            found.push(Written { name: name_of(&path)?, bytes });
        }
    }
    found.sort_by(|first, second| first.name.as_bytes().cmp(second.name.as_bytes()));
    Ok(found)
}

/// A relative path as an output's name. A part that is not UTF-8 has no name in the contract.
fn name_of(path: &Path) -> io::Result<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        let Component::Normal(part) = component else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("an output path `{}` is not plain", path.display())));
        };
        let part = part.to_str().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("an output name `{}` is not UTF-8", path.display())))?;
        parts.push(part);
    }
    Ok(parts.join("/"))
}
