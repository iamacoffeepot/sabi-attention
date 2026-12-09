//! Packs a source directory and an options file into a run directory: `in/input`, `store/` and an empty `out/`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use sabi_contracts::{
    AnalyseInput, AnalyseOutcome, AnalyseResult, Blob, CrateMetadata, Digest, Kind, Library, LibraryCode, LibrarySet, Ref,
    SourceTree, frame, unframe,
};

use crate::{Failure, Flags, options_file};

/// Writes an artifact into the run directory's store and answers its reference.
fn store<K: Kind>(run: &Path, value: &K) -> Result<Ref<K>, Failure> {
    let framed = frame(value).map_err(|error| error.to_string())?;
    let digest = Digest::of(&framed);
    let name = digest.to_string();
    let directory = run.join("store").join(&name[..2]);
    fs::create_dir_all(&directory)?;
    fs::write(directory.join(&name), &framed)?;
    Ok(Ref::new(digest))
}

/// Every file under `directory` whose path relative to it begins with `include`, as tree path and contents.
fn read_tree(directory: &Path, include: &str) -> Result<Vec<(String, Vec<u8>)>, Failure> {
    let mut files = Vec::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(current) = pending.pop() {
        for entry in fs::read_dir(&current)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let relative = path.strip_prefix(directory)?.to_str().ok_or("a path is not UTF-8")?.to_owned();
            if relative.starts_with(include) {
                files.push((relative, fs::read(&path)?));
            }
        }
    }
    Ok(files)
}

/// Copies one artifact of a shared store into the run directory's store, as the bytes it is, and answers them.
fn copy_framed(run: &Path, shared: &Path, digest: Digest) -> Result<Vec<u8>, Failure> {
    let name = digest.to_string();
    let path = shared.join(&name[..2]).join(&name);
    let framed = fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let directory = run.join("store").join(&name[..2]);
    fs::create_dir_all(&directory)?;
    fs::write(directory.join(&name), &framed)?;
    Ok(framed)
}

/// Puts one artifact of a shared store into the run directory's store without reading it: a second name for the
/// same file where the file system allows one, a copy where it does not.
fn link_framed(run: &Path, shared: &Path, digest: Digest) -> Result<(), Failure> {
    let name = digest.to_string();
    let from = shared.join(&name[..2]).join(&name);
    let directory = run.join("store").join(&name[..2]);
    fs::create_dir_all(&directory)?;

    let to = directory.join(&name);
    if to.exists() {
        return Ok(());
    }
    if fs::hard_link(&from, &to).is_err() {
        fs::copy(&from, &to).map_err(|error| format!("{}: {error}", from.display()))?;
    }
    Ok(())
}

/// The libraries of a `LibrarySet` artifact in a shared store, named by `--store <dir> --library-set <digest>`.
/// The set's libraries are taken as they are. Each one's metadata artifact is copied into the run's store, and so
/// is its source tree, whose files are linked, not read: there are thousands, and a run quotes from a few. The
/// libraries' code stays behind: analyse never reads it.
fn stored_libraries(run: &Path, shared: &Path, digest: &str) -> Result<Vec<Library>, Failure> {
    let digest = Digest::from_hex(digest).ok_or_else(|| format!("`{digest}` is not a digest"))?;
    let set: LibrarySet = unframe(&copy_framed(run, shared, digest)?).map_err(|error| error.to_string())?;

    // The standard library's crates share one tree.
    let mut source_trees = BTreeSet::new();
    for library in &set.libraries {
        copy_framed(run, shared, library.metadata.digest())?;

        let Some(tree) = library.source else { continue };
        if !source_trees.insert(tree.digest()) {
            continue;
        }
        let tree: SourceTree = unframe(&copy_framed(run, shared, tree.digest())?).map_err(|error| error.to_string())?;
        for file in tree.files.values() {
            link_framed(run, shared, file.digest())?;
        }
    }
    Ok(set.libraries)
}

/// The libraries named by `--libraries <name>=<run directory>,...`: each is a crate this binary compiled
/// earlier, taken from that run's result. Its metadata artifact is copied into the new run's store. The code is
/// left empty: objects come from the emit program, and analyse never reads them.
fn earlier_libraries(run: &Path, spec: &str) -> Result<Vec<Library>, Failure> {
    let mut libraries = Vec::new();
    for entry in spec.split(',').filter(|entry| !entry.is_empty()) {
        let (name, earlier) = entry.split_once('=').ok_or_else(|| format!("a library is <name>=<run directory>, not `{entry}`"))?;
        let earlier = Path::new(earlier);
        let result: AnalyseResult = unframe(&fs::read(earlier.join("out/result"))?).map_err(|error| error.to_string())?;
        let AnalyseOutcome::Compiled { metadata, .. } = result.outcome else {
            return Err(format!("library `{name}` did not compile").into());
        };
        let framed = fs::read(earlier.join("out/staged").join(metadata.digest().to_string()))?;
        let metadata = store(run, &unframe::<CrateMetadata>(&framed).map_err(|error| error.to_string())?)?;
        libraries.push(Library {
            crate_name: name.to_owned(),
            extern_name: Some(name.to_owned()),
            metadata,
            code: LibraryCode::Objects { objects: Vec::new() },
            source: None,
        });
    }
    Ok(libraries)
}

/// The input's `LibrarySet`: the stored set's libraries and the earlier runs', in the order the contract asks.
fn library_set(run: &Path, flags: &Flags) -> Result<LibrarySet, Failure> {
    let mut libraries = match flags.optional("library-set") {
        Some(digest) => stored_libraries(run, Path::new(flags.required("store")?), digest)?,
        None => Vec::new(),
    };
    libraries.extend(earlier_libraries(run, flags.optional("libraries").unwrap_or(""))?);
    libraries.sort_by_key(|library| (library.crate_name.clone().into_bytes(), library.metadata.digest().to_string()));
    Ok(LibrarySet { libraries })
}

pub fn pack(flags: &Flags) -> Result<(), Failure> {
    let run = flags.directory("run")?;
    let tree_directory = flags.directory("tree")?;
    let include = flags.optional("include").unwrap_or("");
    let options = options_file::parse(&fs::read_to_string(flags.required("options")?)?)?;

    fs::create_dir_all(run.join("in"))?;
    fs::create_dir_all(run.join("out/staged"))?;

    let mut tree = SourceTree::default();
    for (path, contents) in read_tree(&tree_directory, include)? {
        tree.files.insert(path, store(&run, &Blob(contents))?);
    }

    let input = AnalyseInput {
        source: store(&run, &tree)?,
        root: flags.required("root")?.to_owned(),
        options: store(&run, &options)?,
        libraries: store(&run, &library_set(&run, flags)?)?,
    };
    let framed = frame(&input).map_err(|error| error.to_string())?;
    fs::write(run.join("in/input"), &framed)?;

    println!("packed input={} files={}", Digest::of(&framed), tree.files.len());
    Ok(())
}
