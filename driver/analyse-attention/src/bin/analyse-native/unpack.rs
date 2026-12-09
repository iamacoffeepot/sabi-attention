//! Unpacks a run directory's result into loose files a person or a script can read.
//!
//! ```text
//! status              `compiled`, `errors` or `stopped`
//! diagnostics.json    the diagnostics, one JSON object per line
//! crate.rmeta         the crate metadata, when the crate type has any
//! <unit>.unit-ir      each unit, as the framed artifact
//! exported-symbols    one symbol per line
//! link-args           one argument for the linker per line
//! native-libraries    one named native library per line, spelt as after `-l`: `[<kind>[:<modifiers>]=]<name>`
//! crate-types         one resolved crate type per line
//! linker-lints        for each lint rustc reports a linker's output under, `<name> <level>` and then one line
//!                     `note <JSON object>` for each note a diagnostic of it carries
//! linked-libraries    the crate name of each library of the input's set that rustc hands the linker, in its order
//! standard-output     what the compiler wrote to standard output, as bytes
//! standard-error      what it wrote to standard error that is not a diagnostic, as bytes
//! outputs/<name>      each file the compiler left in its output directory, under its name (the directory is
//!                     there, empty, when it left none)
//! ```

use std::fs;
use std::path::Path;

use sabi_contracts::{
    AnalyseInput, AnalyseOutcome, AnalyseResult, Blob, CrateMetadata, Diagnostics, Kind, LibrarySet, LinkerLint, LintLevel,
    NamedNativeLibrary, Ref, UnitIr, frame, unframe,
};

use crate::{Failure, Flags};

fn staged<K: Kind>(run: &Path, reference: Ref<K>) -> Result<K, Failure> {
    let path = run.join("out/staged").join(reference.digest().to_string());
    let framed = fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(unframe(&framed).map_err(|error| format!("{}: {error}", path.display()))?)
}

/// The crate name of each linked library, one per line. A result names a library by its position in the set the
/// crate was analysed against, which is the input's; an index the set does not have is a failure.
fn linked_library_lines(run: &Path, linked: &[u32]) -> Result<String, Failure> {
    let input_path = run.join("in/input");
    let framed = fs::read(&input_path).map_err(|error| format!("{}: {error}", input_path.display()))?;
    let input: AnalyseInput = unframe(&framed).map_err(|error| format!("{}: {error}", input_path.display()))?;
    let set_name = input.libraries.digest().to_string();
    let set_path = run.join("store").join(&set_name[..2]).join(&set_name);
    let framed = fs::read(&set_path).map_err(|error| format!("{}: {error}", set_path.display()))?;
    let set: LibrarySet = unframe(&framed).map_err(|error| format!("{}: {error}", set_path.display()))?;

    let mut lines = String::new();
    for &index in linked {
        let library = usize::try_from(index).ok().and_then(|position| set.libraries.get(position));
        let library = library.ok_or_else(|| format!("the result links library {index}, and the set has {}", set.libraries.len()))?;
        lines.push_str(&library.crate_name);
        lines.push('\n');
    }
    Ok(lines)
}

/// A named native library as it would be written after `-l`, and a line break.
fn named_library_line(library: &NamedNativeLibrary) -> String {
    let modifiers = match library.modifiers.as_slice() {
        [] => String::new(),
        given => format!(":{}", given.join(",")),
    };
    match &library.kind {
        Some(kind) => format!("{kind}{modifiers}={}\n", library.name),
        None => format!("{}\n", library.name),
    }
}

/// A linker lint as its `<name> <level>` line, the level in the word the options file takes, and its notes.
fn linker_lint_lines(lint: &LinkerLint) -> String {
    let level = match lint.level {
        LintLevel::Allow => "allow",
        LintLevel::Expect => "expect",
        LintLevel::Warn => "warn",
        LintLevel::ForceWarn => "force-warn",
        LintLevel::Deny => "deny",
        LintLevel::Forbid => "forbid",
    };
    let notes: String = lint.notes.iter().map(|note| format!("note {note}\n")).collect();
    format!("{} {level}\n{notes}", lint.name)
}

pub fn unpack(flags: &Flags) -> Result<(), Failure> {
    let run = flags.directory("run")?;
    let out = flags.directory("out")?;
    fs::create_dir_all(&out)?;

    let framed = fs::read(run.join("out/result"))?;
    let result: AnalyseResult = unframe(&framed).map_err(|error| error.to_string())?;

    let diagnostics: Diagnostics = staged(&run, result.diagnostics)?;
    let lines: String = diagnostics.items.iter().map(|item| format!("{item}\n")).collect();
    fs::write(out.join("diagnostics.json"), lines)?;

    let (status, unit_count) = match result.outcome {
        AnalyseOutcome::Failed {} => ("errors", 0),
        AnalyseOutcome::Stopped {} => ("stopped", 0),
        AnalyseOutcome::Compiled { metadata, units, link, crate_types, linked_libraries } => {
            let CrateMetadata(metadata) = staged(&run, metadata)?;
            if !metadata.is_empty() {
                fs::write(out.join("crate.rmeta"), metadata)?;
            }
            for unit in &units {
                let unit: UnitIr = staged(&run, *unit)?;
                let framed = frame(&unit).map_err(|error| error.to_string())?;
                fs::write(out.join(format!("{}.unit-ir", unit.name)), framed)?;
            }
            let exports: String = link.exported_symbols.iter().map(|symbol| format!("{symbol}\n")).collect();
            fs::write(out.join("exported-symbols"), exports)?;
            let link_args: String = link.link_args.iter().map(|argument| format!("{argument}\n")).collect();
            fs::write(out.join("link-args"), link_args)?;
            let native_libraries: String = link.native_libraries.iter().map(named_library_line).collect();
            fs::write(out.join("native-libraries"), native_libraries)?;
            let linker_lints: String = link.linker_lints.iter().map(linker_lint_lines).collect();
            fs::write(out.join("linker-lints"), linker_lints)?;
            let crate_types: String = crate_types.iter().map(|crate_type| format!("{crate_type}\n")).collect();
            fs::write(out.join("crate-types"), crate_types)?;
            fs::write(out.join("linked-libraries"), linked_library_lines(&run, &linked_libraries)?)?;
            ("compiled", units.len())
        }
    };
    fs::write(out.join("status"), format!("{status}\n"))?;

    let Blob(standard_output) = staged(&run, result.standard_output)?;
    fs::write(out.join("standard-output"), standard_output)?;
    let Blob(standard_error) = staged(&run, result.standard_error)?;
    fs::write(out.join("standard-error"), standard_error)?;

    // The kind refuses a name with an empty, `.` or `..` part, so every name stays below `outputs`.
    let outputs = out.join("outputs");
    fs::create_dir_all(&outputs)?;
    for output in result.outputs {
        let path = outputs.join(&output.name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let Blob(bytes) = staged(&run, output.bytes)?;
        fs::write(path, bytes)?;
    }

    println!("{status} diagnostics={} units={unit_count}", diagnostics.items.len());
    Ok(())
}
