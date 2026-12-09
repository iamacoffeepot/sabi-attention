//! Native development front for the analyse program.
//!
//! The program itself is `sabi_analyse_driver::program::run`: it reads `in/input` and `store/` and writes `out/`. This
//! binary runs that natively against a prepared directory, because the native loop is fast, and has the small
//! tools around it: packing a source directory into such a run directory, and unpacking a result into loose files.
//!
//! ```text
//! analyse-native pack --tree <dir> [--include <prefix>] --root <tree path> --options <file>
//!                     [--store <dir> --library-set <digest>] [--libraries <name>=<run dir>,...] --run <dir>
//! analyse-native run --run <dir>
//! analyse-native unpack --run <dir> --out <dir>
//! analyse-native arguments --options <file>
//! ```
//!
//! `pack` takes the standard library as a `LibrarySet` artifact of a store (team sysroot's `sysroot/bin/library-set`
//! puts one into `$RP/store`), and crates compiled earlier by this binary by their run directories; `run` reads
//! nothing but the run directory. `arguments` prints the rustc argument list the program rebuilds from the options, one per line, so a
//! reference run of native rustc can be given exactly the same.

// The crates this links are the compiler's own.
#![feature(rustc_private)]

mod options_file;
mod pack;
mod unpack;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::{env, fs};

use sabi_analyse_driver::program;
use sabi_program::Run;

const USAGE: &str = "usage:
  analyse-native pack --tree <dir> [--include <prefix>] --root <tree path> --options <file> [--store <dir> --library-set <digest>] [--libraries <name>=<run dir>,...] --run <dir>
  analyse-native run --run <dir>
  analyse-native unpack --run <dir> --out <dir>
  analyse-native arguments --options <file>";

type Failure = Box<dyn std::error::Error>;

/// The `--name value` pairs after the command word.
struct Flags(BTreeMap<String, String>);

impl Flags {
    fn parse(words: impl Iterator<Item = String>) -> Result<Flags, Failure> {
        let mut flags = BTreeMap::new();
        let mut words = words;
        while let Some(name) = words.next() {
            let value = words.next().ok_or_else(|| format!("{name} needs a value"))?;
            let name = name.strip_prefix("--").ok_or_else(|| format!("unexpected word {name}"))?;
            flags.insert(name.to_owned(), value);
        }
        Ok(Flags(flags))
    }

    fn required(&self, name: &str) -> Result<&str, Failure> {
        self.optional(name).ok_or_else(|| format!("--{name} is required").into())
    }

    fn optional(&self, name: &str) -> Option<&str> {
        self.0.get(name).map(String::as_str)
    }

    fn directory(&self, name: &str) -> Result<PathBuf, Failure> {
        Ok(std::path::absolute(self.required(name)?)?)
    }
}

fn run(flags: &Flags) -> Result<(), Failure> {
    let root = flags.directory("run")?;
    // The compiler records its working directory. A WASM program's is always `/`; make the native run agree, so
    // the host's directory never reaches a result.
    env::set_current_dir("/")?;

    program::run(&Run::under(&root), &root.join("out/scratch"))?;
    Ok(())
}

fn arguments(flags: &Flags) -> Result<(), Failure> {
    let options = options_file::parse(&fs::read_to_string(flags.required("options")?)?)?;
    let list = program::arguments(&options).map_err(|refused| refused.0)?;
    for argument in list {
        println!("{argument}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut words = env::args().skip(1);
    let command = words.next().unwrap_or_default();
    let outcome = Flags::parse(words).and_then(|flags| match command.as_str() {
        "pack" => pack::pack(&flags),
        "run" => run(&flags),
        "unpack" => unpack::unpack(&flags),
        "arguments" => arguments(&flags),
        _ => Err(USAGE.into()),
    });

    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("analyse-native: {failure}");
            ExitCode::FAILURE
        }
    }
}
