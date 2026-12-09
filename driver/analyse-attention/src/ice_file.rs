//! No report file for an internal error.
//!
//! Upstream's driver decides, as soon as the options are parsed, where it would write the report of an internal
//! compiler error (`rustc_driver_impl/src/lib.rs`, `ice_path_with_config`). With unstable features allowed it
//! names a file by the wall clock and the process identifier in the working directory. A program has no such
//! file to write, a clock that is not the host's, and no process identifier: reading one panics on WASI. The one
//! way upstream gives to say "no file" is the variable `RUSTC_ICE=0`, read at that moment and never again.
//!
//! So the variable is `0` only while upstream decides, and is what the input's environment says again before the
//! compiler is made, which is when upstream calls the `config` hook: the crate being compiled never sees the `0`
//! through `env!`. This rests on the order "decide the file, then call `config`" in `run_compiler`; were it the
//! other way round, every module run that allows unstable features would panic, which no proof run could miss.

use std::env;
use std::ffi::OsString;

/// The variable that names the directory of the report file, or turns the file off with `0`.
const VARIABLE: &str = "RUSTC_ICE";

/// The value that turns the report file off.
const OFF: &str = "0";

/// The report file turned off, holding what the variable was before.
pub struct IceFileOff {
    given: Option<OsString>,
}

/// Turns the report file off until `restore`.
pub fn turn_off() -> IceFileOff {
    let given = env::var_os(VARIABLE);
    // SAFETY: the program has one thread at this point; the compiler has not been started.
    unsafe { env::set_var(VARIABLE, OFF) };
    IceFileOff { given }
}

impl IceFileOff {
    /// Makes the variable what it was: the input's value for it, or unset.
    pub fn restore(self) {
        // SAFETY: called from upstream's `config` hook, on the one thread, before the compiler is made.
        unsafe {
            match self.given {
                Some(value) => env::set_var(VARIABLE, value),
                None => env::remove_var(VARIABLE),
            }
        }
    }
}
