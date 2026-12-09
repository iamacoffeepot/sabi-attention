//! The environment the compiler runs in: what the input gives, and nothing of the host's.
//!
//! The compiler reads its process environment with no socket in between: `env!` and `option_env!`
//! (`rustc_builtin_macros/src/env.rs`, `lookup_env`), a proc macro's tracked read
//! (`rustc_expand/src/proc_macro_server.rs`), and whether unstable features are allowed (`rustc_feature`'s
//! `UnstableFeatures::from_environment`, read in three places). So the environment is made here, in this process,
//! before any option is parsed: every variable the host passed is removed, and what the compile may see is set
//! from the input.
//!
//! Under the runner a program is given no environment, so there the removal finds nothing. The native tools are
//! a process of the host and are given one.

use std::env;
use std::ffi::OsStr;

use sabi_contracts::{Options, UnstableFeatures};

use crate::program::arguments::Refused;

/// The variable a release compiler reads to decide whether unstable features are allowed.
const BOOTSTRAP_VARIABLE: &str = "RUSTC_BOOTSTRAP";

/// Host variables that stay, because code linked into the native tools reads them after this point: the native
/// host of macro programs finds the runner and its store through them (`harness/rp-macro-host`,
/// `programs/macro/hosted`). The runner sets none of them, so in the program this list keeps nothing.
const NATIVE_HOST_VARIABLES: &[&str] = &["SABI_STORE", "SABI_UPSTREAM"];

/// Makes what the compiler reads from the environment depend on the input's options and on nothing else.
pub fn establish(options: &Options) {
    let kept = |name: &OsStr| NATIVE_HOST_VARIABLES.iter().any(|host| name == OsStr::new(host));
    let removed: Vec<_> = env::vars_os().map(|(name, _)| name).filter(|name| !kept(name)).collect();

    // SAFETY: the program has one thread at this point; the compiler has not been started.
    unsafe {
        for name in &removed {
            env::remove_var(name);
        }
        // What a build system gives the compile: `CARGO_PKG_*`, `OUT_DIR`, a build script's `cargo:rustc-env`.
        for variable in &options.environment {
            env::set_var(&variable.name, &variable.value);
        }
        match options.unstable_features {
            UnstableFeatures::Allow => env::set_var(BOOTSTRAP_VARIABLE, "1"),
            UnstableFeatures::Stable => env::remove_var(BOOTSTRAP_VARIABLE),
        }
    }
}

/// Refuses an environment that names the variable `unstable_features` decides: two fields of one input that can
/// disagree about one thing. The variable is still what `env!` reads it as under native rustc: `1` when unstable
/// features are allowed, unset when they are not.
pub fn check(options: &Options) -> Result<(), Refused> {
    if options.environment.iter().any(|variable| variable.name == BOOTSTRAP_VARIABLE) {
        return Err(Refused(format!(
            "the environment names `{BOOTSTRAP_VARIABLE}`, which a program takes from `unstable_features` and from nowhere else"
        )));
    }
    Ok(())
}
