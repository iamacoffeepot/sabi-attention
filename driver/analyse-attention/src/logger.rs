//! rustc's own logger, started as upstream's `main` starts it.
//!
//! The compiler's crates log through `tracing`. Upstream's `main` installs the subscriber before it runs the
//! compiler (`rustc_driver_impl/src/lib.rs`, `main`, `init_rustc_env_logger`); `run_compiler`, which is what this
//! driver calls, does not. Without the subscriber nothing is written, and native rustc does write: with no
//! variable set, every event at the level `WARN` goes to standard error (`rustc_log/src/lib.rs`,
//! `init_logger_with_additional_layer`), and `RUSTC_LOG` and its sister variables choose more. A compile's
//! standard error is part of its result, so the lines belong there.
//!
//! The variables are read from the process's environment, which by now is the input's (`Options.environment`),
//! and the lines go to the standard error the driver holds for the result.
//!
//! The levels above `INFO` are compiled out of an official rustc (the `max_level_info` feature, which upstream's
//! build sets unless it is asked for debug logging); the driver's manifest sets the same feature, so a directive
//! that asks for more gets the same warning as natively.

use std::sync::atomic::{AtomicBool, Ordering};

use rustc_session::EarlyDiagCtxt;
use rustc_session::config::ErrorOutputType;

/// `tracing` takes one subscriber for the life of a process, and a second one is an error.
static STARTED: AtomicBool = AtomicBool::new(false);

/// Starts the logger from the environment, once in a process. A value the logger refuses is a fatal error in
/// upstream's words, raised as every fatal error is.
///
/// A program is one compilation in one process, so "once" is no limit there. A native tool that compiled twice in
/// one process would log the second compilation by the first one's variables.
pub fn start() {
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let early_dcx = EarlyDiagCtxt::new(ErrorOutputType::default());
    rustc_driver_impl::init_rustc_env_logger(&early_dcx);
}
