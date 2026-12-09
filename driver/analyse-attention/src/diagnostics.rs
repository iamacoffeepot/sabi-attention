//! Diagnostics are a result, not a stream: they are collected in memory in rustc's JSON form.

use std::io;
use std::sync::{Arc, Mutex};

/// The bytes of the `Diagnostics` result: one JSON object per line, in emission order.
#[derive(Clone, Default)]
pub struct DiagnosticsBuffer {
    bytes: Arc<Mutex<Vec<u8>>>,
}

impl DiagnosticsBuffer {
    pub fn take(&self) -> Vec<u8> {
        std::mem::take(&mut self.bytes.lock().unwrap())
    }

    /// How many bytes of diagnostics have been collected so far.
    #[must_use]
    pub fn bytes_so_far(&self) -> usize {
        self.bytes.lock().unwrap().len()
    }
}

impl io::Write for DiagnosticsBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Sends every JSON diagnostic the compiler emits from here on into `buffer`, in place of the process's standard
/// error.
///
/// Upstream builds each of its emitters with the destination fixed to standard error: the session's
/// (`rustc_session::build_session`), and those of the early contexts that report a bad option value or a bad
/// `--cfg` before a session exists. The parse session hook can swap only the first, and only after the early
/// errors have been printed. Hole 0400 makes the destination settable in the one place all of them are built, so
/// the emitters stay upstream's own, configured by upstream's own code, and only where they write is ours.
pub fn collect_into(buffer: DiagnosticsBuffer) {
    rustc_session::set_json_diagnostics_destination(move || Box::new(buffer.clone()));
}
