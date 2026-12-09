//! Extreme fixture 5: `Mutex<File>` field and `append` method generated via `macro_rules!`.
//! Tests macro expansion spans and MIR attribution.

use std::fs::File;
use std::io::{self, Write};
use std::sync::Mutex;

macro_rules! define_locked_file_log {
    ($name:ident, $field:ident) => {
        pub struct $name {
            $field: Mutex<File>,
        }

        impl $name {
            pub fn new(file: File) -> Self {
                Self { $field: Mutex::new(file) }
            }

            pub fn append(&self, payload: &[u8]) -> io::Result<()> {
                let mut guard = self.$field.lock().unwrap();
                guard.write_all(payload)?;
                guard.sync_all()
            }
        }
    };
}

define_locked_file_log!(MacroAuditLog, journal_file);

pub fn dispatch_macro_append(log: &MacroAuditLog, payload: &[u8]) -> io::Result<()> {
    log.append(payload)
}
