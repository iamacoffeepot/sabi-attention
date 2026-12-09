//! Extreme fixture 2:
//! (a) Lock acquired inside a closure passed to `.for_each(...)` with blocking I/O under lock.
//! (b) Guard passed as `&mut MutexGuard<File>` into a separate free helper `do_io`.
//! (c) Guard moved by value (`MutexGuard<File>`) into a separate free helper `do_io_owned`.

use std::fs::File;
use std::io::{self, Write};
use std::sync::{Mutex, MutexGuard};

/// (a) Acquires `self.file` inside a `.for_each(...)` closure body and performs blocking I/O there.
pub struct ClosureBatchWriter {
    file: Mutex<File>,
}

impl ClosureBatchWriter {
    pub fn new(file: File) -> Self {
        Self { file: Mutex::new(file) }
    }

    pub fn write_chunks(&self, chunks: &[&[u8]]) {
        chunks.iter().for_each(|chunk| {
            let mut guard = self.file.lock().unwrap();
            let _ = guard.write_all(chunk);
            let _ = guard.sync_all();
        });
    }
}

fn do_io(guard: &mut MutexGuard<'_, File>, payload: &[u8]) -> io::Result<()> {
    guard.write_all(payload)?;
    guard.sync_all()
}

/// (b) Acquires `self.file` and passes `&mut MutexGuard<File>` into a separate helper function.
pub struct HelperEscapeWriter {
    file: Mutex<File>,
}

impl HelperEscapeWriter {
    pub fn new(file: File) -> Self {
        Self { file: Mutex::new(file) }
    }

    pub fn write_via_helper(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.file.lock().unwrap();
        do_io(&mut guard, payload)
    }
}

fn do_io_owned(mut guard: MutexGuard<'_, File>, payload: &[u8]) -> io::Result<()> {
    guard.write_all(payload)?;
    guard.sync_all()
}

/// (c) Acquires `self.file` and moves owned `MutexGuard<File>` by value into a helper function.
pub struct OwnedGuardEscapeWriter {
    file: Mutex<File>,
}

impl OwnedGuardEscapeWriter {
    pub fn new(file: File) -> Self {
        Self { file: Mutex::new(file) }
    }

    pub fn write_via_owned_helper(&self, payload: &[u8]) -> io::Result<()> {
        let guard = self.file.lock().unwrap();
        do_io_owned(guard, payload)
    }
}

pub fn dispatch_closure_writer(writer: &ClosureBatchWriter, chunks: &[&[u8]]) {
    writer.write_chunks(chunks);
}

pub fn dispatch_helper_writer(writer: &HelperEscapeWriter, payload: &[u8]) -> io::Result<()> {
    writer.write_via_helper(payload)
}

pub fn dispatch_owned_helper_writer(
    writer: &OwnedGuardEscapeWriter,
    payload: &[u8],
) -> io::Result<()> {
    writer.write_via_owned_helper(payload)
}
