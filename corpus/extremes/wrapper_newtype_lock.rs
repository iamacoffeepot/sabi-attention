//! Extreme fixture 3: Lock hidden 1 and 2 levels deep inside newtype wrapper ADTs.
//! Tests whether ADT field scanning and MIR receiver tracing pierce wrapper newtypes.

use std::fs::File;
use std::io::{self, Write};
use std::sync::Mutex;

pub struct RawHandle(Mutex<File>);

impl RawHandle {
    pub fn new(file: File) -> Self {
        Self(Mutex::new(file))
    }

    pub fn append_direct(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.0.lock().unwrap();
        guard.write_all(payload)?;
        guard.sync_all()
    }
}

pub struct MidHandle(RawHandle);

impl MidHandle {
    pub fn new(file: File) -> Self {
        Self(RawHandle::new(file))
    }
}

/// 1-level wrapper: `Outer -> RawHandle -> Mutex<File>`.
pub struct Outer {
    inner: RawHandle,
}

impl Outer {
    pub fn new(file: File) -> Self {
        Self { inner: RawHandle::new(file) }
    }

    pub fn append_piercing(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.inner.0.lock().unwrap();
        guard.write_all(payload)?;
        guard.sync_all()
    }

    pub fn append_delegated(&self, payload: &[u8]) -> io::Result<()> {
        self.inner.append_direct(payload)
    }
}

/// 2-level wrapper: `DeepOuter -> MidHandle -> RawHandle -> Mutex<File>`.
pub struct DeepOuter {
    inner: MidHandle,
}

impl DeepOuter {
    pub fn new(file: File) -> Self {
        Self { inner: MidHandle::new(file) }
    }

    pub fn append_deep(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.inner.0.0.lock().unwrap();
        guard.write_all(payload)?;
        guard.sync_all()
    }
}

pub fn dispatch_outer(outer: &Outer, payload: &[u8]) -> io::Result<()> {
    outer.append_piercing(payload)?;
    outer.append_delegated(payload)
}

pub fn dispatch_deep_outer(outer: &DeepOuter, payload: &[u8]) -> io::Result<()> {
    outer.append_deep(payload)
}
