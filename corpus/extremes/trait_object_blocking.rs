//! Extreme fixture 4: Blocking I/O hidden behind `Box<dyn Write>`, generic `W: Write`,
//! and a user-defined trait object `Box<dyn ByteStore>` whose concrete impl does `File::write_all`.
//! Tests dynamic dispatch and generic trait-method blind spots.

use std::fs::File;
use std::io::{self, Write};
use std::sync::Mutex;

/// Holds a lock across `Write::write_all` / `Write::flush` on a boxed stdlib trait object.
pub struct DynSink {
    sink: Mutex<Box<dyn Write + Send>>,
}

impl DynSink {
    pub fn new(sink: Box<dyn Write + Send>) -> Self {
        Self { sink: Mutex::new(sink) }
    }

    pub fn write_dyn(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.sink.lock().unwrap();
        guard.write_all(payload)?;
        guard.flush()
    }
}

/// Holds a lock across `Write::write_all` / `Write::flush` on a generic `W: Write`.
pub struct GenericSink<W: Write> {
    sink: Mutex<W>,
}

impl<W: Write> GenericSink<W> {
    pub fn new(sink: W) -> Self {
        Self { sink: Mutex::new(sink) }
    }

    pub fn write_generic(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.sink.lock().unwrap();
        guard.write_all(payload)?;
        guard.flush()
    }
}

/// User-defined storage trait whose concrete implementation performs blocking disk I/O.
pub trait ByteStore: Send {
    fn commit(&mut self, payload: &[u8]) -> io::Result<()>;
}

pub struct FileStore {
    file: File,
}

impl FileStore {
    pub fn new(file: File) -> Self {
        Self { file }
    }
}

impl ByteStore for FileStore {
    fn commit(&mut self, payload: &[u8]) -> io::Result<()> {
        self.file.write_all(payload)?;
        self.file.sync_all()
    }
}

/// Holds a lock across virtual dispatch `ByteStore::commit` on a custom trait object.
pub struct CustomDynStore {
    store: Mutex<Box<dyn ByteStore>>,
}

impl CustomDynStore {
    pub fn new(store: Box<dyn ByteStore>) -> Self {
        Self { store: Mutex::new(store) }
    }

    pub fn persist(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.store.lock().unwrap();
        guard.commit(payload)
    }
}

pub fn dispatch_dyn_sink(sink: &DynSink, payload: &[u8]) -> io::Result<()> {
    sink.write_dyn(payload)
}

pub fn dispatch_generic_file_sink(sink: &GenericSink<File>, payload: &[u8]) -> io::Result<()> {
    sink.write_generic(payload)
}

pub fn dispatch_custom_dyn_store(store: &CustomDynStore, payload: &[u8]) -> io::Result<()> {
    store.persist(payload)
}
