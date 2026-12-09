use std::io;
use std::path::PathBuf;
use std::sync::Mutex;

pub struct AuditLog {
    state: Mutex<(PathBuf, u64)>,
}

impl AuditLog {
    pub fn record(&self, bytes: &[u8]) -> io::Result<()> {
        let mut guard = self.state.lock().unwrap();
        std::fs::write(&guard.0, bytes)?;
        guard.1 += 1;
        Ok(())
    }
}
