use std::io;
use std::path::PathBuf;
use std::sync::Mutex;

pub struct AuditLog {
    state: Mutex<(PathBuf, u64)>,
}

impl AuditLog {
    pub fn record(&self, bytes: &[u8]) -> io::Result<()> {
        let path = {
            let guard = self.state.lock().unwrap();
            guard.0.clone()
        };
        std::fs::write(&path, bytes)?;
        let mut guard = self.state.lock().unwrap();
        guard.1 += 1;
        Ok(())
    }
}
