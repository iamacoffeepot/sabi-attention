use std::io;
use std::path::PathBuf;

pub struct AuditLog {
    path: PathBuf,
    count: u64,
}

impl AuditLog {
    pub fn record(&mut self, bytes: &[u8]) -> io::Result<()> {
        std::fs::write(&self.path, bytes)?;
        self.count += 1;
        Ok(())
    }
}
