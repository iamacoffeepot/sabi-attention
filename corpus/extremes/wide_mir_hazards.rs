use std::collections::BTreeMap;
use std::io;
use std::net::{SocketAddr, TcpStream};
use std::sync::Mutex;
use std::time::Duration;

/// 1. Panic under lock: unwraps inside a critical section, risking mutex poisoning.
pub struct FragileRegistry {
    entries: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl FragileRegistry {
    pub fn require_entry(&self, key: &str) -> usize {
        let guard = self.entries.lock().unwrap();
        let bytes = guard.get(key).expect("entry must exist");
        bytes.len()
    }
}

/// 2. Unbounded monotonic cache: inserts forever with zero remove/clear/retain/len checks.
pub struct BlobMemo {
    blobs: BTreeMap<u64, Vec<u8>>,
}

impl BlobMemo {
    pub fn remember(&mut self, id: u64, payload: Vec<u8>) {
        self.blobs.insert(id, payload);
    }
}

/// 3. Benign bounded cache: checks `len()` and evicts with `pop_first()` (should stay CLEAN!).
pub struct BoundedMemo {
    blobs: BTreeMap<u64, Vec<u8>>,
    limit: usize,
}

impl BoundedMemo {
    pub fn remember(&mut self, id: u64, payload: Vec<u8>) {
        if self.blobs.len() >= self.limit {
            let _ = self.blobs.pop_first();
        }
        self.blobs.insert(id, payload);
    }
}

/// 4. Unbounded network connect with no timeout/deadline.
pub fn dial_unbounded(addr: &str) -> io::Result<TcpStream> {
    TcpStream::connect(addr)
}

/// 5. Benign bounded network connect using `connect_timeout` (should stay CLEAN!).
pub fn dial_with_timeout(addr: &SocketAddr) -> io::Result<TcpStream> {
    TcpStream::connect_timeout(addr, Duration::from_secs(5))
}
