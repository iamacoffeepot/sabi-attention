use std::fs::{self, File};
use std::io;
use std::path::Path;
use std::sync::{Mutex, mpsc};

/// 1. HAZARD: Static AB-BA lock-order inversion across two methods.
pub struct DeadlockPair {
    left: Mutex<u64>,
    right: Mutex<u64>,
}

impl DeadlockPair {
    pub fn transfer_lr(&self) {
        let mut l = self.left.lock().unwrap();
        let mut r = self.right.lock().unwrap();
        *l += 1;
        *r += 1;
    }

    pub fn transfer_rl(&self) {
        let mut r = self.right.lock().unwrap();
        let mut l = self.left.lock().unwrap();
        *r += 1;
        *l += 1;
    }
}

/// 1b. CLEAN CONTROL: Consistently ordered locks (left -> right everywhere; zero AB-BA inversion).
pub struct OrderedPair {
    first: Mutex<u64>,
    second: Mutex<u64>,
}

impl OrderedPair {
    pub fn op_one(&self) {
        let mut a = self.first.lock().unwrap();
        let mut b = self.second.lock().unwrap();
        *a += 1;
        *b += 1;
    }

    pub fn op_two(&self) {
        let mut a = self.first.lock().unwrap();
        let mut b = self.second.lock().unwrap();
        *a += 2;
        *b += 2;
    }
}

/// 2. HAZARD: Unbounded mpsc channel (no backpressure).
pub fn make_unbounded() -> (mpsc::Sender<u64>, mpsc::Receiver<u64>) {
    mpsc::channel()
}

/// 2b. CLEAN CONTROL: Bounded sync_channel (should stay silent!).
pub fn make_bounded() -> (mpsc::SyncSender<u64>, mpsc::Receiver<u64>) {
    mpsc::sync_channel(64)
}

/// 3. HAZARD: Unsynced disk rename without sync_all.
pub fn replace_unsynced(tmp: &Path, dst: &Path) -> io::Result<()> {
    fs::rename(tmp, dst)
}

/// 3b. CLEAN CONTROL: Synced disk rename with sync_all (should stay silent!).
pub fn replace_synced(file: &File, tmp: &Path, dst: &Path) -> io::Result<()> {
    file.sync_all()?;
    fs::rename(tmp, dst)
}

/// 4. HAZARD: Oversized enum with huge unboxed variant (2048 bytes vs 0 bytes).
pub enum UnboxedEvent {
    Empty,
    Ping(u64),
    HugePayload([u8; 2048]),
}

/// 4b. CLEAN CONTROL: Boxed large variant (small enum layout, should stay silent!).
pub enum BoxedEvent {
    Empty,
    Ping(u64),
    HugePayload(Box<[u8; 2048]>),
}

/// Safe `Box`/`Vec`/slice code whose inlined stdlib MIR must NOT trigger `unsafe_boundary`,
/// and best-effort `let _ = fs::remove_file(...)` cleanup must NOT trigger `ignored_io_result`.
pub fn safe_stdlib_and_cleanup(path: &std::path::Path, seed: u64) -> usize {
    let boxed = Box::new(seed.wrapping_add(1));
    let mut values = Vec::with_capacity(4);
    values.push(*boxed);
    values.push(seed.wrapping_mul(3));
    if values.len() > 10 {
        let _ = std::fs::remove_file(path);
    }
    values.iter().copied().sum::<u64>() as usize
}
