//! Extreme fixture 7: Five benign patterns that must NOT trigger high objective risk.
//! (a) AtomicU64 metrics counter struct
//! (b) OnceLock<String> lazy config
//! (c) Mutex<Vec<u8>> explicitly dropped via `drop(guard)` before `File::write_all`
//! (d) Scoped `{ let mut g = lock.lock().unwrap(); g.push(1); }` followed by blocking I/O outside scope
//! (e) Cohesive single-domain struct with 4 fields accessed together

use std::fs::File;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// (a) Lock-free atomic metrics counter.
pub struct AtomicMetrics {
    requests: AtomicU64,
    errors: AtomicU64,
    bytes_total: AtomicU64,
}

impl AtomicMetrics {
    pub fn new() -> Self {
        Self {
            requests: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            bytes_total: AtomicU64::new(0),
        }
    }

    pub fn record_request(&self, payload_bytes: u64) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.bytes_total.fetch_add(payload_bytes, Ordering::Relaxed);
    }

    pub fn record_error(&self) {
        self.errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.requests.load(Ordering::Relaxed),
            self.errors.load(Ordering::Relaxed),
            self.bytes_total.load(Ordering::Relaxed),
        )
    }
}

/// (b) Write-once lazy configuration using `OnceLock`.
pub struct LazyConfig {
    endpoint: OnceLock<String>,
}

impl LazyConfig {
    pub fn new() -> Self {
        Self { endpoint: OnceLock::new() }
    }

    pub fn endpoint(&self) -> &str {
        self.endpoint.get_or_init(|| String::from("https://internal.local"))
    }

    pub fn is_initialized(&self) -> bool {
        self.endpoint.get().is_some()
    }
}

/// (c) Explicit `drop(guard)` before blocking `File::write_all`.
pub struct ExplicitDropBuffer {
    pending: Mutex<Vec<u8>>,
}

impl ExplicitDropBuffer {
    pub fn new() -> Self {
        Self { pending: Mutex::new(Vec::new()) }
    }

    pub fn drain_and_write(&self, file: &mut File) -> io::Result<()> {
        let mut guard = self.pending.lock().unwrap();
        let bytes = std::mem::take(&mut *guard);
        drop(guard);
        file.write_all(&bytes)?;
        file.sync_all()
    }
}

/// (d) Scoped lock acquisition followed by blocking I/O outside the lock scope.
pub struct ScopedLockFlusher {
    pending: Mutex<Vec<u8>>,
}

impl ScopedLockFlusher {
    pub fn new() -> Self {
        Self { pending: Mutex::new(Vec::new()) }
    }

    pub fn push_then_write(&self, file: &mut File) -> io::Result<()> {
        {
            let mut guard = self.pending.lock().unwrap();
            guard.push(1);
        }
        file.write_all(&[1])?;
        file.sync_all()
    }
}

/// (e) Cohesive single-domain value struct with 4 fields always accessed together.
pub struct CohesiveOrder {
    order_id: u64,
    quantity: u64,
    unit_price_cents: u64,
    tax_bps: u64,
}

impl CohesiveOrder {
    pub fn new(order_id: u64, quantity: u64, unit_price_cents: u64, tax_bps: u64) -> Self {
        Self { order_id, quantity, unit_price_cents, tax_bps }
    }

    pub fn total_cents(&self) -> u64 {
        let subtotal = self.quantity * self.unit_price_cents;
        let tax = (subtotal * self.tax_bps) / 10_000;
        if self.order_id == 0 { 0 } else { subtotal + tax }
    }

    pub fn apply_reprice(&mut self, quantity: u64, unit_price_cents: u64, tax_bps: u64) -> u64 {
        self.quantity = quantity;
        self.unit_price_cents = unit_price_cents;
        self.tax_bps = tax_bps;
        self.total_cents()
    }
}
