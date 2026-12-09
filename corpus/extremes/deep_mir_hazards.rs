use std::collections::VecDeque;
use std::fs::File;
use std::future::Future;
use std::io::{self, Write};
use std::pin::Pin;
use std::task::{Context, Poll};

/// 1. HAZARD: Blocking flush + panic inside Drop::drop.
pub struct HazardFile {
    file: File,
}

impl Drop for HazardFile {
    fn drop(&mut self) {
        self.file.sync_all().expect("sync failed on drop");
    }
}

/// 1b. CLEAN CONTROL: Pure in-memory Drop (should stay silent!).
pub struct CleanDrop {
    count: usize,
}

impl Drop for CleanDrop {
    fn drop(&mut self) {
        self.count = 0;
    }
}

/// 2. HAZARD: Silently discarding `sync_all()` Result via `let _ =`.
pub fn swallow_sync(file: &mut File, bytes: &[u8]) -> io::Result<()> {
    file.write_all(bytes)?;
    let _ = file.sync_all();
    Ok(())
}

/// 2b. CLEAN CONTROL: Properly propagating `sync_all()?` (should stay silent!).
pub fn propagate_sync(file: &mut File, bytes: &[u8]) -> io::Result<()> {
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// 3. HAZARD: Quadratic `Vec::remove(0)` inside a loop (the bespoke-scheduler cheat!).
pub fn drain_quadratic(items: &mut Vec<u64>) -> u64 {
    let mut sum = 0;
    while !items.is_empty() {
        sum += items.remove(0);
    }
    sum
}

/// 3b. CLEAN CONTROL: O(1) `VecDeque::pop_front()` inside a loop (should stay silent!).
pub fn drain_linear(items: &mut VecDeque<u64>) -> u64 {
    let mut sum = 0;
    while let Some(v) = items.pop_front() {
        sum += v;
    }
    sum
}

/// 4. HAZARD: `unsafe` raw-pointer deref inside a safe function.
pub fn peek_raw(ptr: *const u64) -> u64 {
    unsafe { *ptr }
}

/// 5. HAZARD: Async cancel-unsafe mutation across `.await`.
pub struct YieldOnce(bool);
impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 { Poll::Ready(()) } else { self.0 = true; Poll::Pending }
    }
}

pub struct AsyncCounter {
    pub in_flight: u64,
    pub completed: u64,
}

impl AsyncCounter {
    pub async fn run_cancel_unsafe(&mut self) {
        self.in_flight += 1;
        YieldOnce(false).await;
        self.completed += 1;
    }

    /// 5b. CLEAN CONTROL: Only mutates AFTER `.await` (cancel-safe, should stay silent!).
    pub async fn run_cancel_safe(&mut self) {
        YieldOnce(false).await;
        self.completed += 1;
    }
}
