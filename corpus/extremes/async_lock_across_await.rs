//! Extreme fixture 1: Holding a `std::sync::MutexGuard` across an `async fn` `.await` yield point.
//! Tests whether `analyse.wasm` inspects coroutine/async MIR bodies and guards live across `Yield`.

use std::fs::File;
use std::future::Future;
use std::io::{self, Write};
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll};

struct YieldOnce {
    yielded: bool,
}

impl YieldOnce {
    fn new() -> Self {
        Self { yielded: false }
    }
}

impl Future for YieldOnce {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

/// Pure async yield hazard: holds a `std::sync::MutexGuard<Vec<u8>>` across `.await` with no sync I/O.
pub struct AsyncSession {
    state: Mutex<Vec<u8>>,
}

impl AsyncSession {
    pub fn new() -> Self {
        Self { state: Mutex::new(Vec::new()) }
    }

    pub async fn flush_across_await(&self, payload: &[u8]) -> usize {
        let mut guard = self.state.lock().unwrap();
        guard.extend_from_slice(payload);
        YieldOnce::new().await;
        guard.len()
    }
}

/// Async + blocking I/O hazard: holds a `std::sync::MutexGuard<File>` across `.await` and `write_all`.
pub struct AsyncFileSession {
    file: Mutex<File>,
}

impl AsyncFileSession {
    pub fn new(file: File) -> Self {
        Self { file: Mutex::new(file) }
    }

    pub async fn append_across_await(&self, payload: &[u8]) -> io::Result<()> {
        let mut guard = self.file.lock().unwrap();
        YieldOnce::new().await;
        guard.write_all(payload)?;
        guard.sync_all()
    }
}

pub async fn drive_async_session(session: &AsyncSession, payload: &[u8]) -> usize {
    session.flush_across_await(payload).await
}

pub async fn drive_async_file_session(session: &AsyncFileSession, payload: &[u8]) -> io::Result<()> {
    session.append_across_await(payload).await
}
