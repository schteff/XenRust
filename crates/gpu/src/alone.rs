//! For tests: one of them at a time has a host GPU device.
//!
//! On GitHub's Windows runner, Microsoft's software renderer (WARP 10.0.26100) now and then
//! crashes in its shader compiler when two devices are in use at once.

use std::cell::RefCell;
use std::sync::{Mutex, MutexGuard};

static ONE: Mutex<()> = Mutex::new(());

thread_local! {
    /// How many devices this thread's test has, and the lock it holds for them.
    static HELD: RefCell<(u32, Option<MutexGuard<'static, ()>>)> = const { RefCell::new((0, None)) };
}

/// Kept as long as a device: waits until no other test has one. A test may have several.
pub struct Alone;

impl Alone {
    pub fn new() -> Self {
        HELD.with_borrow_mut(|(devices, lock)| {
            if lock.is_none() {
                *lock = Some(ONE.lock().unwrap_or_else(|e| e.into_inner()));
            }
            *devices += 1;
        });
        Self
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        HELD.with_borrow_mut(|(devices, lock)| {
            *devices = devices.saturating_sub(1);
            if *devices == 0 {
                *lock = None;
            }
        });
    }
}
