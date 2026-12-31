//! Calling-thread-owned row workers shared by the speech engines.
#![forbid(unsafe_code)]

use crate::{RowWorkerPool, native::row_pool::MAX_POOL_WORKERS};
use std::{cell::RefCell, thread::LocalKey};

/// A persistent row team, or a remembered spawn failure for one requested size.
/// Each engine owns a separate thread-local slot for the lifetime of its caller.
pub enum CachedRowPool {
    /// Keep the larger team warm when decode needs fewer workers than batch.
    Ready(RowWorkerPool),
    /// Fall back to serial work until the requested size changes.
    Unavailable(usize),
}

impl CachedRowPool {
    fn get_or_build<'a>(
        slot: &'a mut Option<Self>,
        requested: usize,
        prefix: &str,
    ) -> Option<&'a RowWorkerPool> {
        if let Some(cached) = slot.as_ref() {
            match cached {
                Self::Ready(pool) if pool.worker_count() >= requested => return Some(pool),
                Self::Unavailable(count) if *count == requested => return None,
                Self::Ready(_) | Self::Unavailable(_) => {}
            }
        }
        // Release the old team before attempting to create another.
        *slot = None;
        match slot.insert(
            RowWorkerPool::new(requested, prefix)
                .map_or_else(|_| Self::Unavailable(requested), Self::Ready),
        ) {
            Self::Ready(pool) => Some(pool),
            Self::Unavailable(_) => None,
        }
    }

    /// Lend a team and active worker count for a synchronous aligned job.
    /// A serial, nested, or unavailable job returns `None` before submission.
    pub fn with_team<R>(
        team: &'static LocalKey<RefCell<Option<Self>>>,
        prefix: &str,
        requested: usize,
        len: usize,
        alignment: usize,
        action: impl FnOnce(&RowWorkerPool, usize) -> R,
    ) -> Option<R> {
        let requested = requested.min(MAX_POOL_WORKERS);
        let groups = len.div_ceil(alignment.max(1));
        if requested <= 1 || groups < 2 || RowWorkerPool::in_worker() {
            return None;
        }
        team.with(|slot| {
            let mut cached = slot.try_borrow_mut().ok()?;
            let pool = Self::get_or_build(&mut cached, requested, prefix)?;
            Some(action(pool, requested.min(groups)))
        })
    }
}
