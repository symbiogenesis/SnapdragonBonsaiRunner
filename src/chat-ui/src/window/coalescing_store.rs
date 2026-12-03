//! Coalescing single-slot background persistence worker for device-local state.

#![forbid(unsafe_code)]

use std::{
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender, TrySendError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Single-slot coalescing background writer retaining only the latest queued state.
pub(super) struct CoalescingStore<T> {
    latest: Option<T>,
    pending: Arc<Mutex<Option<T>>>,
    wake: Option<SyncSender<()>>,
    failed: Arc<AtomicBool>,
    retry: Arc<AtomicBool>,
    retry_cooldown: Option<Duration>,
    last_attempt: Instant,
    stopped_message: &'static str,
    worker: Option<JoinHandle<()>>,
}

impl<T> CoalescingStore<T> {
    /// Replaces the baseline without enqueueing a disk write.
    pub(super) fn set_latest(&mut self, latest: Option<T>) {
        self.latest = latest;
    }

    /// Returns whether the previous background save failed and still needs a retry.
    pub(super) fn has_pending_retry(&self) -> bool {
        self.retry.load(Ordering::Acquire)
    }

    /// Returns whether the background writer failed since the previous check, clearing the flag.
    pub(super) fn take_error(&self) -> bool {
        self.failed.swap(false, Ordering::Acquire)
    }

    fn retry_due(&self, force_retry: bool) -> bool {
        if force_retry {
            self.retry.load(Ordering::Acquire)
        } else {
            self.retry_cooldown.is_some_and(|cooldown| {
                self.retry.load(Ordering::Acquire) && self.last_attempt.elapsed() >= cooldown
            })
        }
    }
}

impl<T: Send + 'static> CoalescingStore<T> {
    /// Starts the dedicated worker thread with optional initial baseline and retry cooldown.
    pub(super) fn spawn(
        thread_name: &str,
        stopped_message: &'static str,
        initial: Option<T>,
        retry_cooldown: Option<Duration>,
        mut save: impl FnMut(T) -> io::Result<()> + Send + 'static,
    ) -> io::Result<Self> {
        let pending = Arc::new(Mutex::new(None));
        let queued = Arc::clone(&pending);
        let failed = Arc::new(AtomicBool::new(false));
        let reported = Arc::clone(&failed);
        let retry = Arc::new(AtomicBool::new(false));
        let retry_requested = Arc::clone(&retry);
        let (wake, incoming) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || {
                while incoming.recv().is_ok() {
                    let value = queued.lock().ok().and_then(|mut slot| slot.take());
                    if let Some(value) = value
                        && save(value).is_err()
                    {
                        reported.store(true, Ordering::Release);
                        retry_requested.store(true, Ordering::Release);
                    }
                }
            })?;
        Ok(Self {
            latest: initial,
            pending,
            wake: Some(wake),
            failed,
            retry,
            retry_cooldown,
            last_attempt: Instant::now(),
            stopped_message,
            worker: Some(worker),
        })
    }
}

impl<T: Clone> CoalescingStore<T> {
    /// Queues `value` only when it differs from the latest state or the retry cooldown elapsed.
    pub(super) fn queue(&mut self, value: T) -> io::Result<bool>
    where
        T: PartialEq,
    {
        self.queue_owned(value, false)
    }

    /// Immediately flushes `value` if changed or awaiting retry, bypassing any retry cooldown.
    pub(super) fn flush(&mut self, value: T) -> io::Result<bool>
    where
        T: PartialEq,
    {
        self.queue_owned(value, true)
    }

    fn queue_owned(&mut self, value: T, force_retry: bool) -> io::Result<bool>
    where
        T: PartialEq,
    {
        if self.latest.as_ref().is_some_and(|latest| *latest == value)
            && !self.retry_due(force_retry)
        {
            return Ok(false);
        }
        self.enqueue(value)
    }

    /// Coalesced enqueue using a borrowed query so unchanged frames avoid cloning/allocating.
    pub(super) fn queue_by<Q: ?Sized>(
        &mut self,
        query: &Q,
        same: impl FnOnce(&T, &Q) -> bool,
        to_owned: impl FnOnce(&Q) -> T,
    ) -> io::Result<bool> {
        self.queue_inner(query, same, to_owned, false)
    }

    /// Coalesced flush bypassing `retry_cooldown` when a prior write failed.
    pub(super) fn flush_by<Q: ?Sized>(
        &mut self,
        query: &Q,
        same: impl FnOnce(&T, &Q) -> bool,
        to_owned: impl FnOnce(&Q) -> T,
    ) -> io::Result<bool> {
        self.queue_inner(query, same, to_owned, true)
    }

    fn queue_inner<Q: ?Sized>(
        &mut self,
        query: &Q,
        same: impl FnOnce(&T, &Q) -> bool,
        to_owned: impl FnOnce(&Q) -> T,
        force_retry: bool,
    ) -> io::Result<bool> {
        if self
            .latest
            .as_ref()
            .is_some_and(|latest| same(latest, query))
            && !self.retry_due(force_retry)
        {
            return Ok(false);
        }
        self.enqueue(to_owned(query))
    }

    fn enqueue(&mut self, owned: T) -> io::Result<bool> {
        let latest = owned.clone();
        self.retry.store(false, Ordering::Release);
        *self
            .pending
            .lock()
            .map_err(|_| io::Error::other(self.stopped_message))? = Some(owned);
        if let Some(wake) = &self.wake {
            match wake.try_send(()) {
                Ok(()) | Err(TrySendError::Full(())) => {}
                Err(TrySendError::Disconnected(())) => {
                    return Err(io::Error::other(self.stopped_message));
                }
            }
        }
        self.latest = Some(latest);
        self.last_attempt = Instant::now();
        Ok(true)
    }
}

impl<T> Drop for CoalescingStore<T> {
    fn drop(&mut self) {
        self.wake.take();
        if let Some(worker) = self.worker.take() {
            let _joined = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn coalescing_store_flush_and_flush_by_bypass_retry_cooldown() -> io::Result<()> {
        let attempts = Arc::new(AtomicUsize::new(0));
        let fail_first = Arc::new(AtomicBool::new(true));
        let saved = Arc::new(Mutex::new(Vec::new()));
        let attempts_worker = Arc::clone(&attempts);
        let fail_worker = Arc::clone(&fail_first);
        let saved_worker = Arc::clone(&saved);

        let mut store = CoalescingStore::spawn(
            "bonsai-chat-coalescing-test",
            "Coalescing store worker stopped.",
            Some("init".to_owned()),
            Some(Duration::from_secs(60)),
            move |value| {
                attempts_worker.fetch_add(1, Ordering::AcqRel);
                if fail_worker.swap(false, Ordering::AcqRel) {
                    return Err(io::Error::from_raw_os_error(32));
                }
                if let Ok(mut guard) = saved_worker.lock() {
                    guard.push(value);
                }
                Ok(())
            },
        )?;

        assert!(store.queue("next".to_owned())?);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !store.take_error() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(store.has_pending_retry());
        // Within the 60s cooldown, regular `queue` does not retry or clear pending retry.
        assert!(!store.queue("next".to_owned())?);
        assert!(store.has_pending_retry());
        // `flush` / `flush_by` bypasses the cooldown immediately.
        assert!(store.flush_by(
            "next",
            |latest, candidate| latest == candidate,
            str::to_owned
        )?);
        assert!(!store.has_pending_retry());
        drop(store);

        let recorded = saved.lock().map_err(|_| io::Error::other("poisoned"))?;
        assert_eq!(recorded.as_slice(), &["next".to_owned()]);
        Ok(())
    }
}
