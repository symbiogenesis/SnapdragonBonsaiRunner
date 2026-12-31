//! Spin-then-park worker pool assigning one chunk per active worker, including the caller.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::io;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn wait_unpoisoned<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard)
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) const MAX_POOL_WORKERS: usize = 32;
const SPIN_ITERATIONS: usize = 12_288;

#[repr(align(64))]
struct CachePadded<T>(T);

#[repr(align(128))]
struct WorkerWakeSlot {
    wake_gen: AtomicUsize,
    parked: AtomicBool,
    park_mutex: Mutex<()>,
    park_cv: Condvar,
}

impl WorkerWakeSlot {
    fn new() -> Self {
        Self {
            wake_gen: AtomicUsize::new(0),
            parked: AtomicBool::new(false),
            park_mutex: Mutex::new(()),
            park_cv: Condvar::new(),
        }
    }
}

thread_local! {
    static IN_ROW_POOL: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone, Copy)]
struct ChunkDesc {
    offset: usize,
    ptr: *mut u8,
    len: usize,
}

impl Default for ChunkDesc {
    fn default() -> Self {
        Self {
            offset: 0,
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

type DispatchFn = unsafe fn(*const (), usize, *mut u8, usize);

#[derive(Clone, Copy)]
struct TaskPtr {
    call: DispatchFn,
    env: *const (),
}

impl Default for TaskPtr {
    fn default() -> Self {
        unsafe fn noop(_: *const (), _: usize, _: *mut u8, _: usize) {}
        Self {
            call: noop,
            env: std::ptr::null(),
        }
    }
}

unsafe fn call_closure<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    env: *const (),
    offset: usize,
    ptr: *mut u8,
    len: usize,
) {
    // SAFETY: `env` points to the caller-owned `F` which remains live until
    // `ScopeGuard::drop` confirms every active worker updated `done_gen`.
    let func = unsafe { &*env.cast::<F>() };
    // SAFETY: `ptr..ptr + len` is a valid, properly aligned, disjoint mutable
    // sub-slice of `&mut [T]` held live through `ScopeGuard::drop`.
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<T>(), len) };
    func(offset, slice);
}

struct Shared {
    worker_count: usize,
    spin_iterations: usize,
    shutdown: AtomicBool,
    has_panic: AtomicBool,
    next_gen: CachePadded<AtomicUsize>,
    done_gen: [CachePadded<AtomicUsize>; MAX_POOL_WORKERS],
    done_waiting: CachePadded<AtomicBool>,
    wake_slots: [WorkerWakeSlot; MAX_POOL_WORKERS],
    done_mutex: Mutex<()>,
    done_cv: Condvar,
    dispatch_mutex: Mutex<()>,
    panic_slot: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    task: UnsafeCell<TaskPtr>,
    chunks: [UnsafeCell<ChunkDesc>; MAX_POOL_WORKERS],
}

// SAFETY: The dispatch mutex serializes coordinators. Each active worker has
// one chunk with a disjoint mutable sub-slice. A release store to its `wake_gen`
// publishes the task and chunk to the worker's acquire load or fence. `ScopeGuard`
// keeps stack data alive until every active background worker releases completion
// in `done_gen`.
unsafe impl Send for Shared {}

// SAFETY: See `Send` contract above; all concurrent mutations happen through
// atomics, mutexes, or disjoint worker-owned chunk slots.
unsafe impl Sync for Shared {}

impl Shared {
    fn new(worker_count: usize, spin_iterations: usize) -> Self {
        Self {
            worker_count,
            spin_iterations,
            shutdown: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            next_gen: CachePadded(AtomicUsize::new(0)),
            done_gen: std::array::from_fn(|_| CachePadded(AtomicUsize::new(0))),
            done_waiting: CachePadded(AtomicBool::new(false)),
            wake_slots: std::array::from_fn(|_| WorkerWakeSlot::new()),
            done_mutex: Mutex::new(()),
            done_cv: Condvar::new(),
            dispatch_mutex: Mutex::new(()),
            panic_slot: Mutex::new(None),
            task: UnsafeCell::new(TaskPtr::default()),
            chunks: std::array::from_fn(|_| UnsafeCell::new(ChunkDesc::default())),
        }
    }

    #[cfg(test)]
    fn parked_worker_count(&self) -> usize {
        self.wake_slots[1..self.worker_count]
            .iter()
            .filter(|slot| slot.parked.load(Ordering::Acquire))
            .count()
    }

    #[inline]
    fn run_chunk(&self, task: TaskPtr, idx: usize) {
        // SAFETY: The coordinator initialized `idx < chunk_count` before
        // publishing this generation. Only the worker assigned to `idx` runs it.
        let desc = unsafe { *self.chunks[idx].get() };
        if desc.len == 0 {
            return;
        }
        // SAFETY: `task.call` was paired with `&F` (`task.env`) and `desc.ptr..desc.ptr + desc.len`
        // from `&mut [T]`, kept live and immutable across all workers for the active scope.
        unsafe { (task.call)(task.env, desc.offset, desc.ptr, desc.len) };
    }
}

fn worker_loop(shared: &Shared, worker_id: usize) {
    IN_ROW_POOL.with(|flag| flag.set(true));
    let slot = &shared.wake_slots[worker_id];
    let mut last_gen = 0_usize;
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        let mut current_gen = slot.wake_gen.load(Ordering::Acquire);
        if current_gen == last_gen {
            for _ in 0..shared.spin_iterations {
                if shared.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                if slot.wake_gen.load(Ordering::Relaxed) != last_gen {
                    current_gen = slot.wake_gen.load(Ordering::Acquire);
                    break;
                }
                std::hint::spin_loop();
            }
        }
        if current_gen == last_gen {
            let mut guard = lock_unpoisoned(&slot.park_mutex);
            slot.parked.store(true, Ordering::Release);
            std::sync::atomic::fence(Ordering::SeqCst);
            while !shared.shutdown.load(Ordering::Relaxed) {
                current_gen = slot.wake_gen.load(Ordering::Relaxed);
                if current_gen != last_gen {
                    std::sync::atomic::fence(Ordering::Acquire);
                    break;
                }
                guard = wait_unpoisoned(&slot.park_cv, guard);
            }
            slot.parked.store(false, Ordering::Release);
            drop(guard);
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
        }
        last_gen = current_gen;
        // SAFETY: `task` was published prior to incrementing `wake_gen` and
        // stays valid until every active worker publishes `done_gen == current_gen`.
        let task = unsafe { *shared.task.get() };
        let result =
            std::panic::catch_unwind(AssertUnwindSafe(|| shared.run_chunk(task, worker_id)));
        if let Err(payload) = result {
            let mut panic_guard = lock_unpoisoned(&shared.panic_slot);
            if panic_guard.is_none() {
                *panic_guard = Some(payload);
            }
            shared.has_panic.store(true, Ordering::Release);
        }
        shared.done_gen[worker_id]
            .0
            .store(current_gen, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        if shared.done_waiting.0.load(Ordering::Relaxed) {
            let _done_guard = lock_unpoisoned(&shared.done_mutex);
            shared.done_cv.notify_all();
        }
    }
}

struct ScopeGuard<'a> {
    shared: &'a Shared,
    previous_in_pool: bool,
    gen_id: usize,
    active_workers: usize,
}

impl Drop for ScopeGuard<'_> {
    fn drop(&mut self) {
        let mut idx = 1_usize;
        for _ in 0..self.shared.spin_iterations {
            while idx < self.active_workers
                && self.shared.done_gen[idx].0.load(Ordering::Acquire) == self.gen_id
            {
                idx += 1;
            }
            if idx == self.active_workers {
                break;
            }
            std::hint::spin_loop();
        }
        if idx < self.active_workers {
            let mut guard = lock_unpoisoned(&self.shared.done_mutex);
            self.shared.done_waiting.0.store(true, Ordering::SeqCst);
            while idx < self.active_workers {
                if self.shared.done_gen[idx].0.load(Ordering::SeqCst) == self.gen_id {
                    idx += 1;
                } else {
                    guard = wait_unpoisoned(&self.shared.done_cv, guard);
                }
            }
            self.shared.done_waiting.0.store(false, Ordering::Release);
        }
        IN_ROW_POOL.with(|flag| flag.set(self.previous_in_pool));
        if self.shared.has_panic.load(Ordering::Acquire) {
            self.shared.has_panic.store(false, Ordering::Release);
            let panic_payload = lock_unpoisoned(&self.shared.panic_slot).take();
            if !std::thread::panicking()
                && let Some(payload) = panic_payload
            {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

pub(crate) struct NativeRowWorkerPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl NativeRowWorkerPool {
    pub(crate) fn in_worker() -> bool {
        IN_ROW_POOL.with(Cell::get)
    }

    pub(crate) fn new(worker_count: usize, name_prefix: &str) -> io::Result<Self> {
        Self::new_with_spin(worker_count, name_prefix, SPIN_ITERATIONS)
    }

    fn new_with_spin(
        worker_count: usize,
        name_prefix: &str,
        spin_iterations: usize,
    ) -> io::Result<Self> {
        let count = worker_count.clamp(1, MAX_POOL_WORKERS);
        let shared = Arc::new(Shared::new(count, spin_iterations));
        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(count.saturating_sub(1)),
        };
        for idx in 1..count {
            let worker_shared = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("{name_prefix}-{idx}"))
                .spawn(move || worker_loop(&worker_shared, idx))?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    pub(crate) fn worker_count(&self) -> usize {
        self.shared.worker_count
    }

    pub(crate) fn run_aligned<F>(
        &self,
        out: &mut [f32],
        active_workers: usize,
        alignment: usize,
        compute: &F,
    ) where
        F: Fn(usize, &mut [f32]) + Sync + ?Sized,
    {
        self.run_slice_aligned(out, active_workers, alignment, compute);
    }

    pub(crate) fn run_slice_aligned<T: Send, F>(
        &self,
        out: &mut [T],
        active_workers: usize,
        alignment: usize,
        compute: &F,
    ) where
        F: Fn(usize, &mut [T]) + Sync + ?Sized,
    {
        if out.is_empty() {
            return;
        }
        let nested = Self::in_worker();
        let active = active_workers.clamp(1, self.shared.worker_count);
        let align = alignment.max(1).min(out.len());
        let groups = out.len().div_ceil(align);
        if nested || active <= 1 || groups < 2 {
            compute(0, out);
            return;
        }

        let target_chunks = active.min(groups);
        let dispatch = lock_unpoisoned(&self.shared.dispatch_mutex);
        // Idle workers can retain any earlier wake or completion token. Switch
        // to serial work if the counter is ever exhausted to avoid reusing one.
        let generation = &self.shared.next_gen.0;
        let Some(next_gen) = generation.load(Ordering::Relaxed).checked_add(1) else {
            drop(dispatch);
            compute(0, out);
            return;
        };
        generation.store(next_gen, Ordering::Relaxed);
        let base_groups = groups / target_chunks;
        let extra_chunks = groups % target_chunks;
        let mut rest = out;
        let mut chunk_count = 0_usize;
        let mut offset = 0_usize;
        for idx in 0..target_chunks {
            let chunk_groups = base_groups + usize::from(idx < extra_chunks);
            let take = (chunk_groups * align).min(rest.len());
            if take == 0 {
                break;
            }
            let (sub, tail) = rest.split_at_mut(take);
            rest = tail;
            // SAFETY: The dispatch mutex gives the coordinator sole access to
            // these slots until it wakes the workers. Prior work has completed.
            unsafe {
                *self.shared.chunks[chunk_count].get() = ChunkDesc {
                    offset,
                    ptr: sub.as_mut_ptr().cast::<u8>(),
                    len: sub.len(),
                };
            }
            offset += take;
            chunk_count += 1;
        }

        let previous_in_pool = IN_ROW_POOL.with(|flag| {
            let prev = flag.get();
            flag.set(true);
            prev
        });

        let task = TaskPtr {
            call: call_closure::<T, &F>,
            env: (&raw const compute).cast::<()>(),
        };
        // SAFETY: Previous generation completed across all workers.
        unsafe { *self.shared.task.get() = task };

        let active_slots = &self.shared.wake_slots[1..chunk_count];
        let _guard = ScopeGuard {
            shared: &self.shared,
            previous_in_pool,
            gen_id: next_gen,
            active_workers: chunk_count,
        };

        for slot in active_slots {
            slot.wake_gen.store(next_gen, Ordering::Release);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        for slot in active_slots {
            if slot.parked.load(Ordering::Relaxed) {
                let _park = lock_unpoisoned(&slot.park_mutex);
                slot.park_cv.notify_one();
            }
        }

        self.shared.run_chunk(task, 0);
    }

    pub(crate) fn try_run_aligned<F>(
        &self,
        out: &mut [f32],
        active_workers: usize,
        alignment: usize,
        compute: &F,
    ) -> io::Result<()>
    where
        F: Fn(usize, &mut [f32]) -> io::Result<()> + Sync + ?Sized,
    {
        let failure: Mutex<Option<(usize, io::Error)>> = Mutex::new(None);
        self.run_aligned(out, active_workers, alignment, &|offset, slice| {
            if let Err(error) = compute(offset, slice) {
                let mut guard = lock_unpoisoned(&failure);
                if guard.as_ref().is_none_or(|(prev, _)| offset < *prev) {
                    *guard = Some((offset, error));
                }
            }
        });
        match failure
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for NativeRowWorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for slot in &self.shared.wake_slots[1..self.shared.worker_count] {
            if slot.parked.load(Ordering::SeqCst) {
                let _guard = lock_unpoisoned(&slot.park_mutex);
                slot.park_cv.notify_one();
            }
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_hot_atomics_are_cache_line_padded() {
        assert_eq!(align_of::<CachePadded<AtomicUsize>>(), 64);
        assert_eq!(align_of::<CachePadded<AtomicBool>>(), 64);
        assert_eq!(align_of::<WorkerWakeSlot>(), 128);
    }

    #[test]
    fn partial_active_workers_and_park_wake_cycles_complete_accurately() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new_with_spin(8, "test-partial-row", 64)?;
        let mut out = vec![0.0_f32; 128];
        for active in [1_usize, 2, 3, 5, 8, 2, 4] {
            out.fill(0.0);
            pool.run_aligned(&mut out, active, 4, &|offset, slice| {
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = u16::try_from(offset + i + active).map_or(0.0, f32::from);
                }
            });
            for (idx, &val) in out.iter().enumerate() {
                let expected = u16::try_from(idx + active).map_or(0.0, f32::from);
                assert_eq!(val.to_bits(), expected.to_bits());
            }
        }
        // Let workers park, then wake only a subset.
        let park_deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
        while pool.shared.parked_worker_count() < 7 && std::time::Instant::now() < park_deadline {
            std::thread::yield_now();
        }
        out.fill(0.0);
        pool.run_aligned(&mut out, 2, 8, &|offset, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = u16::try_from(offset + i + 10).map_or(0.0, f32::from);
            }
        });
        for (idx, &val) in out.iter().enumerate() {
            let expected = u16::try_from(idx + 10).map_or(0.0, f32::from);
            assert_eq!(val.to_bits(), expected.to_bits());
        }
        Ok(())
    }

    #[test]
    fn worker_panic_sets_has_panic_and_recovers_cleanly() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new(4, "test-panic-row")?;
        let coordinator_id = std::thread::current().id();
        let mut out = vec![0.0_f32; 32];
        // Warm up workers so they are spinning, then force a background worker to run a chunk and panic.
        pool.run_aligned(&mut out, 4, 8, &|_, _| {});
        // Worker-only panic: coordinator returns normally into ScopeGuard::drop and resumes the worker panic.
        let worker_res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let shared_panic = &pool.shared.has_panic;
            pool.run_aligned(&mut out, 4, 8, &|offset, _slice| {
                if std::thread::current().id() == coordinator_id {
                    let deadline =
                        std::time::Instant::now() + std::time::Duration::from_millis(200);
                    while !shared_panic.load(Ordering::Acquire)
                        && std::time::Instant::now() < deadline
                    {
                        std::thread::yield_now();
                    }
                } else {
                    assert!(
                        std::thread::current().id() == coordinator_id,
                        "deliberate worker panic at offset {offset}"
                    );
                }
            });
        }));
        assert!(worker_res.is_err());
        assert!(!pool.shared.has_panic.load(Ordering::Acquire));

        // Coordinator + worker panic: ScopeGuard::drop still clears has_panic/panic_slot when unwinding.
        let coord_res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.run_aligned(&mut out, 4, 8, &|offset, _slice| {
                assert!(offset == 0, "deliberate panic at offset {offset}");
            });
        }));
        assert!(coord_res.is_err());
        assert!(!pool.shared.has_panic.load(Ordering::Acquire));

        out.fill(0.0);
        pool.run_aligned(&mut out, 4, 8, &|offset, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = u16::try_from(offset + i).map_or(0.0, f32::from);
            }
        });
        for (idx, &val) in out.iter().enumerate() {
            assert_eq!(
                val.to_bits(),
                u16::try_from(idx).map_or(0.0, f32::from).to_bits()
            );
        }
        Ok(())
    }

    #[test]
    fn full_and_partial_teams_keep_the_same_chunk_owners() -> io::Result<()> {
        use std::collections::HashSet;

        let pool = NativeRowWorkerPool::new(4, "test-direct-row")?;
        let coordinator_id = std::thread::current().id();
        let mut out = vec![0_u64; 32];

        let chunk_threads = Mutex::new(Vec::new());
        pool.run_slice_aligned(&mut out, 4, 8, &|offset, slice| {
            lock_unpoisoned(&chunk_threads).push((
                offset,
                slice.len(),
                std::thread::current().id(),
            ));
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = u64::try_from(offset + i).unwrap_or(0) * 3 + 1;
            }
        });
        let mut full = chunk_threads.into_inner().map_err(io::Error::other)?;
        full.sort_by_key(|&(offset, _, _)| offset);
        assert_eq!(full.len(), 4);
        assert_eq!(full[0].2, coordinator_id);
        for (index, &(offset, len, _)) in full.iter().enumerate() {
            assert_eq!((offset, len), (8 * index, 8));
        }
        let unique_threads: HashSet<_> = full.iter().map(|&(_, _, thread)| thread).collect();
        assert_eq!(unique_threads.len(), 4);
        for (idx, &val) in out.iter().enumerate() {
            assert_eq!(val, u64::try_from(idx).unwrap_or(0) * 3 + 1);
        }

        let mut partial = vec![0_u64; 15];
        let partial_threads = Mutex::new(Vec::new());
        pool.run_slice_aligned(&mut partial, 2, 4, &|offset, slice| {
            lock_unpoisoned(&partial_threads).push((
                offset,
                slice.len(),
                std::thread::current().id(),
            ));
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = u64::try_from(offset + i).unwrap_or(0) + 100;
            }
        });
        let mut partial_recorded = partial_threads.into_inner().map_err(io::Error::other)?;
        partial_recorded.sort_by_key(|&(offset, _, _)| offset);
        assert_eq!(
            partial_recorded,
            [(0, 8, coordinator_id), (8, 7, full[1].2)]
        );
        for (idx, &val) in partial.iter().enumerate() {
            assert_eq!(val, u64::try_from(idx).unwrap_or(0) + 100);
        }
        Ok(())
    }

    #[test]
    fn exhausted_generation_keeps_old_tokens_and_runs_on_caller() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new_with_spin(2, "test-generation-exhausted", 0)?;
        pool.shared
            .next_gen
            .0
            .store(usize::MAX - 1, Ordering::Relaxed);
        let mut out = [0; 4];
        pool.run_slice_aligned(&mut out, 2, 1, &|offset, chunk| {
            for (index, slot) in chunk.iter_mut().enumerate() {
                *slot = offset + index + 1;
            }
        });
        assert_eq!(out, [1, 2, 3, 4]);
        assert_eq!(
            pool.shared.done_gen[1].0.load(Ordering::Acquire),
            usize::MAX
        );

        let caller = std::thread::current().id();
        pool.run_slice_aligned(&mut out, 2, 1, &|offset, chunk| {
            assert_eq!(std::thread::current().id(), caller);
            assert_eq!((offset, chunk.len()), (0, 4));
            chunk.fill(5);
        });
        assert_eq!(out, [5; 4]);
        assert_eq!(
            pool.shared.wake_slots[1].wake_gen.load(Ordering::Acquire),
            usize::MAX
        );
        Ok(())
    }

    #[test]
    fn balanced_chunking_uses_all_18_workers_on_1024_elements_aligned_8() -> io::Result<()> {
        use std::collections::HashSet;

        let pool = NativeRowWorkerPool::new(18, "test-18w-balanced")?;
        let mut out = vec![0.0_f32; 1024];
        let chunks: Mutex<Vec<(usize, usize, std::thread::ThreadId)>> = Mutex::new(Vec::new());
        pool.run_aligned(&mut out, 18, 8, &|offset, slice| {
            lock_unpoisoned(&chunks).push((offset, slice.len(), std::thread::current().id()));
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = u16::try_from(offset + i).map_or(0.0, f32::from);
            }
        });

        let mut recorded = lock_unpoisoned(&chunks).clone();
        recorded.sort_by_key(|(offset, _, _)| *offset);
        assert_eq!(recorded.len(), 18);
        let unique_threads: HashSet<_> = recorded.iter().map(|(_, _, tid)| *tid).collect();
        assert_eq!(unique_threads.len(), 18);

        let mut expected_offset = 0_usize;
        for (idx, &(offset, len, _)) in recorded.iter().enumerate() {
            assert_eq!(offset, expected_offset);
            let expected_len = if idx < 2 { 64 } else { 56 };
            assert_eq!(len, expected_len);
            expected_offset += len;
        }
        assert_eq!(expected_offset, 1024);
        for (idx, &val) in out.iter().enumerate() {
            assert_eq!(
                val.to_bits(),
                u16::try_from(idx).map_or(0.0, f32::from).to_bits()
            );
        }
        Ok(())
    }

    #[test]
    fn partial_team_steady_state_keeps_idle_workers_parked() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new_with_spin(16, "test-steady-park", 64)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while pool.shared.parked_worker_count() < 15 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(pool.shared.parked_worker_count(), 15);

        let mut out = vec![0_usize; 96];
        for iter in 0..64_usize {
            out.fill(0);
            pool.run_slice_aligned(&mut out, 6, 16, &|offset, slice| {
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = offset + i + iter;
                }
            });
            for (idx, &val) in out.iter().enumerate() {
                assert_eq!(val, idx + iter);
            }
            for w in 6..16 {
                assert_eq!(
                    pool.shared.wake_slots[w].wake_gen.load(Ordering::Acquire),
                    0
                );
                assert!(pool.shared.wake_slots[w].parked.load(Ordering::Acquire));
            }
        }
        Ok(())
    }

    #[test]
    fn rapid_active_worker_oscillation_completes_accurately() -> io::Result<()> {
        use std::collections::HashSet;

        let pool = NativeRowWorkerPool::new_with_spin(16, "test-oscillate", 64)?;
        let mut out = vec![0_usize; 256];
        let sequence = [1_usize, 6, 8, 16, 2, 6];
        for round in 0..4_usize {
            if round == 2 {
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
                while pool.shared.parked_worker_count() < 15 && std::time::Instant::now() < deadline
                {
                    std::thread::yield_now();
                }
            }
            for (step, &active) in sequence.iter().enumerate() {
                out.fill(0);
                let threads: Mutex<HashSet<std::thread::ThreadId>> = Mutex::new(HashSet::new());
                pool.run_slice_aligned(&mut out, active, 16, &|offset, slice| {
                    lock_unpoisoned(&threads).insert(std::thread::current().id());
                    for (i, slot) in slice.iter_mut().enumerate() {
                        *slot = offset + i + active + step;
                    }
                });
                assert_eq!(lock_unpoisoned(&threads).len(), active);
                for (idx, &val) in out.iter().enumerate() {
                    assert_eq!(val, idx + active + step);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn partial_team_panic_propagates_and_leaves_idle_workers_parked() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new_with_spin(8, "test-partial-panic", 64)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while pool.shared.parked_worker_count() < 7 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(pool.shared.parked_worker_count(), 7);

        let coordinator_id = std::thread::current().id();
        let mut out = vec![0.0_f32; 48];
        let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let shared_panic = &pool.shared.has_panic;
            pool.run_aligned(&mut out, 3, 16, &|offset, _slice| {
                if std::thread::current().id() == coordinator_id {
                    let wait_deadline =
                        std::time::Instant::now() + std::time::Duration::from_millis(200);
                    while !shared_panic.load(Ordering::Acquire)
                        && std::time::Instant::now() < wait_deadline
                    {
                        std::thread::yield_now();
                    }
                } else {
                    assert!(
                        std::thread::current().id() == coordinator_id,
                        "deliberate partial worker panic at {offset}"
                    );
                }
            });
        }));
        assert!(res.is_err());
        assert!(!pool.shared.has_panic.load(Ordering::Acquire));
        for w in 3..8 {
            assert_eq!(
                pool.shared.wake_slots[w].wake_gen.load(Ordering::Acquire),
                0
            );
            assert!(pool.shared.wake_slots[w].parked.load(Ordering::Acquire));
        }
        Ok(())
    }

    #[test]
    fn shutdown_with_mixed_parked_and_spinning_workers_joins_cleanly() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new_with_spin(12, "test-mixed-drop", 64)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while pool.shared.parked_worker_count() < 11 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(pool.shared.parked_worker_count(), 11);

        let mut out = vec![0_usize; 64];
        pool.run_slice_aligned(&mut out, 4, 16, &|offset, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = offset + i;
            }
        });
        for w in 4..12 {
            assert!(pool.shared.wake_slots[w].parked.load(Ordering::Acquire));
        }
        drop(pool);
        Ok(())
    }

    #[test]
    fn dekker_wake_park_stress_zero_spin_completes_every_generation() -> io::Result<()> {
        let pool = NativeRowWorkerPool::new_with_spin(8, "test-dekker-stress", 0)?;
        let mut out = vec![0_usize; 128];
        let active_seq = [8_usize, 2, 7, 4, 8, 3, 6, 1];
        for iter in 0..600_usize {
            let active = active_seq[iter % active_seq.len()];
            out.fill(0);
            pool.run_slice_aligned(&mut out, active, 8, &|offset, slice| {
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = offset + i + iter * 17 + active;
                }
            });
            for (idx, &val) in out.iter().enumerate() {
                assert_eq!(val, idx + iter * 17 + active, "iter={iter} idx={idx}");
            }
        }
        Ok(())
    }
}
