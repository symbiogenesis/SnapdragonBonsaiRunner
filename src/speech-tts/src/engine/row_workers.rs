//! Bounded, reusable projection workers with synchronous borrowed row jobs.
#![forbid(unsafe_code)]

use std::{cell::RefCell, io};

use bonsai_windows_process::RowWorkerPool;

thread_local! {
    // The serving thread owns its team through voice/model switches. Dropping
    // that thread or changing its parallel team size releases the old workers.
    static TEAM: RefCell<Option<CachedTeam>> = const { RefCell::new(None) };
    static IN_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct WorkerFlagGuard(bool);

impl WorkerFlagGuard {
    fn enter() -> Self {
        Self(IN_WORKER.with(|flag| flag.replace(true)))
    }
}

impl Drop for WorkerFlagGuard {
    fn drop(&mut self) {
        IN_WORKER.with(|flag| flag.set(self.0));
    }
}

enum CachedTeam {
    Ready(OwnedTeam),
    Unavailable(usize),
}

impl CachedTeam {
    fn get_or_build(slot: &mut Option<Self>, requested: usize) -> Option<&OwnedTeam> {
        // Polonius lets a warm hit lend the cached team directly while a
        // rebuild ends the borrow to drop the old workers before spawning.
        if let Some(cached) = slot.as_ref() {
            match cached {
                Self::Ready(team) if team.worker_count() >= requested => return Some(team),
                Self::Unavailable(count) if *count == requested => return None,
                Self::Ready(_) | Self::Unavailable(_) => {}
            }
        }
        // Release the old team only when growing beyond its worker count
        // or changing unavailable fallback requests, keeping warm larger pools.
        *slot = None;
        match slot.insert(
            OwnedTeam::build(requested).map_or_else(|_| Self::Unavailable(requested), Self::Ready),
        ) {
            Self::Ready(team) => Some(team),
            Self::Unavailable(_) => None,
        }
    }
}

struct OwnedTeam {
    pool: RowWorkerPool,
    worker_count: usize,
}

impl OwnedTeam {
    const fn worker_count(&self) -> usize {
        self.worker_count
    }

    fn build(worker_count: usize) -> io::Result<Self> {
        Ok(Self {
            pool: RowWorkerPool::new(worker_count, "tts-row")?,
            worker_count,
        })
    }
}

pub(super) fn run<F>(out: &mut [f32], worker_count: usize, compute_slice: &F)
where
    F: Fn(usize, &mut [f32]) + Sync + ?Sized,
{
    let requested = worker_count.clamp(1, 18);
    let alignment = if out.len() >= requested.saturating_mul(8) {
        8
    } else {
        1
    };
    run_aligned(out, worker_count, alignment, compute_slice);
}

// Frame/channel kernels must keep their indivisible output groups together.
// Reuse the projection team instead of creating another pool or per-call threads.
#[expect(
    clippy::redundant_pub_crate,
    reason = "Share aligned jobs with the sibling codec without exposing the worker module outside this crate."
)]
pub(crate) fn run_aligned<F>(
    out: &mut [f32],
    worker_count: usize,
    alignment: usize,
    compute_slice: &F,
) where
    F: Fn(usize, &mut [f32]) + Sync + ?Sized,
{
    if out.len() < 4 {
        compute_slice(0, out);
        return;
    }
    run_slice_aligned(out, worker_count, alignment, compute_slice);
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Share generic aligned slice jobs within the speech crate without exposing the worker module."
)]
pub(crate) fn run_slice_aligned<T: Send, F>(
    out: &mut [T],
    worker_count: usize,
    alignment: usize,
    compute_slice: &F,
) where
    F: Fn(usize, &mut [T]) + Sync + ?Sized,
{
    let requested = worker_count.clamp(1, 18);
    if requested <= 1 || out.len() < 2 || IN_WORKER.with(std::cell::Cell::get) {
        compute_slice(0, out);
        return;
    }
    let alignment = alignment.max(1).min(out.len());
    let groups = out.len().div_ceil(alignment);
    if groups < 2 {
        compute_slice(0, out);
        return;
    }

    let completed = TEAM.with(|slot| {
        let Ok(mut team) = slot.try_borrow_mut() else {
            return false;
        };
        let Some(team) = CachedTeam::get_or_build(&mut team, requested) else {
            return false;
        };
        let run = |offset: usize, slice: &mut [T]| {
            let _guard = WorkerFlagGuard::enter();
            compute_slice(offset, slice);
        };
        team.pool.run_slice_aligned(out, requested, alignment, &run);
        true
    });
    if !completed {
        // Thread creation failure never removes speech availability, and no
        // partial job has been submitted before taking this serial fallback.
        compute_slice(0, out);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        io,
        sync::{Barrier, Mutex},
        thread::{self, ThreadId},
    };

    use super::{CachedTeam, OwnedTeam, TEAM, run, run_aligned};

    #[test]
    fn projection_workers_keep_frame_groups_whole_and_cover_partial_tail() {
        for alignment in [0, 1, 4, 16, 64] {
            let ranges = Mutex::new(Vec::new());
            let mut output = [0.0; 53];
            run_aligned(&mut output, 3, alignment, &|offset, rows| {
                let alignment = alignment.max(1);
                assert_eq!(offset % alignment, 0);
                if offset + rows.len() < 53 {
                    assert_eq!(rows.len() % alignment, 0);
                }
                ranges
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((offset, rows.len()));
                for (local, value) in rows.iter_mut().enumerate() {
                    *value = f32::from(u16::try_from(offset + local).unwrap_or(0));
                }
            });
            assert_eq!(
                output,
                std::array::from_fn(|index| f32::from(u16::try_from(index).unwrap_or(0)))
            );
            let mut ranges = ranges
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(!ranges.is_empty() && ranges.len() <= 3);
            ranges.sort_unstable();
            assert_eq!(ranges[0].0, 0);
            for [left, right] in ranges.array_windows() {
                assert_eq!(left.0 + left.1, right.0);
            }
            assert_eq!(ranges.last().map(|(start, len)| start + len), Some(53));
        }
    }

    #[test]
    fn projection_workers_reuse_threads_and_cover_uneven_rows() -> io::Result<()> {
        fn team_ids() -> io::Result<HashSet<ThreadId>> {
            let barrier = Barrier::new(4);
            let ids = Mutex::new(HashSet::new());
            let mut rows = [0.0; 16];
            run(&mut rows, 4, &|_, output| {
                ids.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(thread::current().id());
                barrier.wait();
                output.fill(1.0);
            });
            assert_eq!(rows, [1.0; 16]);
            ids.into_inner()
                .map_err(|_| io::Error::other("Thread IDs poisoned."))
        }

        // Return construction failure before entering a barrier: the public
        // helper's serial fallback must never make this control hang.
        let team = OwnedTeam::build(4)?;
        TEAM.with(|slot| *slot.borrow_mut() = Some(CachedTeam::Ready(team)));
        let first = team_ids()?;
        assert_eq!(first.len(), 4);
        assert_eq!(first, team_ids()?);
        let mut rows = [0.0; 17];
        run(&mut rows, 4, &|offset, output| {
            for (index, value) in output.iter_mut().enumerate() {
                *value = f32::from(u16::try_from(offset + index).unwrap_or(0));
            }
        });
        assert_eq!(
            rows,
            std::array::from_fn(|index| { f32::from(u16::try_from(index).unwrap_or(0)) })
        );
        Ok(())
    }

    #[test]
    fn projection_workers_handle_nested_and_serial_jobs() {
        let mut rows = [0.0; 9];
        run(&mut rows, 3, &|offset, output| {
            let mut nested = [0.0; 5];
            run(&mut nested, 3, &|start, nested_output| {
                assert_eq!(start, 0);
                nested_output.fill(2.0);
            });
            assert_eq!(nested, [2.0; 5]);
            for (index, value) in output.iter_mut().enumerate() {
                *value = f32::from(u16::try_from(offset + index).unwrap_or(0));
            }
        });
        assert_eq!(rows, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        run(&mut rows, 1, &|offset, output| {
            assert_eq!(offset, 0);
            output.fill(3.0);
        });
        assert_eq!(rows, [3.0; 9]);

        TEAM.with(|slot| *slot.borrow_mut() = Some(CachedTeam::Unavailable(3)));
        run(&mut rows, 3, &|offset, output| {
            assert_eq!(offset, 0);
            assert_eq!(output.len(), 9);
            output.fill(4.0);
        });
        assert_eq!(rows, [4.0; 9]);
        TEAM.with(|slot| {
            assert!(matches!(*slot.borrow(), Some(CachedTeam::Unavailable(3))));
        });
    }

    #[test]
    fn projection_workers_retain_pool_across_smaller_slices_and_group_counts() -> io::Result<()> {
        fn team_ids(worker_count: usize) -> io::Result<HashSet<ThreadId>> {
            let barrier = Barrier::new(worker_count);
            let ids = Mutex::new(HashSet::new());
            let mut rows = vec![0.0_f32; worker_count * 4];
            run(&mut rows, worker_count, &|_, output| {
                ids.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(thread::current().id());
                barrier.wait();
                output.fill(1.0);
            });
            ids.into_inner()
                .map_err(|_| io::Error::other("Thread IDs poisoned."))
        }

        let team = OwnedTeam::build(8)?;
        TEAM.with(|slot| *slot.borrow_mut() = Some(CachedTeam::Ready(team)));
        let initial = team_ids(8)?;
        assert_eq!(initial.len(), 8);

        for alignment in [2_usize, 4] {
            let mut small = [0.0_f32; 6];
            let seen = Mutex::new(HashSet::new());
            run_aligned(&mut small, 8, alignment, &|offset, slice| {
                seen.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(thread::current().id());
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = f32::from(u16::try_from(offset + i).unwrap_or(0));
                }
            });
            assert_eq!(small, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
            let seen = seen
                .into_inner()
                .map_err(|_| io::Error::other("Seen IDs poisoned."))?;
            assert!(seen.is_subset(&initial));
        }

        assert_eq!(team_ids(8)?, initial);
        Ok(())
    }

    #[test]
    fn worker_flag_guard_restores_tls_flag_on_unwind() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        assert!(!super::IN_WORKER.with(std::cell::Cell::get));
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _guard = super::WorkerFlagGuard::enter();
            assert!(super::IN_WORKER.with(std::cell::Cell::get));
            std::panic::resume_unwind(Box::new("worker panic"));
        }));
        assert!(unwound.is_err());
        assert!(!super::IN_WORKER.with(std::cell::Cell::get));
    }

    #[test]
    fn nested_run_aligned_runs_inline_without_reentering_pool() {
        let mut outer = [0.0_f32; 16];
        run_aligned(&mut outer, 4, 4, &|outer_offset, outer_chunk| {
            assert!(super::IN_WORKER.with(std::cell::Cell::get));
            run_aligned(outer_chunk, 4, 2, &|inner_offset, inner_chunk| {
                for (i, slot) in inner_chunk.iter_mut().enumerate() {
                    let val = outer_offset + inner_offset + i + 1;
                    *slot = f32::from(u16::try_from(val).unwrap_or(0));
                }
            });
        });
        let expected: Vec<f32> = (1_u16..=16).map(f32::from).collect();
        assert_eq!(&outer[..], &expected[..]);
        assert!(!super::IN_WORKER.with(std::cell::Cell::get));
    }

    #[test]
    fn run_aligns_chunks_to_eight_when_rows_at_least_eight_per_worker() {
        let mut rows = [0.0_f32; 37];
        let ranges = Mutex::new(Vec::new());
        run(&mut rows, 4, &|offset, slice| {
            assert_eq!(offset % 8, 0);
            if offset + slice.len() < 37 {
                assert_eq!(slice.len() % 8, 0);
            }
            ranges
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((offset, slice.len()));
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = f32::from(u16::try_from(offset + i).unwrap_or(0));
            }
        });
        let expected: Vec<f32> = (0_u16..37).map(f32::from).collect();
        assert_eq!(&rows[..], &expected[..]);
        let mut ranges = ranges
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ranges.sort_unstable();
        assert_eq!(ranges[0].0, 0);
        for [left, right] in ranges.array_windows() {
            assert_eq!(left.0 + left.1, right.0);
        }
        assert_eq!(ranges.last().map(|(s, l)| s + l), Some(37));

        let mut small = [0.0_f32; 31];
        run(&mut small, 4, &|offset, slice| {
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot = f32::from(u16::try_from(offset + i).unwrap_or(0));
            }
        });
        let expected_small: Vec<f32> = (0_u16..31).map(f32::from).collect();
        assert_eq!(&small[..], &expected_small[..]);
    }
}
