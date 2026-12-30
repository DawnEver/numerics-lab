//! The modal extractor's heap against its basis: a counting allocator (unsafe, so outside the crate's
//! `forbid(unsafe_code)`) measures the peak of one extraction per thread.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]

use numerics::modes::{nearest, ModesError, ModesOptions};
use numerics::sparse::{Coo, Csr};

fn diagonal(values: Vec<f64>) -> Csr {
    let n = values.len();
    let indices: Vec<_> = (0..n as u32).collect();
    Coo::from_triplets(n, n, indices.clone(), indices, values)
        .unwrap()
        .to_csr()
        .unwrap()
}

/// Heap bytes live and the peak since the last [`heap::reset`], counted per thread so parallel tests do not mix.
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    pub struct Counting;

    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        static PEAK: Cell<isize> = const { Cell::new(0) };
        static LARGEST: Cell<isize> = const { Cell::new(0) };
    }

    fn add(bytes: isize) {
        let _ = LARGEST.try_with(|l| l.set(l.get().max(bytes)));
        let _ = LIVE.try_with(|live| {
            let now = live.get() + bytes;
            live.set(now);
            let _ = PEAK.try_with(|peak| peak.set(peak.get().max(now)));
        });
    }

    // SAFETY: every call forwards to `System` unchanged; the counters are allocation-free thread-local cells.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            add(layout.size() as isize);
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            add(-(layout.size() as isize));
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            add(new_size as isize - layout.size() as isize);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    /// Start a measurement: the peak is reset to the bytes live now, which are returned.
    pub fn reset() -> isize {
        let live = LIVE.with(Cell::get);
        PEAK.with(|peak| peak.set(live));
        LARGEST.with(|l| l.set(0));
        live
    }

    pub fn largest() -> isize {
        LARGEST.with(Cell::get)
    }

    pub fn peak() -> isize {
        PEAK.with(Cell::get)
    }
}

/// The extractor's heap follows `n * capacity`, never the restart count: a run of 24 cycles peaks where a run of 3
/// does (Ada job 9281523 died with 256 allowed restarts at n = 462,689, capacity 240).
#[test]
fn extraction_memory_follows_the_basis_not_the_restarts() {
    let side = 10;
    let n = side * side * side;
    let idx = |i: usize, j: usize, l: usize| (i * side + j) * side + l;
    let mut coo = Coo::new(n, n);
    for i in 0..side {
        for j in 0..side {
            for l in 0..side {
                let r = idx(i, j, l) as u32;
                coo.push(r, r, 6.0).unwrap();
                for (di, dj, dl) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                    let (a, b, c) = (i + di, j + dj, l + dl);
                    if a < side && b < side && c < side {
                        let s = idx(a, b, c) as u32;
                        coo.push(r, s, -1.0).unwrap();
                        coo.push(s, r, -1.0).unwrap();
                    }
                }
            }
        }
    }
    let k = coo.to_csr().unwrap();
    let m = diagonal(vec![1.0; n]);
    let capacity = 60;
    let run = |restarts: usize| {
        let opts = ModesOptions {
            min_capacity: 0,
            capacity_factor: capacity / 12,
            max_restarts: restarts,
            stall_restarts: usize::MAX,
            residual_rtol: 0.0,
            roundoff_factor: 0.0,
            ..ModesOptions::default()
        };
        let before = heap::reset();
        let outcome = nearest(&k, &m, 10, 0.5, &opts);
        assert!(
            matches!(outcome, Err(ModesError::Uncertified { .. })),
            "{outcome:?}"
        );
        heap::peak() - before
    };
    for r in [24, 3, 1, 24] {
        eprintln!(
            "restarts {r}: peak {:.1} columns",
            run(r) as f64 / (n * 8) as f64
        );
    }
    let short = run(3);
    let long = run(24);
    let column = (n * 8) as f64;
    eprintln!(
        "n {n} capacity {capacity}: peak {:.1} columns after 3 cycles, {:.1} after 24",
        short as f64 / column,
        long as f64 / column
    );
    assert!(
        long as f64 <= 1.05 * short as f64,
        "the peak grew with the restarts: {short} -> {long}"
    );
}

fn laplacian(side: usize) -> Csr {
    let n = side * side * side;
    let idx = |i: usize, j: usize, l: usize| (i * side + j) * side + l;
    let mut coo = Coo::new(n, n);
    for i in 0..side {
        for j in 0..side {
            for l in 0..side {
                let r = idx(i, j, l) as u32;
                coo.push(r, r, 6.0).unwrap();
                for (di, dj, dl) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                    let (a, b, c) = (i + di, j + dj, l + dl);
                    if a < side && b < side && c < side {
                        let s = idx(a, b, c) as u32;
                        coo.push(r, s, -1.0).unwrap();
                        coo.push(s, r, -1.0).unwrap();
                    }
                }
            }
        }
    }
    coo.to_csr().unwrap()
}

/// The first extraction on a thread allocates ONE extra block once (60 MiB on a 30 MiB-L3 box: a cache-sized
/// per-thread scratch, kept until the thread ends); its size does not follow `n`, so the first-call excess over the
/// steady peak is the same at n = 1000 and n = 4096, and it is not what killed plane_wave_duct x8.
#[test]
fn first_extraction_excess_is_constant_in_n() {
    let excess = |side: usize| {
        std::thread::spawn(move || {
            let k = laplacian(side);
            let n = side * side * side;
            let m = diagonal(vec![1.0; n]);
            let opts = ModesOptions {
                min_capacity: 0,
                capacity_factor: 5,
                max_restarts: 1,
                stall_restarts: usize::MAX,
                residual_rtol: 0.0,
                roundoff_factor: 0.0,
                ..ModesOptions::default()
            };
            let mut peaks = [0isize; 2];
            for peak in &mut peaks {
                let before = heap::reset();
                let _ = nearest(&k, &m, 10, 0.5, &opts);
                *peak = heap::peak() - before;
            }
            eprintln!(
                "n {n}: first {} B, steady {} B, largest steady block {} B",
                peaks[0],
                peaks[1],
                heap::largest()
            );
            peaks[0] - peaks[1]
        })
        .join()
        .unwrap()
    };
    let (small, large) = (excess(10), excess(16));
    assert!(
        (small - large).abs() <= 1 << 20,
        "the first-call excess follows n: {small} B at n 1000, {large} B at n 4096"
    );
}
