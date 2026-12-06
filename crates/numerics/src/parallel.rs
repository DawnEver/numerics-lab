//! How many threads a factorization may use: [`Parallelism::Serial`] (the default, bit-identical to the
//! sequential kernels) or an explicit thread count run in its OWN rayon pool.
//!
//! Threading is an OPTION, never the default: on the sparse direct path it was measured slower below
//! a crossover (see `linear::direct`), so a caller selects it with a count it has measured for its
//! machine. A count of 0 ("as many as there are cores") is refused by name: a thread count is a
//! declaration of the caller's, never inferred here.

use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;

use faer::Par;
use rayon::{ThreadPool, ThreadPoolBuilder};

/// Why [`Parallelism::threads`] refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParallelismError {
    /// A thread count of 0 was asked for.
    ZeroThreads,
    /// rayon could not build the pool (the OS refused a thread).
    Pool(String),
}

impl fmt::Display for ParallelismError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroThreads => write!(
                f,
                "a thread count of 0 is refused: name an explicit count >= 1 \
                 (door: Parallelism::Serial for the sequential kernel)"
            ),
            Self::Pool(e) => write!(f, "the thread pool could not be built: {e}"),
        }
    }
}

impl std::error::Error for ParallelismError {}

/// The parallelism of one factorization.
#[derive(Clone, Default)]
pub enum Parallelism {
    /// Sequential kernels (`Par::Seq`): the default, bit-identical to the pre-option behavior.
    #[default]
    Serial,
    /// `faer`'s rayon kernels on a dedicated pool of exactly `threads` workers.
    Threads {
        /// The worker count (>= 1).
        threads: NonZeroUsize,
        /// The pool the kernels run in, so the count is a fact rather than a hint to the global pool.
        pool: Arc<ThreadPool>,
    },
}

impl fmt::Debug for Parallelism {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serial => write!(f, "Serial"),
            Self::Threads { threads, .. } => write!(f, "Threads({threads})"),
        }
    }
}

impl Parallelism {
    /// A dedicated pool of `threads` workers.
    ///
    /// # Errors
    /// [`ParallelismError::ZeroThreads`] for 0, [`ParallelismError::Pool`] when rayon cannot spawn.
    pub fn threads(threads: usize) -> Result<Self, ParallelismError> {
        let threads = NonZeroUsize::new(threads).ok_or(ParallelismError::ZeroThreads)?;
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .build()
            .map_err(|e| ParallelismError::Pool(e.to_string()))?;
        Ok(Self::Threads {
            threads,
            pool: Arc::new(pool),
        })
    }

    /// The worker count: 1 for [`Self::Serial`].
    #[must_use]
    pub fn thread_count(&self) -> usize {
        match self {
            Self::Serial => 1,
            Self::Threads { threads, .. } => threads.get(),
        }
    }

    /// Run `work` with the matching `faer` [`Par`], inside the dedicated pool when threaded.
    pub fn run<R: Send>(&self, work: impl FnOnce(Par) -> R + Send) -> R {
        match self {
            Self::Serial => work(Par::Seq),
            Self::Threads { threads, pool } => pool.install(|| work(Par::Rayon(*threads))),
        }
    }
}
