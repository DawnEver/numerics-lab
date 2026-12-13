//! Small DENSE kernels transcribed bit for bit from the BLAS/LAPACK that SciPy and numpy link (OpenBLAS,
//! SKYLAKEX), so a Rust caller reproduces a Python march to the last bit.
//!
//! * [`expm`](fn@expm): `scipy.linalg.expm` (Al-Mohy & Higham 2009), bit-identical up to [`expm::MAX_N`], round-off past it.
//! * [`cholesky`]: a reusable SPD factor with triangular and multi-right-hand-side solves.
//! * [`eigen`]: eigenvalues of a nonsymmetric matrix (Hessenberg QR) and polynomial roots by the companion matrix.
//! * [`least_squares`]: minimum-norm least squares by the SVD, rank-deficient systems included.
//! * [`logm`](fn@logm): the principal real matrix logarithm by inverse scaling and squaring.
//! * [`lapack`]: `np.linalg.solve` (`dgesv`, its reusable [`DenseLu`]) and `np.linalg.cond` (`dgesdd`, `n <= COND_MAX_N`).
//!
//! Moved here from motronics-studio's `core_num` crate on 2026-11-19 (the family's one numerics engine).

pub mod cholesky;
pub mod eigen;
pub mod least_squares;
pub mod logm;
pub mod expm;
pub mod lapack;
pub mod matrix;
pub mod pencil;
mod symmetric_eigen;

pub use cholesky::{CholeskyError, CholeskyOptions, DenseCholesky};
pub use eigen::{eigenvalues, polynomial_roots, EigenError};
pub use expm::{expm, ExpmError, MAX_N as EXPM_BIT_IDENTICAL_MAX_N};
pub use lapack::{cond, solve, solve_backward_checked, CondError, DenseLu, COND_MAX_N};
pub use least_squares::{minimum_norm_least_squares, LeastSquaresError, MinimumNorm};
pub use logm::{logm, LogmError};
pub use symmetric_eigen::{
    pseudo_inverse_diagonal, symmetric_eigen, EigenOrder, JacobiCap, JacobiOptions, JacobiPivot,
    JacobiReference, SymmetricEigenMethod,
};
