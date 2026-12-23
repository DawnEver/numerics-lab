//! Small DENSE kernels transcribed bit for bit from the BLAS/LAPACK that `SciPy` and numpy link (`OpenBLAS`,
//! SKYLAKEX), so a Rust caller reproduces a Python march to the last bit.
//!
//! * [`expm`](fn@expm): `scipy.linalg.expm` (Al-Mohy & Higham 2009), bit-identical up to [`expm::MAX_N`], round-off past it.
//! * [`cholesky`]: a reusable SPD factor with triangular and multi-right-hand-side solves.
//! * [`eigen`]: eigenvalues of a nonsymmetric matrix (Hessenberg QR) and polynomial roots by the companion matrix.
//! * [`equilibrated`]: a square solve with declared coordinate scales and row equilibration.
//! * [`logm`](fn@logm): the principal real matrix logarithm by inverse scaling and squaring.
//! * [`lapack`]: `np.linalg.solve` (`dgesv`, its reusable [`DenseLu`]) and `np.linalg.cond` (`dgesdd`, `n <= COND_MAX_N`).
//! * [`least_squares`] (feature `threaded`): weighted/unweighted dense linear least squares (QR and thin SVD) and low-order surrogate correction fits.
//! * `svd` (feature `dense_least_squares`): the one-sided Jacobi SVD -- rank, null space, damped least-squares step.
//!
//! Moved here from a downstream consumer's `core_num` crate on 2026-11-19 (the family's one numerics engine).

pub mod cholesky;
#[cfg(feature = "threaded")]
pub mod eigen;
pub mod equilibrated;
pub mod expm;
pub mod lapack;
#[cfg(feature = "threaded")]
pub mod least_squares;
#[cfg(feature = "threaded")]
pub mod logm;
pub mod matrix;
#[cfg(feature = "threaded")]
pub mod pencil;
#[cfg(feature = "dense_least_squares")]
pub mod svd;
mod symmetric_eigen;

pub use cholesky::{CholeskyError, CholeskyOptions, DenseCholesky};
#[cfg(feature = "threaded")]
pub use eigen::{eigenvalues, polynomial_roots, EigenError};
pub use expm::{expm, ExpmError, MAX_N as EXPM_BIT_IDENTICAL_MAX_N};
pub use lapack::{cond, solve, solve_backward_checked, CondError, DenseLu, COND_MAX_N};
#[cfg(feature = "threaded")]
pub use least_squares::{
    default_rcond, fit_correction, fit_correction_with_rcond, solve_linear_least_squares,
    CorrectionFit, CorrectionModel, LeastSquaresError, LeastSquaresMethod,
    LinearLeastSquaresResult,
};
#[cfg(feature = "threaded")]
pub use logm::{logm, LogmError};
#[cfg(feature = "threaded")]
pub(crate) use symmetric_eigen::mirror_lower;
pub use symmetric_eigen::{
    pseudo_inverse_diagonal, symmetric_eigen, symmetric_pseudoinverse, EigenOrder, JacobiCap,
    JacobiOptions, JacobiPivot, JacobiReference, SymmetricEigenMethod,
};
