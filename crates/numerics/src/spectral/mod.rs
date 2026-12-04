//! Spectral kernels over faer: eigenvalues, singular values, resolvents, modes and the matrix logarithm.
//!
//! * [`complex_svd`]: singular values of a dense complex matrix (beside [`crate::dense::cond`], the real `n <= 2`
//!   transcription of numpy's `dgesdd`).
//! * [`complex_resolvent`]: `C (j omega I - A)^-1 B + D` with one LU per frequency and one widened correction.
//! * [`real_spectrum`]: eigenvalues of a dense real operator, its radius and its real monic polynomial.
//! * [`symmetric`]: dense symmetric eigenpairs and the Moore-Penrose pseudoinverse.
//! * [`sparse_modes`]: block shift-invert Rayleigh-Ritz for a sparse symmetric definite pencil.
//! * [`matrix_log`]: the real principal logarithm (inverse scaling and squaring), the inverse of [`crate::dense::expm`].

pub mod complex_resolvent;
pub mod complex_svd;
pub mod matrix_log;
pub mod real_spectrum;
pub mod sparse_modes;
pub mod symmetric;
