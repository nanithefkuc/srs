//! Common trait for Cauchy-style coding matrices over GF(256).

use alloc::vec::Vec;

use fgf::Elem;

use crate::profile::Engine;
use crate::wire::Gf256;

/// Trait for a `k x m` Cauchy matrix view over [`Gf256`].
///
/// The matrix is defined by two disjoint index sets `X = {x_0, ..., x_{k-1}}`
/// and `Y = {y_0, ..., y_{m-1}}` with entries `C[i, j] = 1 / (x_i + y_j)`.
pub(crate) trait CodingMatrix: Clone {
    /// Maximum `k + m` this matrix construction supports.
    const CAPACITY: usize;
    /// Engine identity used in reconstruction cache keys.
    const ENGINE: Engine;

    /// Construct a view for `(k, m)`. Returns `None` when dimensions are
    /// invalid or exceed [`Self::CAPACITY`].
    fn new(k: usize, m: usize) -> Option<Self>;

    /// Coefficient `C[i, j] = 1 / (x_i + y_j)`.
    #[cfg(test)]
    fn get(&self, i: usize, j: usize) -> Elem<Gf256>;

    /// The X index `x_i` for data symbol `i`.
    fn x_var(&self, i: usize) -> Elem<Gf256>;

    /// The Y index `y_j` for repair symbol `j`.
    fn y_var(&self, j: usize) -> Elem<Gf256>;

    /// Materialize the full `k x m` coefficient matrix in source-major order.
    fn coefficient_matrix(&self) -> Vec<Elem<Gf256>>;
}
