//! Good Cauchy matrix over GF(256), backed by [`structmat::Cauchy::geometric`].
//!
//! Uses `X = {g^0, ..., g^{k-1}}` and `Y = {g^k, ..., g^{k+m-1}}` where
//! `g = 0x03` is the AES multiplicative generator. Disjointness holds for
//! `k + m <= 255`.

use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;
use structmat::Cauchy;

use super::coding_matrix::CodingMatrix;
use crate::profile::Engine;
use crate::wire::Gf256;

/// `g^e` for `e` in `0..255`, built at compile time from `fgf`'s const
/// arithmetic.
#[cfg(any(test, feature = "internals"))]
pub(crate) static EXP: [u8; 255] = {
    let mut table = [0u8; 255];
    let mut value = Elem::<Gf256>::ONE;
    let mut exponent = 0;
    while exponent < 255 {
        table[exponent] = value.to_raw();
        value = value.mul(Elem::<Gf256>::GENERATOR);
        exponent += 1;
    }
    table
};

/// Exponential `g^e` in GF(256), modulo the multiplicative group order 255.
#[cfg(any(test, feature = "internals"))]
#[inline]
pub(crate) fn exp(e: usize) -> u8 {
    EXP[e % 255]
}

/// On-demand view over a geometric-progression `k x m` Cauchy matrix over
/// [`Gf256`].
#[derive(Clone, Debug)]
pub(crate) struct GoodCauchyView {
    inner: Cauchy<Gf256>,
}

impl GoodCauchyView {
    /// Construct a view for nonzero `(k, m)` with `k + m <= 255`.
    pub(crate) fn new(k: usize, m: usize) -> Option<Self> {
        if k == 0 || m == 0 {
            return None;
        }
        let inner = Cauchy::<Gf256>::geometric(k, m, Elem::<Gf256>::GENERATOR).ok()?;
        Some(Self { inner })
    }

    /// Number of data symbols `k`.
    pub(crate) fn k(&self) -> usize {
        self.inner.rows()
    }

    /// Number of repair symbols `m`.
    pub(crate) fn m(&self) -> usize {
        self.inner.cols()
    }

    /// The X evaluation point `x_i = g^i`.
    #[cfg(any(test, feature = "internals"))]
    pub(crate) fn x_at(&self, i: usize) -> Elem<Gf256> {
        self.inner.row_points()[i]
    }

    /// The Y evaluation point `y_j = g^{k+j}`.
    #[cfg(any(test, feature = "internals"))]
    pub(crate) fn y_at(&self, j: usize) -> Elem<Gf256> {
        self.inner.col_points()[j]
    }

    /// Read the `(i, j)` Good Cauchy coefficient `1 / (x_i + y_j)`.
    #[cfg(test)]
    pub(crate) fn get(&self, i: usize, j: usize) -> Elem<Gf256> {
        self.inner.coefficient(i, j)
    }

    /// Materialize the full `k x m` matrix in source-major order.
    pub(crate) fn coefficient_matrix(&self) -> Vec<Elem<Gf256>> {
        let mut buf = vec![Elem::<Gf256>::ZERO; self.k() * self.m()];
        self.inner.materialize_into(&mut buf);
        buf
    }
}

impl CodingMatrix for GoodCauchyView {
    const CAPACITY: usize = 255;
    const ENGINE: Engine = Engine::GoodCauchy;

    fn new(k: usize, m: usize) -> Option<Self> {
        Self::new(k, m)
    }

    #[cfg(test)]
    fn get(&self, i: usize, j: usize) -> Elem<Gf256> {
        self.get(i, j)
    }

    fn cauchy(&self) -> &Cauchy<Gf256> {
        &self.inner
    }

    fn coefficient_matrix(&self) -> Vec<Elem<Gf256>> {
        GoodCauchyView::coefficient_matrix(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_dimensions_and_capacity() {
        let v = GoodCauchyView::new(4, 3).unwrap();
        assert_eq!(v.k(), 4);
        assert_eq!(v.m(), 3);
        assert!(GoodCauchyView::new(254, 1).is_some());
        assert!(GoodCauchyView::new(255, 1).is_none());
        assert!(GoodCauchyView::new(0, 5).is_none());
        assert!(GoodCauchyView::new(5, 0).is_none());
    }

    #[test]
    fn view_matches_exp_table_and_materialization() {
        let v = GoodCauchyView::new(5, 4).unwrap();
        let matrix = v.coefficient_matrix();
        for i in 0..5 {
            assert_eq!(v.x_at(i), Elem::<Gf256>::from_raw(exp(i)));
            for j in 0..4 {
                assert_eq!(v.y_at(j), Elem::<Gf256>::from_raw(exp(5 + j)));
                let expected = v.x_at(i).add(v.y_at(j)).inv();
                assert_eq!(v.get(i, j), expected);
                assert_eq!(matrix[i * 4 + j], expected);
                assert_ne!(expected, Elem::<Gf256>::ZERO);
            }
        }
    }
}
