//! Standard Cauchy matrix over GF(256), backed by [`structmat::Cauchy::indexed`].
//!
//! Uses `X = {0, 1, ..., k-1}` and `Y = {k, k+1, ..., k+m-1}`, supporting
//! `k + m <= 256`.

use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;
use structmat::Cauchy;

use super::coding_matrix::CodingMatrix;
use crate::profile::Engine;
use crate::wire::Gf256;

/// On-demand view over a standard `k x m` Cauchy matrix over [`Gf256`].
#[derive(Clone, Debug)]
pub(crate) struct CauchyView {
    inner: Cauchy<Gf256>,
}

impl CauchyView {
    /// Construct a view for nonzero `(k, m)` with `k + m <= 256`.
    pub(crate) fn new(k: usize, m: usize) -> Option<Self> {
        if k == 0 || m == 0 {
            return None;
        }
        let inner = Cauchy::<Gf256>::indexed(k, m).ok()?;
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

    /// The X evaluation point `x_i = i`.
    #[cfg(any(test, feature = "internals"))]
    pub(crate) fn x_at(&self, i: usize) -> Elem<Gf256> {
        self.inner.row_points()[i]
    }

    /// The Y evaluation point `y_j = k + j`.
    #[cfg(any(test, feature = "internals"))]
    pub(crate) fn y_at(&self, j: usize) -> Elem<Gf256> {
        self.inner.col_points()[j]
    }

    /// Read the `(i, j)` Cauchy coefficient `1 / (x_i + y_j)`.
    #[cfg(test)]
    pub(crate) fn get(&self, i: usize, j: usize) -> Elem<Gf256> {
        self.inner.coefficient(i, j)
    }

    /// Materialize the full `k x m` matrix in source-major order.
    pub(crate) fn to_vec(&self) -> Vec<Elem<Gf256>> {
        let mut buf = vec![Elem::<Gf256>::ZERO; self.k() * self.m()];
        self.inner.materialize_into(&mut buf);
        buf
    }
}

impl CodingMatrix for CauchyView {
    const CAPACITY: usize = 256;
    const ENGINE: Engine = Engine::StandardCauchy;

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
        self.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_dimensions_and_capacity() {
        let v = CauchyView::new(4, 3).unwrap();
        assert_eq!(v.k(), 4);
        assert_eq!(v.m(), 3);
        assert!(CauchyView::new(255, 1).is_some());
        assert!(CauchyView::new(255, 2).is_none());
        assert!(CauchyView::new(0, 5).is_none());
        assert!(CauchyView::new(5, 0).is_none());
        assert!(CauchyView::new(usize::MAX, 1).is_none());
    }

    #[test]
    fn view_matches_direct_formula() {
        let v = CauchyView::new(5, 4).unwrap();
        let flat = v.to_vec();
        assert_eq!(flat.len(), 20);
        for i in 0..5 {
            for j in 0..4 {
                let x = Elem::<Gf256>::from_raw(i as u8);
                let y = Elem::<Gf256>::from_raw((5 + j) as u8);
                assert_eq!(v.x_at(i), x);
                assert_eq!(v.y_at(j), y);
                let expected = x.add(y).inv();
                assert_eq!(v.get(i, j), expected);
                assert_eq!(flat[i * 4 + j], expected);
                assert_eq!(v.get(i, j).mul(x.add(y)), Elem::<Gf256>::ONE);
            }
        }
    }
}
