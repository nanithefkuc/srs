//! Good-Cauchy coordinates over GF(65536), backed by
//! [`structmat::Cauchy::geometric`] and [`fgf::ops::batch_invert_assign_scratch`].

use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;
use structmat::Cauchy;

use crate::wire::Gf65536;

/// Maximum number of symbols in one nonzero-coordinate Tower Cauchy codeword.
pub(crate) const MAX_SYMBOLS: usize = 65_535;

/// A geometric-progression Good-Cauchy matrix over [`Gf65536`].
///
/// Data coordinates are `X = {g^0, ..., g^{k-1}}` and repair coordinates are
/// `Y = {g^k, ..., g^{k+m-1}}`, where `g = 0x0108` is primitive.
#[derive(Clone, Debug)]
pub(crate) struct TowerCauchyView {
    inner: Cauchy<Gf65536>,
}

impl TowerCauchyView {
    /// Construct a view for nonzero `(k, m)` with `k + m <= 65535`.
    pub(crate) fn new(k: usize, m: usize) -> Option<Self> {
        let n = k.checked_add(m)?;
        if k == 0 || m == 0 || n > MAX_SYMBOLS {
            return None;
        }
        let inner = Cauchy::<Gf65536>::geometric(k, m, Elem::<Gf65536>::GENERATOR).ok()?;
        Some(Self { inner })
    }

    /// Number of systematic data symbols.
    pub(crate) fn k(&self) -> usize {
        self.inner.rows()
    }

    /// Number of repair symbols.
    pub(crate) fn m(&self) -> usize {
        self.inner.cols()
    }

    /// Total codeword length.
    pub(crate) fn n(&self) -> usize {
        self.k() + self.m()
    }

    /// Underlying `structmat` Cauchy matrix descriptor.
    #[inline]
    pub(crate) fn inner(&self) -> &Cauchy<Gf65536> {
        &self.inner
    }

    /// Data coordinate `x_i = g^i`.
    #[inline]
    #[cfg(test)]
    pub(crate) fn x_var(&self, i: usize) -> Elem<Gf65536> {
        self.inner.row_points()[i]
    }

    /// Repair coordinate `y_j = g^{k+j}`.
    #[inline]
    #[cfg(test)]
    pub(crate) fn y_var(&self, j: usize) -> Elem<Gf65536> {
        self.inner.col_points()[j]
    }

    /// Cauchy coefficient `1 / (x_i + y_j)`.
    #[inline]
    #[cfg(test)]
    pub(crate) fn get(&self, i: usize, j: usize) -> Elem<Gf65536> {
        self.inner.coefficient(i, j)
    }

    /// Materialize the `k x m` coefficients in data-major order.
    ///
    /// Uses the diagonal factorization `C[i, j] = g^{-i} / (1 + g^{k+j-i})`
    /// with a single [`fgf::ops::batch_invert_assign_scratch`] call.
    pub(crate) fn coefficient_matrix(&self) -> Option<Vec<Elem<Gf65536>>> {
        let k = self.k();
        let m = self.m();
        let n = self.n();
        let coefficient_count = k.checked_mul(m)?;
        let mut coefficients = Vec::new();
        coefficients.try_reserve_exact(coefficient_count).ok()?;

        // base[d] = 1 / (1 + g^d), d = 1..n. d = 0 is never used because X and
        // Y are disjoint.
        let mut base = Vec::new();
        base.try_reserve_exact(n).ok()?;
        base.push(Elem::<Gf65536>::ZERO);
        let mut current = Elem::<Gf65536>::GENERATOR;
        for _ in 1..n {
            base.push(Elem::<Gf65536>::ONE.add(current));
            current = current.mul(Elem::<Gf65536>::GENERATOR);
        }
        let mut scratch = vec![Elem::<Gf65536>::ZERO; n - 1];
        fgf::ops::batch_invert_assign_scratch::<Gf65536>(&mut base[1..], &mut scratch);

        let generator_inverse = Elem::<Gf65536>::GENERATOR.inv();
        let mut row_scale = Elem::<Gf65536>::ONE;
        for i in 0..k {
            for j in 0..m {
                let diagonal = k + j - i;
                coefficients.push(row_scale.mul(base[diagonal]));
            }
            row_scale = row_scale.mul(generator_inverse);
        }
        Some(coefficients)
    }
}

/// Generator power `g^exponent` over [`Gf65536`].
#[inline]
#[cfg(any(test, feature = "internals"))]
pub(crate) fn power(exponent: usize) -> Elem<Gf65536> {
    debug_assert!(exponent < MAX_SYMBOLS);
    Elem::<Gf65536>::GENERATOR.pow(exponent as u128)
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeSet;

    use super::*;

    #[test]
    fn dimensions_extend_beyond_gf256_limit() {
        assert!(TowerCauchyView::new(256, 256).is_some());
        assert!(TowerCauchyView::new(32_768, 32_767).is_some());
        assert!(TowerCauchyView::new(32_768, 32_768).is_none());
        assert!(TowerCauchyView::new(0, 1).is_none());
        assert!(TowerCauchyView::new(1, 0).is_none());
        assert!(TowerCauchyView::new(usize::MAX, 1).is_none());
    }

    #[test]
    fn coordinate_sets_are_disjoint() {
        let view = TowerCauchyView::new(300, 200).unwrap();
        let mut coordinates = BTreeSet::new();
        for i in 0..view.k() {
            assert!(coordinates.insert(view.x_var(i)));
            assert_eq!(view.x_var(i), power(i));
        }
        for j in 0..view.m() {
            assert!(coordinates.insert(view.y_var(j)));
            assert_eq!(view.y_var(j), power(view.k() + j));
        }
    }

    #[test]
    fn factorized_coefficients_match_direct_formula() {
        for (k, m) in [(1, 1), (4, 3), (17, 19), (256, 2)] {
            let view = TowerCauchyView::new(k, m).unwrap();
            let matrix = view.coefficient_matrix().unwrap();
            for i in 0..k {
                for j in 0..m {
                    assert_eq!(matrix[i * m + j], view.get(i, j));
                }
            }
        }
    }
}
