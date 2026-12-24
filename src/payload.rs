//! GF(256) payload kernels delegated to [`fgf::ops`].

use fgf::Elem;

use crate::wire::Gf256;

/// XOR a scaled source symbol into a destination symbol:
/// `dst ^= coefficient * src`.
#[cfg(feature = "internals")]
pub(crate) fn xor_scaled_bytes(dst: &mut [u8], coefficient: Elem<Gf256>, src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    fgf::ops::mul_add::<Gf256>(dst, coefficient, src);
}

/// Apply many source terms to one contiguous group of flat destination rows.
pub(crate) fn xor_scaled_bytes_rows_terms(
    dst: &mut [u8],
    symbol_len: usize,
    row_count: usize,
    terms: &[(&[Elem<Gf256>], &[u8])],
) {
    debug_assert_eq!(dst.len(), row_count * symbol_len);
    fgf::ops::mul_add_matrix::<Gf256>(dst, symbol_len, row_count, terms);
}

/// XOR one source symbol into every row of a flat destination buffer, each row
/// scaled by its own coefficient.
pub(crate) fn xor_scaled_bytes_rows(
    destinations: &mut [u8],
    symbol_len: usize,
    coefficients: &[Elem<Gf256>],
    src: &[u8],
) {
    debug_assert_eq!(src.len(), symbol_len);
    debug_assert_eq!(destinations.len(), coefficients.len() * symbol_len);
    fgf::ops::mul_add_scatter::<Gf256>(destinations, symbol_len, coefficients, src);
}
