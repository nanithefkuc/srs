//! Validated geometry for additive-FFT codecs.

use alloc::vec::Vec;
use core::marker::PhantomData;

use super::Field;

#[derive(Debug)]
pub(crate) struct Profile<F: Field> {
    pub(crate) k: usize,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) symbol_len: usize,
    pub(crate) padded_k: usize,
    pub(crate) transform_size: usize,
    field: PhantomData<fn() -> F>,
}

impl<F: Field> Clone for Profile<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Field> Copy for Profile<F> {}

impl<F: Field> Profile<F> {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Option<Self> {
        let n = k.checked_add(m)?;
        if k == 0 || m == 0 || symbol_len == 0 || !symbol_len.is_multiple_of(F::BYTES) {
            return None;
        }
        let padded_k = k.checked_next_power_of_two()?;
        if n > F::MAX_TRANSFORM_SIZE {
            return None;
        }
        let transform_size = n.checked_next_power_of_two()?;
        transform_size.checked_mul(symbol_len)?;
        n.checked_mul(symbol_len)?;
        Some(Self {
            k,
            m,
            n,
            symbol_len,
            padded_k,
            transform_size,
            field: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn evaluation_index(&self, wire_index: usize) -> usize {
        debug_assert!(wire_index < self.n);
        wire_index
    }
}

pub(crate) fn zeroed_bytes(len: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    Some(bytes)
}
