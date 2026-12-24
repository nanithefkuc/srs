//! Discrete logarithm tables over the multiplicative group.

#[cfg(not(feature = "std"))]
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem, HasGenerator};

use crate::wire::{Gf256, Gf65536};

/// A binary field with tabulated discrete logarithms.
pub(crate) trait RsField: BinaryField + FieldBuffer + HasGenerator + Send + Sync {
    #[cfg(feature = "std")]
    fn log_exp() -> &'static LogExpTables<Self>;
}

/// Discrete logarithms and their inverse, base [`Elem::GENERATOR`].
///
/// `log(0) == 0` is used deliberately as the neutral sentinel for self-terms in
/// formal-derivative locator evaluation.
#[derive(Debug)]
pub(crate) struct LogExpTables<F: BinaryField + FieldBuffer> {
    log: Vec<u32>,
    exp: Vec<Elem<F>>,
    order: u32,
}

impl<F: RsField> LogExpTables<F> {
    pub(crate) fn build() -> Self {
        let order = Self::group_order();
        let entries = order as usize + 1;
        let mut log = vec![0u32; entries];
        let mut exp = Vec::with_capacity(order as usize);
        let mut value = Elem::<F>::ONE;
        for exponent in 0..order {
            exp.push(value);
            log[Self::index(value)] = exponent;
            value = value.mul(Elem::<F>::GENERATOR);
        }
        assert!(
            value == Elem::<F>::ONE,
            "the field generator does not have full multiplicative order"
        );
        Self { log, exp, order }
    }

    const fn group_order() -> u32 {
        assert!(
            F::DEGREE <= 16,
            "log tables need an extension degree of 16 or less"
        );
        (1u32 << F::DEGREE) - 1
    }

    fn index(value: Elem<F>) -> usize {
        let bits = element_bits::<F>(value);
        debug_assert!(bits < 1 << F::DEGREE);
        usize::try_from(bits).expect("a 16-bit pattern fits usize")
    }

    #[must_use]
    pub(crate) const fn order(&self) -> u32 {
        self.order
    }

    #[must_use]
    pub(crate) fn log(&self, value: Elem<F>) -> u32 {
        self.log[Self::index(value)]
    }

    #[must_use]
    pub(crate) fn exp(&self, exponent: u32) -> Elem<F> {
        self.exp[exponent as usize]
    }
}

/// Handle to either the `std` global `LazyLock` table or a `no_std`
/// decoder-owned `Arc` table.
#[derive(Debug)]
pub(crate) struct LogExpHandle<F: RsField> {
    #[cfg(feature = "std")]
    inner: &'static LogExpTables<F>,
    #[cfg(not(feature = "std"))]
    inner: Arc<LogExpTables<F>>,
}

impl<F: RsField> Clone for LogExpHandle<F> {
    fn clone(&self) -> Self {
        #[cfg(feature = "std")]
        {
            Self { inner: self.inner }
        }
        #[cfg(not(feature = "std"))]
        {
            Self {
                inner: Arc::clone(&self.inner),
            }
        }
    }
}

impl<F: RsField> LogExpHandle<F> {
    pub(crate) fn load() -> Self {
        #[cfg(feature = "std")]
        {
            Self {
                inner: F::log_exp(),
            }
        }
        #[cfg(not(feature = "std"))]
        {
            Self {
                inner: Arc::new(LogExpTables::build()),
            }
        }
    }

    pub(crate) fn get(&self) -> &LogExpTables<F> {
        #[cfg(feature = "std")]
        {
            self.inner
        }
        #[cfg(not(feature = "std"))]
        {
            &self.inner
        }
    }
}

macro_rules! impl_rs_field {
    ($($field:ty),+ $(,)?) => {$(
        impl RsField for $field {
            #[cfg(feature = "std")]
            fn log_exp() -> &'static LogExpTables<Self> {
                static TABLES: ::std::sync::LazyLock<LogExpTables<$field>> =
                    ::std::sync::LazyLock::new(LogExpTables::build);
                &TABLES
            }
        }
    )+};
}

impl_rs_field!(Gf256, Gf65536);

pub(super) fn element_bits<F: FieldBuffer>(value: Elem<F>) -> u64 {
    debug_assert!(F::BYTES <= 8);
    let mut bytes = [0u8; 8];
    F::encode(&mut bytes[..F::BYTES], value);
    u64::from_le_bytes(bytes)
}

#[expect(clippy::cast_possible_truncation)]
pub(crate) fn mul_mod(a: u32, b: u32, modulus: u32) -> u32 {
    (u64::from(a) * u64::from(b) % u64::from(modulus)) as u32
}

pub(crate) fn mod_pow(base: u32, exponent: u32, modulus: u32) -> u32 {
    let mut base = base % modulus;
    let mut exponent = exponent;
    let mut result = 1u32;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = mul_mod(result, base, modulus);
        }
        base = mul_mod(base, base, modulus);
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_tables<F: RsField>() {
        let handle = LogExpHandle::<F>::load();
        let tables = handle.get();
        assert_eq!(tables.order(), (1u32 << F::DEGREE) - 1);
        assert_eq!(tables.exp(0), Elem::<F>::ONE);
        for exponent in 0..tables.order() {
            let value = tables.exp(exponent);
            assert_ne!(value, Elem::<F>::ZERO);
            assert_eq!(tables.log(value), exponent);
        }
        let order = tables.order();
        for a in 1..order.min(97) {
            for b in 1..order.min(53) {
                let product = tables.exp(a).mul(tables.exp(b));
                assert_eq!(tables.log(product), (a + b) % order);
            }
        }
    }

    #[test]
    fn tables_invert_each_other() {
        check_tables::<Gf256>();
        check_tables::<Gf65536>();
    }

    #[test]
    fn zero_logarithm_is_neutral_and_mod_pow_holds() {
        let handle = LogExpHandle::<Gf65536>::load();
        let tables = handle.get();
        assert_eq!(tables.log(Elem::<Gf65536>::ZERO), 0);
        assert_eq!(
            tables.exp(tables.log(Elem::<Gf65536>::ZERO)),
            Elem::<Gf65536>::ONE
        );
        assert_eq!(u64::from(mod_pow(32_768, 1, 65_535)) * 2 % 65_535, 1);
        assert_eq!(u64::from(mod_pow(128, 1, 255)) * 2 % 255, 1);
    }
}
