//! Systematic additive-FFT encoder.

use super::Field;
use super::profile::Profile;
#[cfg(test)]
use super::profile::zeroed_bytes;
use super::strip::{EncodeScratch as StripScratch, StripEncoder};
use crate::codec::{BatchEncoder, Coded};
use crate::error::{ConfigError, EncodeError};

#[derive(Debug, Default)]
pub(crate) struct EncodeScratch {
    pub(crate) inner: StripScratch,
}

impl EncodeScratch {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug)]
pub(crate) struct SystematicEncoder<F: Field> {
    pub(crate) profile: Profile<F>,
    pub(crate) inner: StripEncoder<F>,
}

impl<F: Field> SystematicEncoder<F> {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if !symbol_len.is_multiple_of(F::BYTES) {
            return Err(ConfigError::OddSymbolLen);
        }
        let cap = F::MAX_TRANSFORM_SIZE;
        let profile = Profile::new(k, m, symbol_len).ok_or(ConfigError::TooManySymbols { cap })?;
        let inner =
            StripEncoder::new(k, m, symbol_len).ok_or(ConfigError::TooManySymbols { cap })?;
        Ok(Self { profile, inner })
    }

    #[must_use]
    pub(crate) const fn k(&self) -> usize {
        self.profile.k
    }

    #[must_use]
    pub(crate) const fn m(&self) -> usize {
        self.profile.m
    }

    #[must_use]
    pub(crate) const fn symbol_len(&self) -> usize {
        self.profile.symbol_len
    }

    #[must_use]
    pub(crate) const fn padded_k(&self) -> usize {
        self.profile.padded_k
    }

    #[must_use]
    pub(crate) const fn transform_size(&self) -> usize {
        self.profile.transform_size
    }

    #[cfg(test)]
    pub(crate) fn encode(
        &self,
        data: &[u8],
    ) -> Result<alloc::vec::Vec<alloc::vec::Vec<u8>>, EncodeError> {
        let repair_len = self.profile.m * self.profile.symbol_len;
        let mut repairs =
            zeroed_bytes(repair_len).expect("profile validated repair allocation size");
        self.encode_into(data, &mut repairs)?;
        Ok(repairs
            .chunks_exact(self.profile.symbol_len)
            .map(<[u8]>::to_vec)
            .collect())
    }

    #[must_use]
    pub(crate) fn encode_scratch(&self) -> EncodeScratch {
        EncodeScratch {
            inner: self.inner.scratch(),
        }
    }

    pub(crate) fn encode_into_with_inner(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut EncodeScratch,
    ) -> Result<(), EncodeError> {
        let expected_data = self.profile.k * self.profile.symbol_len;
        if data.len() != expected_data {
            return Err(EncodeError::WrongInputLen {
                expected: expected_data,
                got: data.len(),
            });
        }
        let expected_repairs = self.profile.m * self.profile.symbol_len;
        if repairs.len() != expected_repairs {
            return Err(EncodeError::WrongOutputLen {
                expected: expected_repairs,
                got: repairs.len(),
            });
        }
        self.inner.encode(data, repairs, &mut scratch.inner);
        Ok(())
    }
}

impl<F: Field> Coded for SystematicEncoder<F> {
    fn k(&self) -> usize {
        self.profile.k
    }

    fn m(&self) -> usize {
        self.profile.m
    }

    fn symbol_len(&self) -> usize {
        self.profile.symbol_len
    }

    fn n(&self) -> usize {
        self.profile.n
    }
}

impl<F: Field> BatchEncoder for SystematicEncoder<F> {
    type Scratch = EncodeScratch;

    fn scratch(&self) -> EncodeScratch {
        self.encode_scratch()
    }

    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        let mut scratch = self.encode_scratch();
        self.encode_into_with_inner(data, repairs, &mut scratch)
    }

    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut EncodeScratch,
    ) -> Result<(), EncodeError> {
        self.encode_into_with_inner(data, repairs, scratch)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::{Elem, FieldBuffer};

    use super::*;
    use crate::wire::Gf65536;

    type Enc = SystematicEncoder<Gf65536>;

    #[test]
    fn validates_transform_capacity_and_matches_lagrange() {
        assert!(Enc::new(257, 128, 8).is_ok());
        assert!(Enc::new(32_769, 1, 2).is_ok());
        assert!(Enc::new(65_535, 2, 2).is_err());
        assert!(Enc::new(0, 1, 2).is_err());
        assert!(Enc::new(1, 1, 0).is_err());
        assert!(Enc::new(1, 1, 3).is_err());
        let encoder = Enc::new(5, 3, 6).unwrap();
        assert_eq!(encoder.padded_k(), 8);
        assert_eq!(encoder.transform_size(), 8);

        let data: Vec<_> = (0..5 * 6)
            .map(|index| ((index * 29) ^ 0xa5) as u8)
            .collect();
        let repairs = encoder.encode(&data).unwrap();
        assert!(matches!(
            encoder.encode_into(&data[..28], &mut [0u8; 18]),
            Err(EncodeError::WrongInputLen { .. })
        ));
        assert!(matches!(
            encoder.encode_into(&data, &mut [0u8; 16]),
            Err(EncodeError::WrongOutputLen { .. })
        ));

        for element_offset in (0..6).step_by(2) {
            for (repair, repair_bytes) in repairs.iter().enumerate() {
                let evaluation = Elem::<Gf65536>::from_raw((5 + repair) as u16);
                let mut expected = Elem::<Gf65536>::ZERO;
                for data_index in 0..5 {
                    let mut numerator = Elem::<Gf65536>::ONE;
                    let mut denominator = Elem::<Gf65536>::ONE;
                    for other in 0..5 {
                        if other == data_index {
                            continue;
                        }
                        numerator =
                            numerator.mul(evaluation.add(Elem::<Gf65536>::from_raw(other as u16)));
                        denominator = denominator.mul(
                            Elem::<Gf65536>::from_raw(data_index as u16)
                                .add(Elem::<Gf65536>::from_raw(other as u16)),
                        );
                    }
                    let start = data_index * 6 + element_offset;
                    let value = Gf65536::decode(&data[start..start + 2]);
                    expected = expected.add(value.mul(numerator).mul(denominator.inv()));
                }
                assert_eq!(
                    &repair_bytes[element_offset..element_offset + 2],
                    &expected.to_bytes()
                );
            }
        }
        let _ = vec![0u8; 1];
    }
}
