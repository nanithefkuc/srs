//! Incremental Tower Cauchy encoder over GF(65536).

use alloc::vec::Vec;

use fgf::Elem;

use super::{MAX_SYMBOLS, TowerCauchyView};
use crate::codec::{Coded, IncrementalEncoder};
use crate::error::{ConfigError, EncodeError};
use crate::wire::Gf65536;

/// A GF(65536) Good-Cauchy encoder with incremental repair updates.
pub(crate) struct StreamingEncoder {
    k: usize,
    m: usize,
    symbol_len: usize,
    pub(crate) coefficients: Vec<Elem<Gf65536>>,
    pub(crate) repairs: Vec<u8>,
    pub(crate) fed: Vec<bool>,
    fed_count: usize,
}

impl StreamingEncoder {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if !symbol_len.is_multiple_of(2) {
            return Err(ConfigError::OddSymbolLen);
        }
        let cap = ConfigError::TooManySymbols { cap: MAX_SYMBOLS };
        let cauchy = TowerCauchyView::new(k, m).ok_or_else(|| cap.clone())?;
        let repair_len = m.checked_mul(symbol_len).ok_or_else(|| cap.clone())?;
        let coefficients = cauchy.coefficient_matrix().ok_or_else(|| cap.clone())?;
        let repairs = zeroed_bytes(repair_len).ok_or_else(|| cap.clone())?;
        let mut fed = Vec::new();
        fed.try_reserve_exact(k).map_err(|_| cap)?;
        fed.resize(k, false);
        Ok(Self {
            k,
            m,
            symbol_len,
            coefficients,
            repairs,
            fed,
            fed_count: 0,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.repairs.fill(0);
        self.fed.fill(false);
        self.fed_count = 0;
    }

    pub(crate) const fn k(&self) -> usize {
        self.k
    }

    pub(crate) const fn m(&self) -> usize {
        self.m
    }

    pub(crate) const fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    pub(crate) const fn fed_count(&self) -> usize {
        self.fed_count
    }

    pub(crate) fn feed_data_symbol(
        &mut self,
        index: usize,
        data: &[u8],
    ) -> Result<(), EncodeError> {
        if index >= self.k {
            return Err(EncodeError::IndexOutOfRange {
                index,
                n: self.k + self.m,
            });
        }
        if data.len() != self.symbol_len {
            return Err(EncodeError::WrongPayloadLen {
                expected: self.symbol_len,
                got: data.len(),
            });
        }
        if self.fed[index] {
            return Err(EncodeError::DuplicateData { index });
        }

        self.fed[index] = true;
        self.fed_count += 1;
        let coefficient_start = index * self.m;
        fgf::ops::mul_add_scatter::<Gf65536>(
            &mut self.repairs,
            self.symbol_len,
            &self.coefficients[coefficient_start..coefficient_start + self.m],
            data,
        );
        Ok(())
    }

    pub(crate) fn repair_symbol(&self, index: usize) -> Result<&[u8], EncodeError> {
        if index >= self.m {
            return Err(EncodeError::IndexOutOfRange {
                index,
                n: self.k + self.m,
            });
        }
        let start = index * self.symbol_len;
        Ok(&self.repairs[start..start + self.symbol_len])
    }

    #[cfg(test)]
    pub(crate) fn into_repairs(self) -> Vec<Vec<u8>> {
        self.repairs
            .chunks_exact(self.symbol_len)
            .map(<[u8]>::to_vec)
            .collect()
    }
}

impl Coded for StreamingEncoder {
    fn k(&self) -> usize {
        self.k
    }

    fn m(&self) -> usize {
        self.m
    }

    fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    fn n(&self) -> usize {
        self.k + self.m
    }
}

impl IncrementalEncoder for StreamingEncoder {
    fn feed(&mut self, index: usize, data: &[u8]) -> Result<(), EncodeError> {
        self.feed_data_symbol(index, data)
    }

    fn repair(&self, index: usize) -> Result<&[u8], EncodeError> {
        self.repair_symbol(index)
    }

    fn fed_count(&self) -> usize {
        self.fed_count
    }

    fn reset(&mut self) {
        StreamingEncoder::reset(self);
    }
}

/// Allocate a zero-filled `len`-byte buffer, or `None` if reservation fails.
pub(crate) fn zeroed_bytes(len: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn validates_dimensions_and_matches_direct_sum() {
        assert!(StreamingEncoder::new(256, 2, 64).is_ok());
        assert!(StreamingEncoder::new(1, 1, 0).is_err());
        assert!(StreamingEncoder::new(1, 1, 3).is_err());
        assert!(StreamingEncoder::new(32_768, 32_768, 2).is_err());

        let k = 4;
        let m = 3;
        let symbol_len = 10;
        let data: Vec<Vec<u8>> = (0..k)
            .map(|row| {
                (0..symbol_len)
                    .map(|byte| (row * 31 + byte * 7) as u8)
                    .collect()
            })
            .collect();
        let matrix = TowerCauchyView::new(k, m).unwrap();
        let mut encoder = StreamingEncoder::new(k, m, symbol_len).unwrap();
        for (index, symbol) in data.iter().enumerate() {
            encoder.feed_data_symbol(index, symbol).unwrap();
        }
        assert!(matches!(
            encoder.feed_data_symbol(0, &data[0]),
            Err(EncodeError::DuplicateData { index: 0 })
        ));
        assert!(matches!(
            encoder.feed_data_symbol(k, &data[0]),
            Err(EncodeError::IndexOutOfRange { index: 4, n: 7 })
        ));
        assert!(matches!(
            encoder.feed_data_symbol(0, &data[0][..8]),
            Err(EncodeError::WrongPayloadLen { .. })
        ));
        assert!(matches!(
            encoder.repair_symbol(m),
            Err(EncodeError::IndexOutOfRange { index: 3, n: 7 })
        ));
        for repair in 0..m {
            let mut expected = vec![0; symbol_len];
            for (index, symbol) in data.iter().enumerate() {
                fgf::ops::mul_add::<Gf65536>(&mut expected, matrix.get(index, repair), symbol);
            }
            assert_eq!(encoder.repair_symbol(repair).unwrap(), expected);
        }
        encoder.reset();
        assert_eq!(encoder.fed_count(), 0);
        assert_eq!(encoder.repair_symbol(0).unwrap(), &[0; 10]);
    }
}
