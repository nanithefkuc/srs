//! Good-Cauchy incremental streaming encoder over GF(256).

use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;

use crate::codec::{Coded, IncrementalEncoder};
use crate::error::{ConfigError, EncodeError};
use crate::matrices::coding_matrix::CodingMatrix;
use crate::matrices::good_cauchy::GoodCauchyView;
use crate::wire::Gf256;

/// A Good-Cauchy streaming encoder that computes repair symbols incrementally.
///
/// Supports `n = k + m <= 255` and any nonzero `symbol_len`.
pub(crate) struct StreamingEncoder {
    k: usize,
    m: usize,
    symbol_len: usize,
    /// Coefficients in data-major order: `coeffs[i * m + j] = C[i][j]`.
    pub(crate) coeffs: Vec<Elem<Gf256>>,
    /// Flat repair payload: row `j` is `repairs[j * symbol_len .. (j+1) * symbol_len]`.
    pub(crate) repairs: Vec<u8>,
    /// Per-data-index feed flags.
    pub(crate) fed: Vec<bool>,
    /// Number of distinct data symbols fed so far.
    fed_count: usize,
}

impl StreamingEncoder {
    /// Create a new streaming encoder for `(k, m)` with `symbol_len`-byte
    /// symbols.
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        let cauchy = GoodCauchyView::new(k, m).ok_or(ConfigError::TooManySymbols {
            cap: GoodCauchyView::CAPACITY,
        })?;
        Ok(Self {
            k,
            m,
            symbol_len,
            coeffs: cauchy.coefficient_matrix(),
            repairs: vec![0u8; m * symbol_len],
            fed: vec![false; k],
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

    pub(crate) const fn n(&self) -> usize {
        self.k + self.m
    }

    pub(crate) const fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    pub(crate) const fn fed_count(&self) -> usize {
        self.fed_count
    }

    pub(crate) fn feed_data_symbol(
        &mut self,
        idx: usize,
        payload: &[u8],
    ) -> Result<(), EncodeError> {
        if idx >= self.k {
            return Err(EncodeError::IndexOutOfRange {
                index: idx,
                n: self.n(),
            });
        }
        if payload.len() != self.symbol_len {
            return Err(EncodeError::WrongPayloadLen {
                expected: self.symbol_len,
                got: payload.len(),
            });
        }
        if self.fed[idx] {
            return Err(EncodeError::DuplicateData { index: idx });
        }
        self.fed[idx] = true;
        self.fed_count += 1;

        let row_start = idx * self.m;
        crate::payload::xor_scaled_bytes_rows(
            &mut self.repairs,
            self.symbol_len,
            &self.coeffs[row_start..row_start + self.m],
            payload,
        );
        Ok(())
    }

    pub(crate) fn repair_symbol(&self, j: usize) -> Result<&[u8], EncodeError> {
        if j >= self.m {
            return Err(EncodeError::IndexOutOfRange {
                index: j,
                n: self.n(),
            });
        }
        let start = j * self.symbol_len;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::BatchCodec;

    #[test]
    fn accepts_exact_good_cauchy_capacity() {
        assert!(StreamingEncoder::new(254, 1, 1).is_ok());
        assert!(StreamingEncoder::new(255, 1, 1).is_err());
        assert!(StreamingEncoder::new(0, 1, 1).is_err());
        assert!(StreamingEncoder::new(1, 1, 0).is_err());
    }

    #[test]
    fn streaming_matches_batch_and_reset_reuses_encoder() {
        let k = 5;
        let m = 3;
        let slen = 32;
        let batch = BatchCodec::<GoodCauchyView>::new(k, m, slen).unwrap();
        let data_a: Vec<u8> = (0..k * slen).map(|i| (i as u8).wrapping_mul(3)).collect();
        let data_b: Vec<u8> = (0..k * slen)
            .map(|i| (i as u8).wrapping_mul(7) ^ 0x5A)
            .collect();
        let symbols_a = batch.encode(&data_a).unwrap();
        let symbols_b = batch.encode(&data_b).unwrap();

        let mut enc = StreamingEncoder::new(k, m, slen).unwrap();
        for i in 0..k {
            enc.feed_data_symbol(i, &data_a[i * slen..(i + 1) * slen])
                .unwrap();
        }
        assert!(matches!(
            enc.feed_data_symbol(0, &data_a[..slen]),
            Err(EncodeError::DuplicateData { index: 0 })
        ));
        assert!(matches!(
            enc.feed_data_symbol(k, &data_a[..slen]),
            Err(EncodeError::IndexOutOfRange { index: 5, n: 8 })
        ));
        assert!(matches!(
            enc.feed_data_symbol(0, &data_a[..slen - 1]),
            Err(EncodeError::WrongPayloadLen { .. })
        ));
        assert!(matches!(
            enc.repair_symbol(m),
            Err(EncodeError::IndexOutOfRange { index: 3, n: 8 })
        ));
        for j in 0..m {
            assert_eq!(enc.repair_symbol(j).unwrap(), symbols_a[k + j].as_slice());
        }
        enc.reset();
        assert_eq!(enc.fed_count(), 0);
        for i in 0..k {
            enc.feed_data_symbol(i, &data_b[i * slen..(i + 1) * slen])
                .unwrap();
        }
        let repairs_b = enc.into_repairs();
        for j in 0..m {
            assert_eq!(repairs_b[j], symbols_b[k + j]);
        }
    }
}
