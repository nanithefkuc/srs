//! Payload-lazy reduced Tower Cauchy decoder over GF(65536), using
//! [`structmat::cauchy_inverse_coefficients_into_scratch`].

use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;

use super::encoder::zeroed_bytes;
use super::{MAX_SYMBOLS, TowerCauchyView};
use crate::codec::{Coded, Decoder};
use crate::error::{ConfigError, DecodeError};
use crate::transport::{PushOutcome, SymbolSink};
use crate::wire::Gf65536;

/// Lazy streaming decoder for the GF(65536) Tower Cauchy code.
pub(crate) struct LazyDecoderState {
    k: usize,
    m: usize,
    n: usize,
    symbol_len: usize,
    pub(crate) cauchy: TowerCauchyView,
    pub(crate) payloads: Vec<u8>,
    pub(crate) received_bits: Vec<u64>,
    distinct: usize,
    received: usize,
}

/// Reusable metadata workspace for allocation-free tower reconstruction.
#[derive(Debug)]
pub(crate) struct DecodeScratch {
    pub(crate) k: usize,
    pub(crate) m: usize,
    pub(crate) symbol_len: usize,
    pub(crate) missing_data: Vec<usize>,
    pub(crate) present_data: Vec<usize>,
    pub(crate) repair_columns: Vec<usize>,
    pub(crate) row_variables: Vec<Elem<Gf65536>>,
    pub(crate) column_variables: Vec<Elem<Gf65536>>,
    pub(crate) present_variables: Vec<Elem<Gf65536>>,
    pub(crate) inverse: Vec<Elem<Gf65536>>,
    pub(crate) present_coefficients: Vec<Elem<Gf65536>>,
    pub(crate) cauchy_scratch: Vec<Elem<Gf65536>>,
    pub(crate) source_indices: Vec<usize>,
    pub(crate) source_coefficients: Vec<Elem<Gf65536>>,
}

impl DecodeScratch {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Self {
        let max_r = k.min(m);
        Self {
            k,
            m,
            symbol_len,
            missing_data: Vec::with_capacity(max_r),
            present_data: Vec::with_capacity(k),
            repair_columns: Vec::with_capacity(max_r),
            row_variables: Vec::with_capacity(max_r),
            column_variables: Vec::with_capacity(max_r),
            present_variables: Vec::with_capacity(k),
            inverse: vec![Elem::<Gf65536>::ZERO; max_r * max_r],
            present_coefficients: vec![Elem::<Gf65536>::ZERO; k * max_r],
            cauchy_scratch: vec![Elem::<Gf65536>::ZERO; structmat::cauchy_scratch_len(max_r)],
            source_indices: Vec::with_capacity(k),
            source_coefficients: Vec::with_capacity(k * max_r),
        }
    }
}

impl LazyDecoderState {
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
        let n = k.checked_add(m).ok_or_else(|| cap.clone())?;
        let payload_len = n.checked_mul(symbol_len).ok_or_else(|| cap.clone())?;
        let payloads = zeroed_bytes(payload_len).ok_or_else(|| cap.clone())?;
        let bit_words = n.checked_add(63).ok_or_else(|| cap.clone())? / 64;
        let mut received_bits = Vec::new();
        received_bits
            .try_reserve_exact(bit_words)
            .map_err(|_| cap)?;
        received_bits.resize(bit_words, 0);
        Ok(Self {
            k,
            m,
            n,
            symbol_len,
            cauchy,
            payloads,
            received_bits,
            distinct: 0,
            received: 0,
        })
    }

    pub(crate) const fn k(&self) -> usize {
        self.k
    }

    pub(crate) const fn m(&self) -> usize {
        self.m
    }

    pub(crate) const fn n(&self) -> usize {
        self.n
    }

    pub(crate) const fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    pub(crate) const fn rank(&self) -> usize {
        self.distinct
    }

    pub(crate) const fn received(&self) -> usize {
        self.received
    }

    pub(crate) fn has_symbol(&self, index: usize) -> bool {
        index < self.n && self.bit(index)
    }

    pub(crate) fn reset(&mut self) {
        self.received_bits.fill(0);
        self.distinct = 0;
        self.received = 0;
    }

    pub(crate) fn decode_scratch(&self) -> DecodeScratch {
        DecodeScratch::new(self.k, self.m, self.symbol_len)
    }

    pub(crate) fn finalize_ref(&self) -> Result<Vec<u8>, DecodeError> {
        let mut output = zeroed_bytes(self.k * self.symbol_len)
            .expect("output size was validated by the constructor");
        let mut scratch = self.decode_scratch();
        self.finalize_into_with_scratch(&mut output, &mut scratch)?;
        Ok(output)
    }

    pub(crate) fn ensure_complete(&self) -> Result<(), DecodeError> {
        if self.distinct < self.k {
            return Err(DecodeError::InsufficientRank {
                rank: self.distinct,
                k: self.k,
            });
        }
        Ok(())
    }

    pub(crate) fn bit(&self, index: usize) -> bool {
        self.received_bits[index / 64] & (1u64 << (index % 64)) != 0
    }

    fn set_bit(&mut self, index: usize) {
        self.received_bits[index / 64] |= 1u64 << (index % 64);
    }

    pub(crate) fn finalize_into_with_scratch(
        &self,
        output: &mut [u8],
        scratch: &mut DecodeScratch,
    ) -> Result<(), DecodeError> {
        self.ensure_complete()?;
        let expected = self.k * self.symbol_len;
        if output.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: output.len(),
            });
        }
        self.build_recipe_into(scratch)?;
        self.apply_recipe_into(scratch, output);
        Ok(())
    }

    pub(crate) fn build_recipe_into(&self, scratch: &mut DecodeScratch) -> Result<(), DecodeError> {
        if (scratch.k, scratch.m, scratch.symbol_len) != (self.k, self.m, self.symbol_len) {
            return Err(DecodeError::ScratchMismatch);
        }
        scratch.missing_data.clear();
        scratch.present_data.clear();
        for index in 0..self.k {
            if self.bit(index) {
                scratch.present_data.push(index);
            } else {
                scratch.missing_data.push(index);
            }
        }

        let r = scratch.missing_data.len();
        scratch.repair_columns.clear();
        for repair in 0..self.m {
            if self.bit(self.k + repair) {
                scratch.repair_columns.push(repair);
                if scratch.repair_columns.len() == r {
                    break;
                }
            }
        }
        if scratch.repair_columns.len() != r {
            return Err(DecodeError::InsufficientRank {
                rank: self.distinct,
                k: self.k,
            });
        }

        scratch.source_indices.clear();
        scratch.source_coefficients.clear();
        if r == 0 {
            return Ok(());
        }

        scratch.row_variables.clear();
        scratch.row_variables.extend(
            scratch
                .repair_columns
                .iter()
                .map(|&repair| self.cauchy.y_var(repair)),
        );
        scratch.column_variables.clear();
        scratch.column_variables.extend(
            scratch
                .missing_data
                .iter()
                .map(|&data| self.cauchy.x_var(data)),
        );
        scratch.present_variables.clear();
        scratch.present_variables.extend(
            scratch
                .present_data
                .iter()
                .map(|&data| self.cauchy.x_var(data)),
        );
        let present_len = scratch.present_variables.len();
        structmat::cauchy_inverse_coefficients_into_scratch::<Gf65536>(
            &mut scratch.inverse[..r * r],
            &mut scratch.present_coefficients[..present_len * r],
            &scratch.row_variables,
            &scratch.column_variables,
            &scratch.present_variables,
            &mut scratch.cauchy_scratch,
        )
        .expect("Tower Cauchy coordinates are distinct and disjoint");

        for (repair_position, &repair) in scratch.repair_columns.iter().enumerate() {
            scratch.source_indices.push(self.k + repair);
            for missing_position in 0..r {
                scratch
                    .source_coefficients
                    .push(scratch.inverse[missing_position * r + repair_position]);
            }
        }
        for (present_position, &data) in scratch.present_data.iter().enumerate() {
            scratch.source_indices.push(data);
            let start = present_position * r;
            scratch
                .source_coefficients
                .extend_from_slice(&scratch.present_coefficients[start..start + r]);
        }
        Ok(())
    }

    pub(crate) fn apply_recipe_into(&self, scratch: &DecodeScratch, output: &mut [u8]) {
        let symbol_len = self.symbol_len;
        for &data in &scratch.missing_data {
            let start = data * symbol_len;
            output[start..start + symbol_len].fill(0);
        }
        for &data in &scratch.present_data {
            let start = data * symbol_len;
            output[start..start + symbol_len]
                .copy_from_slice(&self.payloads[start..start + symbol_len]);
        }
        let r = scratch.missing_data.len();
        for (missing_position, &data) in scratch.missing_data.iter().enumerate() {
            let output_start = data * symbol_len;
            let output_row = &mut output[output_start..output_start + symbol_len];
            for (term_position, &source_index) in scratch.source_indices.iter().enumerate() {
                let source_start = source_index * symbol_len;
                fgf::ops::mul_add::<Gf65536>(
                    output_row,
                    scratch.source_coefficients[term_position * r + missing_position],
                    &self.payloads[source_start..source_start + symbol_len],
                );
            }
        }
    }
}

impl Coded for LazyDecoderState {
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
        self.n
    }
}

impl Decoder for LazyDecoderState {
    type Scratch = DecodeScratch;

    fn scratch(&self) -> Self::Scratch {
        self.decode_scratch()
    }

    fn rank(&self) -> usize {
        self.distinct
    }

    fn received(&self) -> usize {
        self.received
    }

    fn reset(&mut self) {
        LazyDecoderState::reset(self);
    }

    fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError> {
        let mut scratch = self.decode_scratch();
        self.finalize_into_with_scratch(out, &mut scratch)
    }

    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.finalize_into_with_scratch(out, scratch)
    }
}

impl SymbolSink for LazyDecoderState {
    fn push(&mut self, index: usize, symbol: &[u8]) -> Result<PushOutcome, DecodeError> {
        if index >= self.n {
            return Err(DecodeError::IndexOutOfRange { index, n: self.n });
        }
        if symbol.len() != self.symbol_len {
            return Err(DecodeError::WrongPayloadLen {
                expected: self.symbol_len,
                got: symbol.len(),
            });
        }
        if self.received >= self.n {
            return Err(DecodeError::TooManySymbols {
                cap: self.n,
                received: self.received,
            });
        }
        self.received += 1;

        if self.distinct >= self.k || self.bit(index) {
            return Ok(PushOutcome::Dependent);
        }
        let start = index * self.symbol_len;
        self.payloads[start..start + self.symbol_len].copy_from_slice(symbol);
        self.set_bit(index);
        self.distinct += 1;
        if self.distinct == self.k {
            Ok(PushOutcome::Complete)
        } else {
            Ok(PushOutcome::Advanced {
                rank: self.distinct,
                received: self.received,
            })
        }
    }

    fn is_complete(&self) -> bool {
        self.distinct >= self.k
    }

    fn finalize(self) -> Result<Vec<u8>, DecodeError> {
        self.finalize_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tower::encoder::StreamingEncoder;

    fn codeword(k: usize, m: usize, symbol_len: usize) -> (Vec<Vec<u8>>, Vec<u8>) {
        let data: Vec<Vec<u8>> = (0..k)
            .map(|row| {
                (0..symbol_len)
                    .map(|byte| (row.wrapping_mul(37) ^ byte.wrapping_mul(19) ^ 0x5a) as u8)
                    .collect()
            })
            .collect();
        let expected = data.concat();
        let mut encoder = StreamingEncoder::new(k, m, symbol_len).unwrap();
        for (index, symbol) in data.iter().enumerate() {
            encoder.feed_data_symbol(index, symbol).unwrap();
        }
        let mut word = data;
        word.extend(encoder.into_repairs());
        (word, expected)
    }

    fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
        let mut result = Vec::new();
        let mut state: Vec<_> = (0..k).collect();
        loop {
            result.push(state.clone());
            let Some(position) = (0..k)
                .rev()
                .find(|&position| state[position] < n - k + position)
            else {
                return result;
            };
            state[position] += 1;
            for next in position + 1..k {
                state[next] = state[next - 1] + 1;
            }
        }
    }

    #[test]
    fn exhaustive_small_and_beyond_gf256_recovery() {
        let (k, m, symbol_len) = (4, 3, 18);
        let (word, expected) = codeword(k, m, symbol_len);
        for selected in combinations(k + m, k) {
            let mut decoder = LazyDecoderState::new(k, m, symbol_len).unwrap();
            for index in selected {
                decoder.push(index, &word[index]).unwrap();
            }
            assert_eq!(decoder.finalize_ref().unwrap(), expected);
        }

        let (k, m, symbol_len) = (256, 3, 4);
        let (word, expected) = codeword(k, m, symbol_len);
        let mut decoder = LazyDecoderState::new(k, m, symbol_len).unwrap();
        for (index, symbol) in word.iter().enumerate() {
            if index != 17 && index != 255 && index != k + 2 {
                decoder.push(index, symbol).unwrap();
            }
            if decoder.is_complete() {
                break;
            }
        }
        assert_eq!(decoder.finalize_ref().unwrap(), expected);
        assert!(decoder.has_symbol(k + 1));
    }

    #[test]
    fn error_paths_and_scratch_mismatch() {
        assert!(LazyDecoderState::new(0, 1, 2).is_err());
        assert!(LazyDecoderState::new(1, 1, 0).is_err());
        assert!(LazyDecoderState::new(1, 1, 3).is_err());
        assert!(LazyDecoderState::new(32_768, 32_768, 2).is_err());
        let mut dec = LazyDecoderState::new(4, 2, 4).unwrap();
        assert!(matches!(
            dec.push(6, &[0; 4]),
            Err(DecodeError::IndexOutOfRange { index: 6, n: 6 })
        ));
        assert!(matches!(
            dec.push(0, &[0; 2]),
            Err(DecodeError::WrongPayloadLen { .. })
        ));
        assert!(matches!(
            dec.finalize_ref(),
            Err(DecodeError::InsufficientRank { rank: 0, k: 4 })
        ));
        let other = LazyDecoderState::new(5, 2, 4).unwrap();
        let mut wrong_scratch = other.decode_scratch();
        for i in 0..4 {
            dec.push(i, &[0; 4]).unwrap();
        }
        assert_eq!(
            dec.finalize_into_with(&mut [0u8; 16], &mut wrong_scratch),
            Err(DecodeError::ScratchMismatch)
        );
        assert!(matches!(
            dec.finalize_into(&mut [0u8; 14]),
            Err(DecodeError::WrongOutputLen { .. })
        ));
    }
}
