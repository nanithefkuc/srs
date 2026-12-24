//! Batch (non-streaming) Cauchy Reed-Solomon encode and decode over GF(256).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;

use crate::codec::{BatchDecoder, BatchEncoder, Coded};
use crate::error::{ConfigError, DecodeError, EncodeError};
use crate::matrices::coding_matrix::CodingMatrix;
use crate::streaming_decoder::pattern::PatternKey;
use crate::wire::Gf256;

/// A batch (non-streaming) Cauchy Reed-Solomon codec configuration.
#[derive(Clone, Debug)]
pub(crate) struct BatchCodec<C: CodingMatrix> {
    k: usize,
    m: usize,
    symbol_len: usize,
    cauchy: C,
    coeffs: Vec<Elem<Gf256>>,
}

/// Caller-owned workspace for allocation-free steady-state batch decode.
#[derive(Debug)]
pub(crate) struct DecodeScratch {
    k: usize,
    m: usize,
    symbol_len: usize,
    repair_cols: Vec<usize>,
    present: Vec<usize>,
    missing: Vec<usize>,
    row_vars: Vec<Elem<Gf256>>,
    col_vars: Vec<Elem<Gf256>>,
    present_vars: Vec<Elem<Gf256>>,
    inverse: Vec<Elem<Gf256>>,
    lagrange: Vec<Elem<Gf256>>,
    flat_coeffs: Vec<Elem<Gf256>>,
    work: Vec<u8>,
    cached_pattern: Option<PatternKey>,
}

/// A prepared batch decode plan for one erasure pattern.
#[derive(Clone, Debug)]
pub(crate) struct DecodePlan {
    k: usize,
    m: usize,
    symbol_len: usize,
    missing_data: Vec<usize>,
    pattern: PatternKey,
    term_of: [u16; 256],
    coefficients: Box<[Elem<Gf256>]>,
    staging: Vec<u8>,
}

impl DecodePlan {
    pub(crate) const fn k(&self) -> usize {
        self.k
    }

    pub(crate) const fn m(&self) -> usize {
        self.m
    }

    pub(crate) const fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    pub(crate) fn erasure_count(&self) -> usize {
        self.missing_data.len()
    }

    pub(crate) fn missing_indices(&self) -> &[usize] {
        &self.missing_data
    }

    fn term_ordinal(
        &self,
        idx: usize,
        payload: &[u8],
        seen: &mut [bool; 256],
    ) -> Result<usize, DecodeError> {
        let n = self.k + self.m;
        if idx >= n {
            return Err(DecodeError::IndexOutOfRange { index: idx, n });
        }
        if !self.pattern.get(idx) {
            return Err(DecodeError::UnexpectedIndex { index: idx });
        }
        if seen[idx] {
            return Err(DecodeError::DuplicateIndex { index: idx });
        }
        seen[idx] = true;
        if payload.len() != self.symbol_len {
            return Err(DecodeError::WrongPayloadLen {
                expected: self.symbol_len,
                got: payload.len(),
            });
        }
        Ok(self.term_of[idx] as usize)
    }

    pub(crate) fn reconstruct_missing_into(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let r = self.erasure_count();
        if symbols.len() != self.k {
            return Err(DecodeError::WrongCount {
                expected: self.k,
                got: symbols.len(),
            });
        }
        let expected = r * self.symbol_len;
        if missing_out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: missing_out.len(),
            });
        }
        let mut seen = [false; 256];
        let mut term_storage = [(&[][..], &[][..]); 256];
        for &(idx, payload) in symbols {
            let ordinal = self.term_ordinal(idx, payload, &mut seen)?;
            term_storage[ordinal] = (&self.coefficients[ordinal * r..(ordinal + 1) * r], payload);
        }
        if r == 0 {
            return Ok(());
        }
        missing_out.fill(0);
        let terms = &term_storage[..self.k];
        crate::payload::xor_scaled_bytes_rows_terms(missing_out, self.symbol_len, r, terms);
        Ok(())
    }

    pub(crate) fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let k = self.k;
        let symbol_len = self.symbol_len;
        let r = self.erasure_count();
        if symbols.len() != k {
            return Err(DecodeError::WrongCount {
                expected: k,
                got: symbols.len(),
            });
        }
        let expected = k * symbol_len;
        if out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: out.len(),
            });
        }
        let mut seen = [false; 256];
        let mut term_storage = [(&[][..], &[][..]); 256];
        for &(idx, payload) in symbols {
            let ordinal = self.term_ordinal(idx, payload, &mut seen)?;
            term_storage[ordinal] = (&self.coefficients[ordinal * r..(ordinal + 1) * r], payload);
            if idx < k {
                out[idx * symbol_len..(idx + 1) * symbol_len].copy_from_slice(payload);
            }
        }
        if r == 0 {
            return Ok(());
        }
        let terms = &term_storage[..k];
        if r == 1 {
            let start = self.missing_data[0] * symbol_len;
            let dst = &mut out[start..start + symbol_len];
            dst.fill(0);
            crate::payload::xor_scaled_bytes_rows_terms(dst, symbol_len, 1, terms);
            return Ok(());
        }
        {
            let dst = &mut self.staging[..r * symbol_len];
            dst.fill(0);
            crate::payload::xor_scaled_bytes_rows_terms(dst, symbol_len, r, terms);
        }
        for (row, &data_idx) in self.missing_data.iter().enumerate() {
            out[data_idx * symbol_len..(data_idx + 1) * symbol_len]
                .copy_from_slice(&self.staging[row * symbol_len..(row + 1) * symbol_len]);
        }
        Ok(())
    }
}

impl<C: CodingMatrix> BatchCodec<C> {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        let cauchy = C::new(k, m).ok_or(ConfigError::TooManySymbols { cap: C::CAPACITY })?;
        let coeffs = cauchy.coefficient_matrix();
        Ok(Self {
            k,
            m,
            symbol_len,
            cauchy,
            coeffs,
        })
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

    #[cfg(test)]
    pub(crate) fn encode(&self, data: &[u8]) -> Result<Vec<Vec<u8>>, EncodeError> {
        let expected = self.k * self.symbol_len;
        if data.len() != expected {
            return Err(EncodeError::WrongInputLen {
                expected,
                got: data.len(),
            });
        }
        let mut symbols: Vec<Vec<u8>> = Vec::with_capacity(self.n());
        for i in 0..self.k {
            let start = i * self.symbol_len;
            symbols.push(data[start..start + self.symbol_len].to_vec());
        }
        let mut repairs = vec![0u8; self.m * self.symbol_len];
        self.encode_into(data, &mut repairs)?;
        for j in 0..self.m {
            let start = j * self.symbol_len;
            symbols.push(repairs[start..start + self.symbol_len].to_vec());
        }
        Ok(symbols)
    }

    pub(crate) fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        let din = self.k * self.symbol_len;
        if data.len() != din {
            return Err(EncodeError::WrongInputLen {
                expected: din,
                got: data.len(),
            });
        }
        let dout = self.m * self.symbol_len;
        if repairs.len() != dout {
            return Err(EncodeError::WrongOutputLen {
                expected: dout,
                got: repairs.len(),
            });
        }
        repairs.fill(0);
        let mut term_storage = [(&[][..], &[][..]); 256];
        for (i, term) in term_storage.iter_mut().enumerate().take(self.k) {
            *term = (
                &self.coeffs[i * self.m..(i + 1) * self.m],
                &data[i * self.symbol_len..(i + 1) * self.symbol_len],
            );
        }
        let terms = &term_storage[..self.k];
        crate::payload::xor_scaled_bytes_rows_terms(repairs, self.symbol_len, self.m, terms);
        Ok(())
    }

    pub(crate) fn decode_scratch(&self) -> DecodeScratch {
        let max_e = self.k.min(self.m);
        DecodeScratch {
            k: self.k,
            m: self.m,
            symbol_len: self.symbol_len,
            repair_cols: Vec::with_capacity(max_e),
            present: Vec::with_capacity(self.k),
            missing: Vec::with_capacity(max_e),
            row_vars: Vec::with_capacity(max_e),
            col_vars: Vec::with_capacity(max_e),
            present_vars: Vec::with_capacity(self.k),
            inverse: vec![Elem::<Gf256>::ZERO; max_e * max_e],
            lagrange: vec![Elem::<Gf256>::ZERO; structmat::cauchy_scratch_len(max_e)],
            flat_coeffs: vec![Elem::<Gf256>::ZERO; self.k * max_e],
            work: vec![0u8; max_e * self.symbol_len],
            cached_pattern: None,
        }
    }

    pub(crate) fn decode_into(
        &self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let mut scratch = self.decode_scratch();
        self.decode_into_with(symbols, out, &mut scratch)
    }

    pub(crate) fn decode_into_with(
        &self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut DecodeScratch,
    ) -> Result<(), DecodeError> {
        let k = self.k;
        let symbol_len = self.symbol_len;
        self.check_decode_input(symbols, scratch)?;
        let expected = k * symbol_len;
        if out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: out.len(),
            });
        }
        let (r, pattern) = self.partition_symbols(symbols, scratch)?;

        for &(idx, payload) in symbols {
            if idx < k {
                out[idx * symbol_len..(idx + 1) * symbol_len].copy_from_slice(payload);
            }
        }
        if r == 0 {
            return Ok(());
        }

        if scratch.cached_pattern != Some(pattern) {
            self.build_coefficients(scratch);
            scratch.cached_pattern = Some(pattern);
        }
        if r == 1 {
            let start = scratch.missing[0] * symbol_len;
            Self::apply_coefficients(
                &scratch.flat_coeffs,
                symbols,
                r,
                &mut out[start..start + symbol_len],
            );
            return Ok(());
        }
        {
            let dst = &mut scratch.work[..r * symbol_len];
            Self::apply_coefficients(&scratch.flat_coeffs, symbols, r, dst);
        }
        for (row, &data_idx) in scratch.missing.iter().enumerate() {
            out[data_idx * symbol_len..(data_idx + 1) * symbol_len]
                .copy_from_slice(&scratch.work[row * symbol_len..(row + 1) * symbol_len]);
        }
        Ok(())
    }

    pub(crate) fn reconstruct_missing_into(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let mut scratch = self.decode_scratch();
        self.reconstruct_missing_into_with(symbols, missing_out, &mut scratch)
    }

    pub(crate) fn reconstruct_missing_into_with(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
        scratch: &mut DecodeScratch,
    ) -> Result<(), DecodeError> {
        self.check_decode_input(symbols, scratch)?;
        let (r, pattern) = self.partition_symbols(symbols, scratch)?;
        let expected = r * self.symbol_len;
        if missing_out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: missing_out.len(),
            });
        }
        if r == 0 {
            return Ok(());
        }
        if scratch.cached_pattern != Some(pattern) {
            self.build_coefficients(scratch);
            scratch.cached_pattern = Some(pattern);
        }
        Self::apply_coefficients(&scratch.flat_coeffs, symbols, r, missing_out);
        Ok(())
    }

    pub(crate) fn prepare_decode(&self, indices: &[usize]) -> Result<DecodePlan, DecodeError> {
        let k = self.k;
        let n = self.n();
        if indices.len() != k {
            return Err(DecodeError::WrongCount {
                expected: k,
                got: indices.len(),
            });
        }
        let mut seen = [false; 256];
        let mut pattern = PatternKey::empty();
        let mut present = Vec::with_capacity(k);
        let mut repair_cols = Vec::with_capacity(k.min(self.m));
        for &idx in indices {
            if idx >= n {
                return Err(DecodeError::IndexOutOfRange { index: idx, n });
            }
            if seen[idx] {
                return Err(DecodeError::DuplicateIndex { index: idx });
            }
            seen[idx] = true;
            pattern.set(idx);
            if idx < k {
                present.push(idx);
            } else {
                repair_cols.push(idx - k);
            }
        }
        let missing: Vec<usize> = (0..k).filter(|&i| !seen[i]).collect();
        let r = repair_cols.len();
        debug_assert_eq!(missing.len(), r);

        let mut term_of = [u16::MAX; 256];
        for (ordinal, &repair) in repair_cols.iter().enumerate() {
            term_of[k + repair] = ordinal as u16;
        }
        for (pos, &data_idx) in present.iter().enumerate() {
            term_of[data_idx] = (r + pos) as u16;
        }

        let mut flat_coeffs = vec![Elem::<Gf256>::ZERO; k * r];
        let mut row_vars = Vec::with_capacity(r);
        let mut col_vars = Vec::with_capacity(r);
        let mut present_vars = Vec::with_capacity(present.len());
        let mut inverse = vec![Elem::<Gf256>::ZERO; r * r];
        let mut lagrange = vec![Elem::<Gf256>::ZERO; structmat::cauchy_scratch_len(r)];
        self.fused_coefficients(
            &repair_cols,
            &present,
            &missing,
            &mut row_vars,
            &mut col_vars,
            &mut present_vars,
            &mut inverse,
            &mut lagrange,
            &mut flat_coeffs,
        );

        Ok(DecodePlan {
            k,
            m: self.m,
            symbol_len: self.symbol_len,
            missing_data: missing,
            pattern,
            term_of,
            coefficients: flat_coeffs.into_boxed_slice(),
            staging: vec![0u8; r * self.symbol_len],
        })
    }

    fn check_decode_input(
        &self,
        symbols: &[(usize, &[u8])],
        scratch: &DecodeScratch,
    ) -> Result<(), DecodeError> {
        if (scratch.k, scratch.m, scratch.symbol_len) != (self.k, self.m, self.symbol_len) {
            return Err(DecodeError::ScratchMismatch);
        }
        if symbols.len() != self.k {
            return Err(DecodeError::WrongCount {
                expected: self.k,
                got: symbols.len(),
            });
        }
        Ok(())
    }

    fn partition_symbols(
        &self,
        symbols: &[(usize, &[u8])],
        scratch: &mut DecodeScratch,
    ) -> Result<(usize, PatternKey), DecodeError> {
        let k = self.k;
        let n = self.n();
        let symbol_len = self.symbol_len;
        debug_assert!(n <= 256);
        let mut seen = [false; 256];
        let mut pattern = PatternKey::empty();
        scratch.repair_cols.clear();
        scratch.present.clear();
        for &(idx, payload) in symbols {
            if idx >= n {
                return Err(DecodeError::IndexOutOfRange { index: idx, n });
            }
            if seen[idx] {
                return Err(DecodeError::DuplicateIndex { index: idx });
            }
            if payload.len() != symbol_len {
                return Err(DecodeError::WrongPayloadLen {
                    expected: symbol_len,
                    got: payload.len(),
                });
            }
            seen[idx] = true;
            pattern.set(idx);
            if idx < k {
                scratch.present.push(idx);
            } else {
                scratch.repair_cols.push(idx - k);
            }
        }
        scratch.missing.clear();
        for (i, &was_seen) in seen[..k].iter().enumerate() {
            if !was_seen {
                scratch.missing.push(i);
            }
        }
        debug_assert_eq!(scratch.missing.len(), scratch.repair_cols.len());
        Ok((scratch.repair_cols.len(), pattern))
    }

    fn build_coefficients(&self, scratch: &mut DecodeScratch) {
        let DecodeScratch {
            repair_cols,
            present,
            missing,
            row_vars,
            col_vars,
            present_vars,
            inverse,
            lagrange,
            flat_coeffs,
            ..
        } = scratch;
        self.fused_coefficients(
            repair_cols,
            present,
            missing,
            row_vars,
            col_vars,
            present_vars,
            inverse,
            lagrange,
            flat_coeffs,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_coefficients(
        &self,
        repair_cols: &[usize],
        present: &[usize],
        missing: &[usize],
        row_vars: &mut Vec<Elem<Gf256>>,
        col_vars: &mut Vec<Elem<Gf256>>,
        present_vars: &mut Vec<Elem<Gf256>>,
        inverse: &mut [Elem<Gf256>],
        lagrange: &mut [Elem<Gf256>],
        flat_coeffs: &mut [Elem<Gf256>],
    ) {
        let r = repair_cols.len();
        let present_len = present.len();
        debug_assert_eq!(missing.len(), r);
        debug_assert_eq!(present_len, self.k - r);
        if r == 0 {
            return;
        }
        row_vars.clear();
        for &repair in repair_cols {
            row_vars.push(self.cauchy.y_var(repair));
        }
        col_vars.clear();
        for &data_idx in missing {
            col_vars.push(self.cauchy.x_var(data_idx));
        }
        present_vars.clear();
        for &data_idx in present {
            present_vars.push(self.cauchy.x_var(data_idx));
        }
        let (repair_terms, present_terms) = flat_coeffs.split_at_mut(r * r);
        structmat::cauchy_inverse_coefficients_into_scratch::<Gf256>(
            &mut inverse[..r * r],
            &mut present_terms[..present_len * r],
            row_vars,
            col_vars,
            present_vars,
            lagrange,
        )
        .expect("Cauchy coordinates are distinct and disjoint");

        for j in 0..r {
            for i in 0..r {
                repair_terms[i * r + j] = inverse[j * r + i];
            }
        }
    }

    fn apply_coefficients(
        flat_coeffs: &[Elem<Gf256>],
        symbols: &[(usize, &[u8])],
        r: usize,
        dst: &mut [u8],
    ) {
        let k = symbols.len();
        let symbol_len = dst.len() / r;
        dst.fill(0);
        let mut term_storage = [(&[][..], &[][..]); 256];
        let mut repair_pos = 0;
        let mut present_pos = 0;
        for &(idx, payload) in symbols {
            if idx < k {
                term_storage[r + present_pos] = (
                    &flat_coeffs[r * r + present_pos * r..r * r + (present_pos + 1) * r],
                    payload,
                );
                present_pos += 1;
            } else {
                term_storage[repair_pos] =
                    (&flat_coeffs[repair_pos * r..(repair_pos + 1) * r], payload);
                repair_pos += 1;
            }
        }
        debug_assert_eq!(repair_pos, r);
        let terms = &term_storage[..k];
        crate::payload::xor_scaled_bytes_rows_terms(dst, symbol_len, r, terms);
    }

    #[cfg(test)]
    fn decode_reference(&self, symbols: &[(usize, &[u8])]) -> Result<Vec<u8>, DecodeError> {
        use gfm::dense::{Matrix, Ple};

        let k = self.k;
        let symbol_len = self.symbol_len;
        let stride = k + symbol_len;
        let mut augmented = Matrix::<Gf256>::zeros(k, stride)
            .expect("augmented matrix dimensions are internally consistent");
        for (row, &(idx, payload)) in symbols.iter().enumerate() {
            if idx < k {
                augmented.set(row, idx, Elem::<Gf256>::ONE);
            } else {
                let repair = idx - k;
                for col in 0..k {
                    augmented.set(row, col, self.cauchy.get(col, repair));
                }
            }
            for (p, &byte) in payload.iter().enumerate() {
                augmented.set(row, k + p, Elem::<Gf256>::from_raw(byte));
            }
        }
        let ple = Ple::decompose(augmented);
        if ple.rank() != k {
            return Err(DecodeError::InsufficientRank {
                rank: ple.rank(),
                k,
            });
        }
        let mut reduced = Matrix::<Gf256>::zeros(k, stride)
            .expect("augmented matrix dimensions are internally consistent");
        ple.rref_into(&mut reduced);
        let mut out = vec![0u8; k * symbol_len];
        for row in 0..k {
            out[row * symbol_len..(row + 1) * symbol_len].copy_from_slice(&reduced.row(row)[k..]);
        }
        Ok(out)
    }
}

impl<C: CodingMatrix> Coded for BatchCodec<C> {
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

impl<C: CodingMatrix> BatchEncoder for BatchCodec<C> {
    type Scratch = ();

    fn scratch(&self) {}

    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        BatchCodec::encode_into(self, data, repairs)
    }

    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        _scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError> {
        BatchCodec::encode_into(self, data, repairs)
    }
}

impl<C: CodingMatrix> BatchDecoder for BatchCodec<C> {
    type Scratch = DecodeScratch;

    fn scratch(&self) -> Self::Scratch {
        self.decode_scratch()
    }

    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        BatchCodec::decode_into(self, symbols, out)
    }

    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        BatchCodec::decode_into_with(self, symbols, out, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrices::cauchy::CauchyView;
    use crate::matrices::good_cauchy::GoodCauchyView;

    #[test]
    fn optimized_decode_and_plans_match_rref_reference() {
        let cases = [
            (1usize, 1usize, 2usize),
            (4, 2, 16),
            (8, 4, 64),
            (6, 6, 33),
            (16, 8, 100),
            (32, 16, 64),
        ];
        for &(k, m, slen) in &cases {
            let n = k + m;
            let data: Vec<u8> = (0..k * slen)
                .map(|x| (x.wrapping_mul(131) + 7) as u8)
                .collect();
            let mut subsets: Vec<Vec<usize>> = Vec::new();
            subsets.push((0..k).collect());
            for erase_count in 1..=m.min(k) {
                for shift in 0..k.max(1) {
                    if subsets.len() >= 32 {
                        break;
                    }
                    let mut erased: Vec<usize> =
                        (0..erase_count).map(|t| (shift + t * 3) % k).collect();
                    erased.sort_unstable();
                    erased.dedup();
                    let mut subset: Vec<usize> = (0..k).filter(|i| !erased.contains(i)).collect();
                    subset.extend((0..erased.len()).map(|t| k + (shift + t) % m));
                    subset.sort_unstable();
                    if !subsets.contains(&subset) {
                        subsets.push(subset);
                    }
                }
            }
            if m >= k {
                subsets.push((k..n).collect());
            }

            macro_rules! check {
                ($c:expr) => {
                    let symbols = $c.encode(&data).unwrap();
                    let mut scratch = $c.decode_scratch();
                    for subset in &subsets {
                        let received: Vec<(usize, &[u8])> = subset
                            .iter()
                            .map(|&idx| (idx, symbols[idx].as_slice()))
                            .collect();
                        let r = subset.iter().filter(|&&idx| idx >= k).count();
                        let mut out = vec![0xABu8; k * slen];
                        $c.decode_into_with(&received, &mut out, &mut scratch)
                            .unwrap();
                        let refr = $c.decode_reference(&received).unwrap();
                        assert_eq!(out, refr);
                        assert_eq!(out, data);

                        let mut missing_out = vec![0x5Au8; r * slen];
                        $c.reconstruct_missing_into_with(&received, &mut missing_out, &mut scratch)
                            .unwrap();
                        let mut plan = $c.prepare_decode(&subset).unwrap();
                        assert_eq!(plan.k(), k);
                        assert_eq!(plan.m(), m);
                        assert_eq!(plan.symbol_len(), slen);
                        assert_eq!(plan.erasure_count(), r);
                        let missing: Vec<usize> = (0..k).filter(|i| !subset.contains(i)).collect();
                        assert_eq!(plan.missing_indices(), &missing[..]);
                        let mut plan_full = vec![0x5Au8; k * slen];
                        plan.decode_into(&received, &mut plan_full).unwrap();
                        assert_eq!(plan_full, data);
                        let mut plan_missing = vec![0xA5u8; r * slen];
                        plan.reconstruct_missing_into(&received, &mut plan_missing)
                            .unwrap();
                        assert_eq!(plan_missing, missing_out);
                    }
                };
            }
            check!(BatchCodec::<GoodCauchyView>::new(k, m, slen).unwrap());
            check!(BatchCodec::<CauchyView>::new(k, m, slen).unwrap());
        }
    }

    #[test]
    fn batch_validation_errors_are_reported() {
        assert!(matches!(
            BatchCodec::<CauchyView>::new(0, 2, 4),
            Err(ConfigError::ZeroDimension)
        ));
        assert!(matches!(
            BatchCodec::<CauchyView>::new(2, 2, 0),
            Err(ConfigError::ZeroSymbolLen)
        ));
        assert!(matches!(
            BatchCodec::<CauchyView>::new(255, 2, 4),
            Err(ConfigError::TooManySymbols { cap: 256 })
        ));
        let c = BatchCodec::<CauchyView>::new(4, 2, 8).unwrap();
        let other = BatchCodec::<CauchyView>::new(5, 2, 8).unwrap();
        let data = vec![7u8; 32];
        let symbols = c.encode(&data).unwrap();
        assert!(matches!(
            c.encode_into(&data[..31], &mut [0u8; 16]),
            Err(EncodeError::WrongInputLen { .. })
        ));
        assert!(matches!(
            c.encode_into(&data, &mut [0u8; 15]),
            Err(EncodeError::WrongOutputLen { .. })
        ));
        let mut wrong_scratch = other.decode_scratch();
        let received: Vec<(usize, &[u8])> = vec![
            (1, symbols[1].as_slice()),
            (3, symbols[3].as_slice()),
            (4, symbols[4].as_slice()),
            (5, symbols[5].as_slice()),
        ];
        assert_eq!(
            c.decode_into_with(&received, &mut [0u8; 32], &mut wrong_scratch),
            Err(DecodeError::ScratchMismatch)
        );
        assert!(matches!(
            c.decode_into(&received[..3], &mut [0u8; 32]),
            Err(DecodeError::WrongCount { .. })
        ));
        assert!(matches!(
            c.decode_into(&received, &mut [0u8; 31]),
            Err(DecodeError::WrongOutputLen { .. })
        ));
        assert!(matches!(
            c.reconstruct_missing_into(&received, &mut [0u8; 15]),
            Err(DecodeError::WrongOutputLen { .. })
        ));
        let mut plan = c.prepare_decode(&[1, 3, 4, 5]).unwrap();
        assert!(matches!(
            plan.decode_into(
                &[
                    (0, symbols[0].as_slice()),
                    (3, symbols[3].as_slice()),
                    (4, symbols[4].as_slice()),
                    (5, symbols[5].as_slice()),
                ],
                &mut [0u8; 32]
            ),
            Err(DecodeError::UnexpectedIndex { index: 0 })
        ));
        assert!(matches!(
            plan.reconstruct_missing_into(&received, &mut [0u8; 15]),
            Err(DecodeError::WrongOutputLen { .. })
        ));
    }
}
