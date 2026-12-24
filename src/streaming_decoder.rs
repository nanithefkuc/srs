//! Payload-lazy streaming decoder over GF(256) Cauchy matrices.

pub(crate) mod cache;
pub(crate) mod pattern;
pub(crate) mod recipe;

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use fgf::Elem;

use self::cache::RecipeCache;
use self::pattern::PatternKey;
use crate::codec::{Coded, Decoder};
use crate::error::{ConfigError, DecodeError};
use crate::matrices::coding_matrix::CodingMatrix;
use crate::transport::{PushOutcome, SymbolSink};
use crate::wire::Gf256;

/// Upper bound on the number of source symbols one GF(256) reconstruction may
/// combine.
pub(crate) const MAX_SOURCES: usize = 256;

/// Lazy, payload-deferred streaming decoder over [`Gf256`].
pub(crate) struct LazyDecoderState<C: CodingMatrix> {
    k: usize,
    m: usize,
    n: usize,
    symbol_len: usize,
    pub(crate) cauchy: C,
    pub(crate) payloads: Vec<u8>,
    pub(crate) staging: Vec<u8>,
    pattern: PatternKey,
    distinct: usize,
    received: usize,
}

impl<C: CodingMatrix> LazyDecoderState<C> {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        let cauchy = C::new(k, m).ok_or(ConfigError::TooManySymbols { cap: C::CAPACITY })?;
        let n = k + m;
        Ok(Self {
            k,
            m,
            n,
            symbol_len,
            cauchy,
            payloads: vec![0u8; n * symbol_len],
            staging: Vec::new(),
            pattern: PatternKey::empty(),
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

    pub(crate) const fn pattern_key(&self) -> PatternKey {
        self.pattern
    }

    pub(crate) fn reset(&mut self) {
        self.pattern = PatternKey::empty();
        self.distinct = 0;
        self.received = 0;
    }

    pub(crate) fn finalize_ref(&mut self) -> Result<Vec<u8>, DecodeError> {
        self.ensure_complete()?;
        let recipe = self.build_recipe()?;
        let mut out = vec![0u8; self.k * self.symbol_len];
        self.apply_recipe_into(&recipe, &mut out);
        Ok(out)
    }

    pub(crate) fn recipe_from_cache(
        &self,
        cache: &mut RecipeCache,
    ) -> Result<Arc<recipe::ReconstructionRecipe>, DecodeError> {
        let key = recipe::RecipeKey {
            k: self.k,
            m: self.m,
            engine: C::ENGINE,
            pattern: self.pattern,
        };
        if let Some(cached) = cache.get(key) {
            Ok(cached)
        } else {
            let built = Arc::new(self.build_recipe()?);
            cache.insert(key, Arc::clone(&built));
            Ok(built)
        }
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

    pub(crate) fn build_recipe(&self) -> Result<recipe::ReconstructionRecipe, DecodeError> {
        let mut missing_data = Vec::new();
        let mut present_data = Vec::new();
        for data_idx in 0..self.k {
            if self.pattern.get(data_idx) {
                present_data.push(data_idx);
            } else {
                missing_data.push(data_idx);
            }
        }

        let r = missing_data.len();
        let mut repair_cols = Vec::with_capacity(r);
        for repair in 0..self.m {
            if self.pattern.get(self.k + repair) {
                repair_cols.push(repair);
                if repair_cols.len() == r {
                    break;
                }
            }
        }
        if repair_cols.len() != r {
            return Err(DecodeError::InsufficientRank {
                rank: self.distinct,
                k: self.k,
            });
        }
        if r == 0 {
            return Ok(recipe::ReconstructionRecipe {
                missing_data,
                present_data,
                source_terms: Vec::new(),
            });
        }

        let row_vars: Vec<Elem<Gf256>> = repair_cols
            .iter()
            .map(|&repair| self.cauchy.y_var(repair))
            .collect();
        let col_vars: Vec<Elem<Gf256>> = missing_data
            .iter()
            .map(|&data_idx| self.cauchy.x_var(data_idx))
            .collect();
        let present_vars: Vec<Elem<Gf256>> = present_data
            .iter()
            .map(|&data_idx| self.cauchy.x_var(data_idx))
            .collect();
        let mut inverse = vec![Elem::<Gf256>::ZERO; r * r];
        let mut present_coefficients = vec![Elem::<Gf256>::ZERO; present_vars.len() * r];
        let mut cauchy_scratch = vec![Elem::<Gf256>::ZERO; structmat::cauchy_scratch_len(r)];
        structmat::cauchy_inverse_coefficients_into_scratch::<Gf256>(
            &mut inverse,
            &mut present_coefficients,
            &row_vars,
            &col_vars,
            &present_vars,
            &mut cauchy_scratch,
        )
        .expect("Cauchy coordinates are distinct and disjoint");

        let mut source_terms = Vec::with_capacity(self.k);
        for (repair_pos, &repair) in repair_cols.iter().enumerate() {
            let coefficients = (0..r)
                .map(|missing_pos| inverse[missing_pos * r + repair_pos])
                .collect();
            source_terms.push(recipe::SourceTerm {
                source_idx: self.k + repair,
                coefficients,
            });
        }
        for (present_pos, &data_idx) in present_data.iter().enumerate() {
            let coefficients = (0..r)
                .map(|missing_pos| present_coefficients[present_pos * r + missing_pos])
                .collect();
            source_terms.push(recipe::SourceTerm {
                source_idx: data_idx,
                coefficients,
            });
        }

        Ok(recipe::ReconstructionRecipe {
            missing_data,
            present_data,
            source_terms,
        })
    }

    pub(crate) fn apply_recipe_into(
        &mut self,
        recipe: &recipe::ReconstructionRecipe,
        out: &mut [u8],
    ) {
        let slen = self.symbol_len;
        debug_assert_eq!(out.len(), self.k * slen);

        for &data_idx in &recipe.present_data {
            let src = data_idx * slen;
            out[src..src + slen].copy_from_slice(&self.payloads[src..src + slen]);
        }

        let rows = recipe.missing_data.len();
        if rows == 0 {
            return;
        }

        let Self {
            payloads, staging, ..
        } = self;
        let single = rows == 1;
        let destination = if single {
            let start = recipe.missing_data[0] * slen;
            out[start..start + slen].fill(0);
            &mut out[start..start + slen]
        } else {
            staging.clear();
            staging.resize(rows * slen, 0);
            &mut staging[..]
        };

        let sources = recipe.source_terms.len();
        debug_assert!(sources <= MAX_SOURCES);
        let mut term_storage = [(&[][..], &[][..]); MAX_SOURCES];
        for (slot, term) in term_storage.iter_mut().zip(&recipe.source_terms) {
            let start = term.source_idx * slen;
            debug_assert_eq!(term.coefficients.len(), rows);
            *slot = (&term.coefficients[..], &payloads[start..start + slen]);
        }
        let terms = &term_storage[..sources];
        crate::payload::xor_scaled_bytes_rows_terms(destination, slen, rows, terms);

        if !single {
            for (row, &data_idx) in recipe.missing_data.iter().enumerate() {
                let out_start = data_idx * slen;
                out[out_start..out_start + slen]
                    .copy_from_slice(&staging[row * slen..(row + 1) * slen]);
            }
        }
    }
}

impl<C: CodingMatrix> SymbolSink for LazyDecoderState<C> {
    fn push(&mut self, idx: usize, payload: &[u8]) -> Result<PushOutcome, DecodeError> {
        if idx >= self.n {
            return Err(DecodeError::IndexOutOfRange {
                index: idx,
                n: self.n,
            });
        }
        if payload.len() != self.symbol_len {
            return Err(DecodeError::WrongPayloadLen {
                expected: self.symbol_len,
                got: payload.len(),
            });
        }
        if self.received >= self.n {
            return Err(DecodeError::TooManySymbols {
                cap: self.n,
                received: self.received,
            });
        }

        self.received += 1;
        if self.distinct >= self.k || self.pattern.get(idx) {
            return Ok(PushOutcome::Dependent);
        }

        let start = idx * self.symbol_len;
        self.payloads[start..start + self.symbol_len].copy_from_slice(payload);
        self.pattern.set(idx);
        self.distinct += 1;

        if self.distinct >= self.k {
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

    fn finalize(mut self) -> Result<Vec<u8>, DecodeError> {
        self.finalize_ref()
    }
}

impl<C: CodingMatrix> Coded for LazyDecoderState<C> {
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

impl<C: CodingMatrix> Decoder for LazyDecoderState<C> {
    type Scratch = RecipeCache;

    fn scratch(&self) -> RecipeCache {
        RecipeCache::new(16)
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
        self.ensure_complete()?;
        let expected = self.k * self.symbol_len;
        if out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: out.len(),
            });
        }
        let recipe = self.build_recipe()?;
        self.apply_recipe_into(&recipe, out);
        Ok(())
    }

    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut RecipeCache,
    ) -> Result<(), DecodeError> {
        self.ensure_complete()?;
        let expected = self.k * self.symbol_len;
        if out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: out.len(),
            });
        }
        let recipe = self.recipe_from_cache(scratch)?;
        self.apply_recipe_into(&recipe, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::BatchCodec;
    use crate::matrices::cauchy::CauchyView;
    use crate::matrices::good_cauchy::GoodCauchyView;

    fn k_subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
        if k > n {
            return Vec::new();
        }
        let mut result = Vec::new();
        let mut state: Vec<usize> = (0..k).collect();
        loop {
            result.push(state.clone());
            let mut i = k - 1;
            loop {
                if state[i] < n - k + i {
                    state[i] += 1;
                    for j in (i + 1)..k {
                        state[j] = state[j - 1] + 1;
                    }
                    break;
                }
                if i == 0 {
                    return result;
                }
                i -= 1;
            }
        }
    }

    #[test]
    fn recipe_cache_records_hits_misses_and_separates_engines() {
        let (k, m, slen) = (4, 3, 32);
        let data: Vec<u8> = (0..k * slen).map(|i| i as u8).collect();
        let good = BatchCodec::<GoodCauchyView>::new(k, m, slen).unwrap();
        let standard = BatchCodec::<CauchyView>::new(k, m, slen).unwrap();
        let good_symbols = good.encode(&data).unwrap();
        let standard_symbols = standard.encode(&data).unwrap();
        let arrival = [k, k + 1, 2, 3];
        let mut cache = RecipeCache::new(8);

        let mut good_dec = LazyDecoderState::<GoodCauchyView>::new(k, m, slen).unwrap();
        for &idx in &arrival {
            good_dec.push(idx, &good_symbols[idx]).unwrap();
        }
        let mut out = vec![0u8; k * slen];
        good_dec.finalize_into_with(&mut out, &mut cache).unwrap();
        assert_eq!(out, data);
        assert_eq!((cache.misses(), cache.hits()), (1, 0));

        good_dec.finalize_into_with(&mut out, &mut cache).unwrap();
        assert_eq!((cache.misses(), cache.hits()), (1, 1));

        let mut std_dec = LazyDecoderState::<CauchyView>::new(k, m, slen).unwrap();
        for &idx in &arrival {
            std_dec.push(idx, &standard_symbols[idx]).unwrap();
        }
        std_dec.finalize_into_with(&mut out, &mut cache).unwrap();
        assert_eq!(out, data);
        assert_eq!((cache.misses(), cache.hits()), (2, 1));
    }

    #[test]
    fn roundtrip_all_subsets_and_error_paths() {
        let (k, m, slen) = (4, 3, 8);
        let data: Vec<u8> = (0..k * slen)
            .map(|i| (i as u8).wrapping_mul(17) ^ 0xA5)
            .collect();
        let std_codec = BatchCodec::<CauchyView>::new(k, m, slen).unwrap();
        let std_symbols = std_codec.encode(&data).unwrap();
        let good_codec = BatchCodec::<GoodCauchyView>::new(k, m, slen).unwrap();
        let good_symbols = good_codec.encode(&data).unwrap();
        for subset in k_subsets(k + m, k) {
            let mut sdec = LazyDecoderState::<CauchyView>::new(k, m, slen).unwrap();
            let mut gdec = LazyDecoderState::<GoodCauchyView>::new(k, m, slen).unwrap();
            for &idx in &subset {
                sdec.push(idx, &std_symbols[idx]).unwrap();
                gdec.push(idx, &good_symbols[idx]).unwrap();
            }
            assert_eq!(sdec.finalize().unwrap(), data);
            assert_eq!(gdec.finalize().unwrap(), data);
        }

        let mut dec = LazyDecoderState::<CauchyView>::new(3, 2, 4).unwrap();
        assert!(matches!(
            dec.push(5, &[0; 4]),
            Err(DecodeError::IndexOutOfRange { index: 5, n: 5 })
        ));
        assert!(matches!(
            dec.push(0, &[0; 3]),
            Err(DecodeError::WrongPayloadLen {
                expected: 4,
                got: 3
            })
        ));
        assert!(matches!(
            dec.finalize_ref(),
            Err(DecodeError::InsufficientRank { rank: 0, k: 3 })
        ));
        for i in 0..5 {
            let _ = dec.push(i % 3, &[0; 4]).unwrap();
        }
        assert!(matches!(
            dec.push(0, &[0; 4]),
            Err(DecodeError::TooManySymbols {
                cap: 5,
                received: 5
            })
        ));
    }

    #[test]
    fn vector_boundaries_and_finalize_into_checks() {
        let (k, m) = (4, 3);
        for slen in [1, 15, 16, 17, 31, 32, 33, 65] {
            let codec = BatchCodec::<GoodCauchyView>::new(k, m, slen).unwrap();
            let data: Vec<u8> = (0..k * slen)
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
                .collect();
            let symbols = codec.encode(&data).unwrap();
            for arrival in [[0, 1, 2, 3], [k, 1, 2, 3], [k, k + 1, 2, 3]] {
                let mut dec = LazyDecoderState::<GoodCauchyView>::new(k, m, slen).unwrap();
                for idx in arrival {
                    dec.push(idx, &symbols[idx]).unwrap();
                }
                let mut out = vec![0xFFu8; k * slen];
                dec.finalize_into(&mut out).unwrap();
                assert_eq!(out, data);
                if slen == 16 && arrival == [k, k + 1, 2, 3] {
                    assert!(matches!(
                        dec.finalize_into(&mut out[..k * slen - 1]),
                        Err(DecodeError::WrongOutputLen { .. })
                    ));
                    let mut cache = RecipeCache::new(1);
                    assert!(matches!(
                        dec.finalize_into_with(&mut out[..k * slen - 1], &mut cache),
                        Err(DecodeError::WrongOutputLen { .. })
                    ));
                }
            }
        }
    }
}
