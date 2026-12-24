//! Payload-lazy additive-FFT erasure decoder.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use butterfly_fft::transform::TransformPlan;
use fgf::Elem;

use super::generator::generator_row;
use super::locator::{ErasureLocator, LocatorScratch};
use super::profile::{Profile, zeroed_bytes};
use super::recovery::{RecoveryScratch, recover_rows};
use super::tables::LogExpHandle;
use super::targeted::TargetedInverse;
use super::{Field, resolve_plan};
use crate::codec::{Coded, Decoder};
use crate::error::{ConfigError, DecodeError};
use crate::transport::{PushOutcome, SymbolSink};

pub(crate) use super::crossover::targeted_max_missing;

/// Lazy erasure decoder for [`super::encoder::SystematicEncoder`].
#[derive(Clone, Debug)]
pub(crate) struct LazyDecoderState<F: Field> {
    pub(crate) profile: Profile<F>,
    pub(crate) plan: Arc<TransformPlan<F>>,
    tables: LogExpHandle<F>,
    pub(crate) payloads: Vec<u8>,
    pub(crate) received_bits: Vec<u64>,
    distinct: usize,
    received: usize,
    #[cfg(feature = "std")]
    pub(crate) systematic_locator: std::sync::OnceLock<Arc<ErasureLocator<F>>>,
    #[cfg(not(feature = "std"))]
    pub(crate) systematic_locator: Arc<ErasureLocator<F>>,
}

/// Reusable workspace for allocation-free additive-FFT decoding.
#[derive(Debug)]
pub(crate) struct DecodeScratch<F: Field> {
    pub(crate) k: usize,
    pub(crate) m: usize,
    pub(crate) symbol_len: usize,
    pub(crate) transform_size: usize,
    pub(crate) targeted_max: usize,
    pub(crate) missing_data: Vec<usize>,
    pub(crate) known: Vec<bool>,
    pub(crate) locator: ErasureLocator<F>,
    pub(crate) locator_scratch: LocatorScratch,
    pub(crate) recovery: RecoveryScratch,
    pub(crate) recovered: Vec<u8>,
    pub(crate) repair_indices: Vec<usize>,
    pub(crate) generator: Vec<Elem<F>>,
    pub(crate) system: Vec<Elem<F>>,
    pub(crate) inverse: Vec<Elem<F>>,
    targeted_inverse: TargetedInverse<F>,
    pub(crate) coefficients: Vec<Elem<F>>,
    pub(crate) residuals: Vec<u8>,
}

impl<F: Field> DecodeScratch<F> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            k: 0,
            m: 0,
            symbol_len: 0,
            transform_size: 0,
            targeted_max: 0,
            missing_data: Vec::new(),
            known: Vec::new(),
            locator: ErasureLocator::for_domain(0),
            locator_scratch: LocatorScratch::new(),
            recovery: RecoveryScratch::new(),
            recovered: Vec::new(),
            repair_indices: Vec::new(),
            generator: Vec::new(),
            system: Vec::new(),
            inverse: Vec::new(),
            targeted_inverse: TargetedInverse::new(0),
            coefficients: Vec::new(),
            residuals: Vec::new(),
        }
    }
}

impl<F: Field> Default for DecodeScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Field> LazyDecoderState<F> {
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
        let payloads = zeroed_bytes(profile.transform_size * symbol_len)
            .ok_or(ConfigError::TooManySymbols { cap })?;
        let bit_words = profile.n.div_ceil(64);
        let mut received_bits = Vec::new();
        received_bits
            .try_reserve_exact(bit_words)
            .map_err(|_| ConfigError::TooManySymbols { cap })?;
        received_bits.resize(bit_words, 0);
        let plan = resolve_plan::<F>(profile.transform_size);
        let tables = LogExpHandle::<F>::load();
        #[cfg(not(feature = "std"))]
        let systematic_locator = {
            let known: Vec<bool> = (0..profile.transform_size)
                .map(|index| index >= profile.k)
                .collect();
            Arc::new(ErasureLocator::new(&plan, &known, tables.get()))
        };
        Ok(Self {
            profile,
            plan,
            tables,
            payloads,
            received_bits,
            distinct: 0,
            received: 0,
            #[cfg(feature = "std")]
            systematic_locator: std::sync::OnceLock::new(),
            #[cfg(not(feature = "std"))]
            systematic_locator,
        })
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
    pub(crate) const fn n(&self) -> usize {
        self.profile.n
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

    #[must_use]
    pub(crate) const fn rank(&self) -> usize {
        self.distinct
    }

    #[must_use]
    pub(crate) const fn received(&self) -> usize {
        self.received
    }

    #[must_use]
    pub(crate) fn has_symbol(&self, index: usize) -> bool {
        index < self.profile.n && self.bit(index)
    }

    pub(crate) fn reset(&mut self) {
        self.received_bits.fill(0);
        self.distinct = 0;
        self.received = 0;
    }

    pub(crate) fn finalize_ref(&self) -> Result<Vec<u8>, DecodeError> {
        self.ensure_complete()?;
        let mut output = zeroed_bytes(self.profile.k * self.profile.symbol_len)
            .expect("profile validated output allocation size");
        let mut scratch = self.decode_scratch();
        self.finalize_complete_into(&mut output, &mut scratch)?;
        Ok(output)
    }

    #[must_use]
    pub(crate) fn decode_scratch(&self) -> DecodeScratch<F> {
        let k = self.profile.k;
        let symbol_len = self.profile.symbol_len;
        let transform_size = self.profile.transform_size;
        let targeted = targeted_max_missing::<F>(k, transform_size, symbol_len).min(self.profile.m);
        let _ = self.systematic_locator();
        // Pre-size recovery buffers when the locator path is reachable so even
        // an unseen erasure pattern runs allocation-free after scratch warm-up.
        let (recovery, recovered) = if targeted < self.profile.m {
            (
                RecoveryScratch::for_domain(transform_size * symbol_len),
                vec![0u8; k * symbol_len],
            )
        } else {
            (RecoveryScratch::new(), vec![0u8; targeted * symbol_len])
        };
        DecodeScratch {
            k,
            m: self.profile.m,
            symbol_len,
            transform_size,
            targeted_max: targeted,
            missing_data: Vec::with_capacity(k),
            known: vec![false; transform_size],
            locator: ErasureLocator::for_domain(transform_size),
            locator_scratch: LocatorScratch::for_domain(transform_size),
            recovery,
            recovered,
            repair_indices: Vec::with_capacity(targeted),
            generator: vec![Elem::<F>::ZERO; targeted * k],
            system: vec![Elem::<F>::ZERO; targeted * targeted],
            inverse: vec![Elem::<F>::ZERO; targeted * targeted],
            targeted_inverse: TargetedInverse::new(targeted),
            coefficients: vec![Elem::<F>::ZERO; targeted],
            residuals: vec![0u8; targeted * symbol_len],
        }
    }

    pub(crate) fn ensure_decode_scratch(
        &self,
        scratch: &mut DecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        if scratch.k == 0 {
            *scratch = self.decode_scratch();
            return Ok(());
        }
        let geometry = (
            self.profile.k,
            self.profile.m,
            self.profile.symbol_len,
            self.profile.transform_size,
        );
        if (
            scratch.k,
            scratch.m,
            scratch.symbol_len,
            scratch.transform_size,
        ) != geometry
        {
            return Err(DecodeError::ScratchMismatch);
        }
        Ok(())
    }

    pub(crate) fn systematic_locator(&self) -> &Arc<ErasureLocator<F>> {
        #[cfg(feature = "std")]
        {
            self.systematic_locator.get_or_init(|| {
                super::locator::systematic_locators::<F>().get(&self.plan, self.profile.k)
            })
        }
        #[cfg(not(feature = "std"))]
        {
            &self.systematic_locator
        }
    }

    pub(crate) fn finalize_complete_into(
        &self,
        output: &mut [u8],
        scratch: &mut DecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        self.ensure_decode_scratch(scratch)?;
        let symbol_len = self.profile.symbol_len;
        scratch.missing_data.clear();
        for data in 0..self.profile.k {
            let start = data * symbol_len;
            if self.bit(data) {
                output[start..start + symbol_len]
                    .copy_from_slice(&self.payloads[start..start + symbol_len]);
            } else {
                output[start..start + symbol_len].fill(0);
                scratch.missing_data.push(data);
            }
        }
        if scratch.missing_data.is_empty() {
            return Ok(());
        }
        if scratch.missing_data.len() <= scratch.targeted_max {
            return self.finalize_targeted_into(output, scratch);
        }
        self.finalize_locator_into(output, scratch)
    }

    pub(crate) fn finalize_locator_into(
        &self,
        output: &mut [u8],
        scratch: &mut DecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        let symbol_len = self.profile.symbol_len;
        let plan = &self.plan;
        let tables = self.tables.get();
        let DecodeScratch {
            missing_data,
            known,
            locator,
            locator_scratch,
            recovery,
            recovered,
            ..
        } = scratch;

        known.fill(false);
        for wire_index in 0..self.profile.n {
            if self.bit(wire_index) {
                known[self.profile.evaluation_index(wire_index)] = true;
            }
        }

        locator.recompute(plan, known, tables, locator_scratch);
        let recovered = fit(recovered, missing_data.len() * symbol_len);
        recover_rows(
            plan,
            locator,
            &self.payloads,
            symbol_len,
            missing_data,
            recovery,
            recovered,
        );

        for (row, &data) in missing_data.iter().enumerate() {
            let destination = data * symbol_len;
            output[destination..destination + symbol_len]
                .copy_from_slice(&recovered[row * symbol_len..(row + 1) * symbol_len]);
        }
        Ok(())
    }

    pub(crate) fn finalize_targeted_into(
        &self,
        output: &mut [u8],
        scratch: &mut DecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        let k = self.profile.k;
        let symbol_len = self.profile.symbol_len;
        let missing_count = scratch.missing_data.len();
        let plan = &self.plan;
        let tables = self.tables.get();

        scratch.repair_indices.clear();
        scratch
            .repair_indices
            .extend((k..self.profile.n).filter(|&wire_index| self.bit(wire_index)));
        debug_assert_eq!(scratch.repair_indices.len(), missing_count);

        let locator = self.systematic_locator();

        let generator = &mut scratch.generator[..missing_count * k];
        for (row, &wire_index) in scratch.repair_indices.iter().enumerate() {
            let point = self.profile.evaluation_index(wire_index);
            generator_row(
                plan,
                locator,
                tables,
                point,
                &mut generator[row * k..(row + 1) * k],
            );
        }

        let system = &mut scratch.system[..missing_count * missing_count];
        for row in 0..missing_count {
            for (column, &data_index) in scratch.missing_data.iter().enumerate() {
                system[row * missing_count + column] = generator[row * k + data_index];
            }
        }
        let inverse = &mut scratch.inverse[..missing_count * missing_count];
        assert!(
            scratch
                .targeted_inverse
                .invert_into(system, missing_count, inverse),
            "every supported AFFT erasure pattern is invertible"
        );

        let residuals = fit(&mut scratch.residuals, missing_count * symbol_len);
        for (row, &wire_index) in scratch.repair_indices.iter().enumerate() {
            let source = wire_index * symbol_len;
            residuals[row * symbol_len..(row + 1) * symbol_len]
                .copy_from_slice(&self.payloads[source..source + symbol_len]);
        }
        let coefficients = &mut scratch.coefficients[..missing_count];
        for data_index in 0..k {
            if !self.bit(data_index) {
                continue;
            }
            for row in 0..missing_count {
                coefficients[row] = generator[row * k + data_index];
            }
            let source = data_index * symbol_len;
            fgf::ops::mul_add_scatter::<F>(
                residuals,
                symbol_len,
                coefficients,
                &self.payloads[source..source + symbol_len],
            );
        }

        let recovered = fit(&mut scratch.recovered, missing_count * symbol_len);
        for residual_row in 0..missing_count {
            for output_row in 0..missing_count {
                coefficients[output_row] = inverse[output_row * missing_count + residual_row];
            }
            let source = residual_row * symbol_len;
            fgf::ops::mul_add_scatter::<F>(
                recovered,
                symbol_len,
                coefficients,
                &residuals[source..source + symbol_len],
            );
        }
        for (row, &data_index) in scratch.missing_data.iter().enumerate() {
            let destination = data_idx_start(data_index, symbol_len);
            output[destination..destination + symbol_len]
                .copy_from_slice(&recovered[row * symbol_len..(row + 1) * symbol_len]);
        }
        Ok(())
    }

    pub(crate) fn ensure_complete(&self) -> Result<(), DecodeError> {
        if self.distinct < self.profile.k {
            Err(DecodeError::InsufficientRank {
                rank: self.distinct,
                k: self.profile.k,
            })
        } else {
            Ok(())
        }
    }

    pub(crate) fn bit(&self, index: usize) -> bool {
        self.received_bits[index / 64] & (1u64 << (index % 64)) != 0
    }

    fn set_bit(&mut self, index: usize) {
        self.received_bits[index / 64] |= 1u64 << (index % 64);
    }
}

#[inline]
fn data_idx_start(data_index: usize, symbol_len: usize) -> usize {
    data_index * symbol_len
}

impl<F: Field> SymbolSink for LazyDecoderState<F> {
    fn push(&mut self, index: usize, symbol: &[u8]) -> Result<PushOutcome, DecodeError> {
        if index >= self.profile.n {
            return Err(DecodeError::IndexOutOfRange {
                index,
                n: self.profile.n,
            });
        }
        if symbol.len() != self.profile.symbol_len {
            return Err(DecodeError::WrongPayloadLen {
                expected: self.profile.symbol_len,
                got: symbol.len(),
            });
        }
        if self.received >= self.profile.n {
            return Err(DecodeError::TooManySymbols {
                cap: self.profile.n,
                received: self.received,
            });
        }
        self.received += 1;
        if self.distinct >= self.profile.k || self.bit(index) {
            return Ok(PushOutcome::Dependent);
        }

        let start = index * self.profile.symbol_len;
        self.payloads[start..start + self.profile.symbol_len].copy_from_slice(symbol);
        self.set_bit(index);
        self.distinct += 1;
        if self.distinct == self.profile.k {
            Ok(PushOutcome::Complete)
        } else {
            Ok(PushOutcome::Advanced {
                rank: self.distinct,
                received: self.received,
            })
        }
    }

    fn is_complete(&self) -> bool {
        self.distinct >= self.profile.k
    }

    fn finalize(self) -> Result<Vec<u8>, DecodeError> {
        self.finalize_ref()
    }
}

impl<F: Field> Coded for LazyDecoderState<F> {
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

impl<F: Field> Decoder for LazyDecoderState<F> {
    type Scratch = DecodeScratch<F>;

    fn scratch(&self) -> DecodeScratch<F> {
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
        let mut scratch = DecodeScratch::new();
        self.finalize_into_with(out, &mut scratch)
    }

    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut DecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        self.ensure_complete()?;
        let expected = self.profile.k * self.profile.symbol_len;
        if out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: out.len(),
            });
        }
        self.finalize_complete_into(out, scratch)
    }
}

pub(crate) fn fit(buffer: &mut Vec<u8>, len: usize) -> &mut [u8] {
    buffer.clear();
    buffer.resize(len, 0);
    &mut buffer[..]
}
